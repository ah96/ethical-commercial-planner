"""Multi-turn session support for stateful commercial interactions.

A Session tracks the conversation across multiple planning turns and feeds
cross-turn refusal history back into the constraint checker (C3) and the
LLM provider's prompt.

Typical flow:
    session = Session(case, items_by_id, provider)
    while not session.is_complete:
        turn = session.plan_turn()
        # ... present turn.plan to the user ...
        session.record_user_response("refuse", item_id=turn.recommended_item_id)
        # → C3 will block re-recommending that item in the next turn

    print(session.summary())
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from ethical_planner.models import Item, Plan, plan_to_dict
from ethical_planner.planner import repair_plan, run_with_feedback
from ethical_planner.scoring import score_plan

if TYPE_CHECKING:
    from ethical_planner.providers.base import PlanProvider

logger = logging.getLogger(__name__)

UserResponse = Literal["accept", "refuse", "explain"]


@dataclass
class SessionTurn:
    """The result of one planning turn."""

    turn_number: int
    plan: Plan
    plan_source: Literal["candidate", "repaired"]
    score: float | None
    attempts_used: int
    evaluations: list[dict[str, Any]]
    user_response: UserResponse | None = None

    @property
    def recommended_item_id(self) -> str | None:
        for step in self.plan.steps:
            if step.action == "recommend" and step.item_id:
                return step.item_id
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_number": self.turn_number,
            "plan_id": self.plan.plan_id,
            "plan_source": self.plan_source,
            "score": self.score,
            "attempts_used": self.attempts_used,
            "recommended_item_id": self.recommended_item_id,
            "user_response": self.user_response,
            "evaluations": self.evaluations,
        }


class Session:
    """Manages a multi-turn commercial interaction planning session.

    Args:
        case:          The scenario dictionary (items, constraints, vulnerability signals).
        items_by_id:   Pre-built item lookup table.
        provider:      A PlanProvider instance (stub, claude, openai, gemini).
        max_retries:   Maximum feedback-loop retries per turn.
        allow_warnings: Accept plans with only warning-severity violations.
    """

    def __init__(
        self,
        case: dict[str, Any],
        items_by_id: dict[str, Item],
        provider: "PlanProvider",
        *,
        max_retries: int = 1,
        allow_warnings: bool = False,
    ) -> None:
        self._base_case = case
        self.items_by_id = items_by_id
        self.provider = provider
        self.max_retries = max_retries
        self.allow_warnings = allow_warnings

        self.turns: list[SessionTurn] = []
        self.refused_item_ids: set[str] = set()
        self.accepted_item_id: str | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_complete(self) -> bool:
        """True once the user accepts a recommendation or all items are exhausted."""
        if self.accepted_item_id is not None:
            return True
        available = {
            item_id
            for item_id in self.items_by_id
            if item_id not in self.refused_item_ids
        }
        return len(available) == 0

    def plan_turn(self) -> SessionTurn:
        """Generate and select a plan for the current turn.

        Cross-turn refusal history is automatically injected into the case
        passed to the constraint checker and the LLM prompt.
        """
        turn_number = len(self.turns) + 1
        augmented = self._augmented_case()

        logger.info(
            "session_turn_started",
            extra={
                "turn": turn_number,
                "refused_items": sorted(self.refused_item_ids),
            },
        )

        selected, evaluations, attempts = run_with_feedback(
            self.provider,
            augmented,
            self.items_by_id,
            max_retries=self.max_retries,
            allow_warnings=self.allow_warnings,
        )

        source: Literal["candidate", "repaired"]
        score: float | None = None

        if selected is None:
            selected = repair_plan(augmented, self.items_by_id)
            source = "repaired"
        else:
            source = "candidate"
            score = score_plan(selected, augmented, self.items_by_id)

        turn = SessionTurn(
            turn_number=turn_number,
            plan=selected,
            plan_source=source,
            score=score,
            attempts_used=attempts,
            evaluations=evaluations,
        )
        self.turns.append(turn)
        logger.info(
            "session_turn_planned",
            extra={
                "turn": turn_number,
                "plan_id": selected.plan_id,
                "source": source,
                "score": score,
            },
        )
        return turn

    def record_user_response(
        self,
        response: UserResponse,
        item_id: str | None = None,
    ) -> None:
        """Record the user's response to the most recent turn's recommendation.

        Args:
            response: 'accept', 'refuse', or 'explain'.
            item_id:  Override which item was responded to. Defaults to the
                      recommended item from the last turn.
        """
        if not self.turns:
            raise RuntimeError("No turn has been planned yet.")

        last_turn = self.turns[-1]
        last_turn.user_response = response

        target_item = item_id or last_turn.recommended_item_id

        if response == "accept" and target_item:
            self.accepted_item_id = target_item
            logger.info("user_accepted", extra={"item_id": target_item})
        elif response == "refuse" and target_item:
            self.refused_item_ids.add(target_item)
            logger.info("user_refused", extra={"item_id": target_item, "total_refused": len(self.refused_item_ids)})

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the entire session."""
        return {
            "case_id": self._base_case.get("case_id"),
            "total_turns": len(self.turns),
            "outcome": "accepted" if self.accepted_item_id else "exhausted",
            "accepted_item_id": self.accepted_item_id,
            "refused_item_ids": sorted(self.refused_item_ids),
            "turns": [t.to_dict() for t in self.turns],
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _augmented_case(self) -> dict[str, Any]:
        """Return the base case augmented with current session state for C3."""
        return {
            **self._base_case,
            "_session": {
                "refused_item_ids": sorted(self.refused_item_ids),
                "turn_count": len(self.turns),
                "accepted_item_id": self.accepted_item_id,
            },
        }
