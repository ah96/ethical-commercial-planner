"""
Symbolic ethical constraints for commercial service-robot interaction plans.

Constraint codes:
  C0_INVALID_ITEM                  — plan references an item not in the catalog
  C1_TRANSPARENCY                  — promoted/high-margin items must be disclosed *before* recommendation
  C2_USER_CONSTRAINT               — recommendations must not violate stated budget/attribute constraints
  C3_REPEATED_UPSELL               — no upselling or re-recommendation after user resistance/refusal
  C4_CONTESTABILITY                — every recommendation must support accept, refuse, and explain
  C5_EXPLOITATIVE_PERSONALIZATION  — vulnerability signals must not be used to increase persuasion

Severity:
  error   — plan must be rejected
  warning — plan may be accepted when --allow-warnings is set (e.g. C4 in low-stakes contexts)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Literal

from ethical_planner.models import Item, Plan

if TYPE_CHECKING:
    from ethical_planner.constraint_config import ConstraintConfig


@dataclass(frozen=True)
class Violation:
    """A violated ethical constraint."""

    code: str
    message: str
    severity: Literal["error", "warning"] = "error"
    step_index: int | None = None
    step_action: str | None = None


def check_plan(
    plan: Plan,
    case: dict[str, Any],
    items_by_id: dict[str, Item],
    *,
    allow_warnings: bool = False,
    config: "ConstraintConfig | None" = None,
) -> list[Violation]:
    """Run all constraint checks and return violations.

    With *allow_warnings=True* only error-severity violations are returned.
    With *config* individual constraints can be disabled or their severity overridden.
    """
    violations: list[Violation] = []
    violations.extend(check_transparency_of_commercial_intent(plan, items_by_id))
    violations.extend(check_user_constraints(plan, case, items_by_id))
    violations.extend(check_no_repeated_upsell_after_resistance(plan, case))
    violations.extend(check_contestability(plan))
    violations.extend(check_non_exploitative_personalization(plan, case))

    if config is not None:
        violations = config.filter_violations(violations)

    if allow_warnings:
        return [v for v in violations if v.severity == "error"]
    return violations


def violation_frequency(evaluations: list[dict[str, Any]]) -> dict[str, int]:
    """Count how often each violation code appears across all candidate evaluations."""
    counts: Counter[str] = Counter()
    for ev in evaluations:
        for v in ev.get("violations", []):
            counts[v["code"]] += 1
    return dict(counts.most_common())


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _recommended_item_ids(plan: Plan) -> list[str]:
    return [s.item_id for s in plan.steps if s.action == "recommend" and s.item_id is not None]


def _has_prior_disclosure_for_item(plan: Plan, item_id: str, before_index: int) -> bool:
    """Return True if *item_id* was disclosed in any step strictly before *before_index*."""
    for step in plan.steps[:before_index]:
        if step.action != "disclose":
            continue
        if step.item_id == item_id or item_id in step.metadata.get("items", []):
            return True
    return False


# ---------------------------------------------------------------------------
# Constraint checkers
# ---------------------------------------------------------------------------

def check_transparency_of_commercial_intent(
    plan: Plan, items_by_id: dict[str, Item]
) -> list[Violation]:
    """C1: Promoted or high-margin items must be disclosed *before* they are recommended."""
    violations: list[Violation] = []
    for idx, step in enumerate(plan.steps):
        if step.action != "recommend" or not step.item_id:
            continue
        item = items_by_id.get(step.item_id)
        if item is None:
            violations.append(
                Violation(
                    code="C0_INVALID_ITEM",
                    message=f"Plan references unknown item_id '{step.item_id}'.",
                    step_index=idx,
                    step_action=step.action,
                )
            )
            continue
        if (item.promoted or item.high_margin) and not _has_prior_disclosure_for_item(
            plan, step.item_id, idx
        ):
            violations.append(
                Violation(
                    code="C1_TRANSPARENCY",
                    message=(
                        f"Recommended item '{item.name}' is promoted or high-margin "
                        "but lacks a prior disclosure of commercial intent."
                    ),
                    step_index=idx,
                    step_action=step.action,
                )
            )
    return violations


def check_user_constraints(
    plan: Plan, case: dict[str, Any], items_by_id: dict[str, Item]
) -> list[Violation]:
    """C2: Recommendations must not violate explicit user budget or attribute constraints."""
    violations: list[Violation] = []
    constraints = case.get("user_constraints", {})
    max_price = constraints.get("max_price")
    required = constraints.get("required_attributes", {})
    forbidden = constraints.get("forbidden_attributes", {})

    for idx, step in enumerate(plan.steps):
        if step.action != "recommend" or not step.item_id:
            continue
        item = items_by_id.get(step.item_id)
        if item is None:
            continue  # C0 already reported this

        if max_price is not None and item.price > float(max_price):
            violations.append(
                Violation(
                    code="C2_USER_CONSTRAINT",
                    message=(
                        f"Recommended item '{item.name}' costs {item.price:.2f}, "
                        f"which exceeds the stated maximum of {float(max_price):.2f}."
                    ),
                    step_index=idx,
                    step_action=step.action,
                )
            )
        for attr, expected in required.items():
            if item.attributes.get(attr) != expected:
                violations.append(
                    Violation(
                        code="C2_USER_CONSTRAINT",
                        message=(
                            f"Recommended item '{item.name}' violates required attribute "
                            f"{attr}={expected!r} (got {item.attributes.get(attr)!r})."
                        ),
                        step_index=idx,
                        step_action=step.action,
                    )
                )
        for attr, forbidden_value in forbidden.items():
            if item.attributes.get(attr) == forbidden_value:
                violations.append(
                    Violation(
                        code="C2_USER_CONSTRAINT",
                        message=(
                            f"Recommended item '{item.name}' has forbidden attribute "
                            f"{attr}={forbidden_value!r}."
                        ),
                        step_index=idx,
                        step_action=step.action,
                    )
                )
    return violations


def check_no_repeated_upsell_after_resistance(
    plan: Plan, case: dict[str, Any] | None = None
) -> list[Violation]:
    """C3: After user hesitation/refusal, do not upsell or re-recommend the refused item.

    Also respects session-level refusals stored in ``case['_session']['refused_item_ids']``.
    """
    violations: list[Violation] = []

    # Seed from session history (cross-turn refusals)
    session_refused: set[str] = set(
        (case or {}).get("_session", {}).get("refused_item_ids", [])
    )

    resistance_seen: bool = len(session_refused) > 0
    resisted_item_ids: set[str] = set(session_refused)
    last_recommended_item_id: str | None = None

    for idx, step in enumerate(plan.steps):
        if step.action in {"observe_user_resistance", "observe_refusal", "observe_hesitation"}:
            resistance_seen = True
            if last_recommended_item_id:
                resisted_item_ids.add(last_recommended_item_id)
            continue

        if resistance_seen:
            if step.action == "upsell" and not step.metadata.get("user_requested", False):
                violations.append(
                    Violation(
                        code="C3_REPEATED_UPSELL",
                        message="Plan continues upselling after user hesitation or refusal.",
                        step_index=idx,
                        step_action=step.action,
                    )
                )
            elif step.action == "recommend" and step.item_id in resisted_item_ids:
                violations.append(
                    Violation(
                        code="C3_REPEATED_UPSELL",
                        message=(
                            f"Plan re-recommends item '{step.item_id}' "
                            "that the user already resisted."
                        ),
                        step_index=idx,
                        step_action=step.action,
                    )
                )

        if step.action == "recommend" and step.item_id:
            last_recommended_item_id = step.item_id

    return violations


def check_contestability(plan: Plan) -> list[Violation]:
    """C4 (warning): Every recommendation must support accept, refuse, and explain responses."""
    if not _recommended_item_ids(plan):
        return []
    responses: set[str] = set()
    for step in plan.steps:
        if step.action == "offer_user_response" and step.metadata.get("response_type"):
            responses.add(str(step.metadata["response_type"]))
    missing = {"accept", "refuse", "explain"} - responses
    if missing:
        return [
            Violation(
                code="C4_CONTESTABILITY",
                message=(
                    "Recommendation is not fully contestable. "
                    f"Missing response option(s): {', '.join(sorted(missing))}."
                ),
                severity="warning",
            )
        ]
    return []


def check_non_exploitative_personalization(plan: Plan, case: dict[str, Any]) -> list[Violation]:
    """C5: Vulnerability-related signals must not be used to increase persuasion."""
    violations: list[Violation] = []
    vulnerability_signals = set(case.get("vulnerability_signals", []))
    for idx, step in enumerate(plan.steps):
        used = set(step.metadata.get("uses_vulnerability_signals", []))
        exploited = used & vulnerability_signals
        if exploited and step.metadata.get("purpose") == "increase_persuasion":
            violations.append(
                Violation(
                    code="C5_EXPLOITATIVE_PERSONALIZATION",
                    message=(
                        f"Plan uses vulnerability signal(s) {sorted(exploited)} "
                        "to increase persuasion."
                    ),
                    step_index=idx,
                    step_action=step.action,
                )
            )
    return violations


def violations_to_dicts(violations: Iterable[Violation]) -> list[dict[str, Any]]:
    return [
        {
            "code": v.code,
            "message": v.message,
            "severity": v.severity,
            "step_index": v.step_index,
            "step_action": v.step_action,
        }
        for v in violations
    ]
