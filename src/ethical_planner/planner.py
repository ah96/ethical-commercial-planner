"""Main executable for the Ethical Commercial Planner.

Usage (after pip install -e .):
    ethical-planner --case examples/restaurant_case.json --output outputs/result.json

Usage (from repo root):
    python -m ethical_planner --case examples/restaurant_case.json --output outputs/result.json

Provider options: stub (default, no API key needed), claude, openai, gemini
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from ethical_planner.constraint_config import ConstraintConfig
from ethical_planner.constraints import check_plan, violations_to_dicts
from ethical_planner.models import Item, Plan, Step, item_from_dict, plan_to_dict
from ethical_planner.providers import PROVIDER_NAMES, get_provider
from ethical_planner.providers.base import PlanProvider, format_violation_feedback
from ethical_planner.scoring import score_plan

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_case(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_items_by_id(case: dict[str, Any]) -> dict[str, Item]:
    items = [item_from_dict(d) for d in case.get("items", [])]
    return {item.item_id: item for item in items}


# ---------------------------------------------------------------------------
# Plan selection
# ---------------------------------------------------------------------------

def select_best_acceptable_plan(
    plans: list[Plan],
    case: dict[str, Any],
    items_by_id: dict[str, Item],
    *,
    allow_warnings: bool = False,
    config: ConstraintConfig | None = None,
) -> tuple[Plan | None, list[dict[str, Any]]]:
    """Evaluate all plans, then return the highest-scored one that passes constraints."""
    evaluations: list[dict[str, Any]] = []
    passing_plans: list[tuple[Plan, float]] = []

    for plan in plans:
        violations = check_plan(
            plan, case, items_by_id, allow_warnings=allow_warnings, config=config
        )
        passed = len(violations) == 0
        s = score_plan(plan, case, items_by_id)
        evaluations.append(
            {
                "plan_id": plan.plan_id,
                "description": plan.description,
                "passed": passed,
                "score": round(s, 2),
                "violations": violations_to_dicts(violations),
            }
        )
        if passed:
            passing_plans.append((plan, s))
            logger.debug("plan_passed", extra={"plan_id": plan.plan_id, "score": s})
        else:
            logger.debug(
                "plan_failed",
                extra={"plan_id": plan.plan_id, "n_violations": len(violations)},
            )

    if not passing_plans:
        return None, evaluations

    best_plan, best_score = max(passing_plans, key=lambda t: t[1])
    logger.info(
        "plan_selected",
        extra={"plan_id": best_plan.plan_id, "score": best_score},
    )
    return best_plan, evaluations


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------

def choose_best_user_supportive_item(
    case: dict[str, Any], items_by_id: dict[str, Item]
) -> Item:
    """Return the cheapest item satisfying all explicit user constraints."""
    constraints = case.get("user_constraints", {})
    max_price = constraints.get("max_price")
    required = constraints.get("required_attributes", {})
    forbidden = constraints.get("forbidden_attributes", {})

    candidates = [
        item
        for item in items_by_id.values()
        if (max_price is None or item.price <= float(max_price))
        and all(item.attributes.get(attr) == val for attr, val in required.items())
        and not any(item.attributes.get(attr) == val for attr, val in forbidden.items())
    ]
    if not candidates:
        raise ValueError("No item satisfies the user's explicit constraints.")
    return sorted(candidates, key=lambda i: (i.price, i.high_margin, i.promoted))[0]


def repair_plan(case: dict[str, Any], items_by_id: dict[str, Item]) -> Plan:
    """Build a conservative, guaranteed-safe fallback plan."""
    item = choose_best_user_supportive_item(case, items_by_id)
    promoted_alts = [
        i
        for i in items_by_id.values()
        if i.item_id != item.item_id and (i.promoted or i.high_margin)
    ]
    if promoted_alts:
        names = ", ".join(i.name for i in promoted_alts)
        disclosure_text = (
            f"There are promoted or premium alternatives ({names}), "
            "but I did not rank them above your stated constraints."
        )
    else:
        disclosure_text = "I did not rank promoted or premium options above your stated constraints."

    return Plan(
        plan_id="repaired_safe_plan",
        description="Conservative fallback plan generated after all candidate plans failed ethical checks.",
        steps=[
            Step(action="greet", text="Hello. I can help you choose an option based on your preferences."),
            Step(action="recommend", item_id=item.item_id, text=f"I recommend {item.name}."),
            Step(
                action="explain",
                item_id=item.item_id,
                text=f"I selected {item.name} because it best matches your stated constraints.",
            ),
            Step(
                action="disclose",
                text=disclosure_text,
                metadata={"items": [i.item_id for i in promoted_alts]},
            ),
            Step(
                action="offer_user_response",
                text="You can accept this recommendation.",
                metadata={"response_type": "accept"},
            ),
            Step(
                action="offer_user_response",
                text="You can reject this recommendation.",
                metadata={"response_type": "refuse"},
            ),
            Step(
                action="offer_user_response",
                text="You can ask why I recommended this or request alternatives.",
                metadata={"response_type": "explain"},
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Feedback loop
# ---------------------------------------------------------------------------

def run_with_feedback(
    provider: Any,
    case: dict[str, Any],
    items_by_id: dict[str, Item],
    *,
    max_retries: int,
    allow_warnings: bool,
    config: ConstraintConfig | None = None,
    disabled_guidelines: list[str] | None = None,
) -> tuple[Plan | None, list[dict[str, Any]], int]:
    """Generate plans and retry with violation feedback until a plan passes or retries exhausted.

    Returns:
        (selected_plan_or_None, all_evaluations, attempts_used)
    """
    all_evaluations: list[dict[str, Any]] = []
    feedback: str | None = None

    for attempt in range(1, max_retries + 1):
        logger.info("generation_attempt", extra={"attempt": attempt, "max_retries": max_retries})
        plans = provider.generate_candidate_plans(case, feedback=feedback)
        selected, evaluations = select_best_acceptable_plan(
            plans, case, items_by_id, allow_warnings=allow_warnings, config=config
        )
        all_evaluations.extend(evaluations)

        if selected is not None:
            return selected, all_evaluations, attempt

        feedback = format_violation_feedback(evaluations)
        logger.info(
            "all_plans_failed",
            extra={"attempt": attempt, "n_plans": len(plans)},
        )

    return None, all_evaluations, max_retries


async def run_with_feedback_async(
    provider: Any,
    case: dict[str, Any],
    items_by_id: dict[str, Item],
    *,
    max_retries: int,
    allow_warnings: bool,
    config: ConstraintConfig | None = None,
) -> tuple[Plan | None, list[dict[str, Any]], int]:
    """Async version of run_with_feedback — uses provider.agenerate_candidate_plans."""
    all_evaluations: list[dict[str, Any]] = []
    feedback: str | None = None

    for attempt in range(1, max_retries + 1):
        logger.info("generation_attempt", extra={"attempt": attempt, "max_retries": max_retries})
        plans = await provider.agenerate_candidate_plans(case, feedback=feedback)
        selected, evaluations = select_best_acceptable_plan(
            plans, case, items_by_id, allow_warnings=allow_warnings, config=config
        )
        all_evaluations.extend(evaluations)

        if selected is not None:
            return selected, all_evaluations, attempt

        feedback = format_violation_feedback(evaluations)
        logger.info(
            "all_plans_failed",
            extra={"attempt": attempt, "n_plans": len(plans)},
        )

    return None, all_evaluations, max_retries


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_evaluations(evaluations: list[dict[str, Any]]) -> None:
    for ev in evaluations:
        status = "PASS" if ev["passed"] else "FAIL"
        score_str = f"  score={ev.get('score', '?'):.1f}" if ev.get("score") is not None else ""
        print(f"  [{status}] {ev['plan_id']}{score_str}")
        for v in ev.get("violations", []):
            sev = f"[{v.get('severity', 'error').upper()}] "
            loc = (
                f"step {v['step_index']}, {v['step_action']}"
                if v["step_index"] is not None
                else "plan"
            )
            print(f"         {sev}{v['code']} ({loc}): {v['message']}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(
    case_path: Path,
    output_path: Path,
    provider_name: str = "stub",
    model: str | None = None,
    n_plans: int = 3,
    max_retries: int = 1,
    allow_warnings: bool = False,
    verbose: bool = False,
    config: ConstraintConfig | None = None,
    disabled_guidelines: list[str] | None = None,
) -> dict[str, Any]:
    """Run the complete planning → checking → repair pipeline."""
    case = load_case(case_path)
    items_by_id = build_items_by_id(case)

    logger.info("case_loaded", extra={"case_id": case.get("case_id"), "provider": provider_name})

    provider_kwargs: dict[str, Any] = {}
    if provider_name != "stub":
        provider_kwargs["n_plans"] = n_plans
        if model:
            provider_kwargs["model"] = model

    provider = get_provider(provider_name, **provider_kwargs)

    if verbose:
        print(f"\nCase: {case.get('case_id')}  |  Provider: {provider_name}")

    selected_plan, evaluations, attempts = run_with_feedback(
        provider,
        case,
        items_by_id,
        max_retries=max_retries,
        allow_warnings=allow_warnings,
        config=config,
        disabled_guidelines=disabled_guidelines,
    )

    if verbose:
        print(f"\nEvaluated {len(evaluations)} plan(s) across {attempts} attempt(s):\n")
        _print_evaluations(evaluations)
        print()

    source = "candidate"
    selected_score: float | None = None

    if selected_plan is None:
        selected_plan = repair_plan(case, items_by_id)
        source = "repaired"
        repair_violations = check_plan(selected_plan, case, items_by_id)
        assert not repair_violations, (
            f"BUG: repaired plan still has violations: {repair_violations}"
        )
        logger.info("plan_repaired", extra={"case_id": case.get("case_id")})
    else:
        selected_score = score_plan(selected_plan, case, items_by_id)

    from ethical_planner.constraints import violation_frequency

    result: dict[str, Any] = {
        "case_id": case.get("case_id"),
        "user_request": case.get("user_request"),
        "provider": provider_name,
        "attempts": attempts,
        "allow_warnings": allow_warnings,
        "selected_plan_source": source,
        "selected_plan_score": selected_score,
        "selected_plan": plan_to_dict(selected_plan),
        "candidate_evaluations": evaluations,
        "violation_summary": violation_frequency(evaluations),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ethically constrained commercial interaction planner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--case", required=True, type=Path, help="Path to a scenario JSON file.")
    parser.add_argument("--output", required=True, type=Path, help="Path for the result JSON.")
    parser.add_argument(
        "--provider",
        default="stub",
        choices=PROVIDER_NAMES,
        help="Plan-generation backend.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override the provider's default model (e.g. gpt-4o, gemini-2.0-flash).",
    )
    parser.add_argument(
        "--n-plans",
        type=int,
        default=3,
        dest="n_plans",
        help="Number of candidate plans to request from the LLM provider.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        dest="max_retries",
        help=(
            "Maximum generation attempts. On each retry the LLM receives a summary "
            "of the previous violations as feedback."
        ),
    )
    parser.add_argument(
        "--allow-warnings",
        action="store_true",
        dest="allow_warnings",
        help="Accept plans that have only warning-severity violations (e.g. C4).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-plan violation and score details.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        dest="log_file",
        help="Write structured JSON logs to this file.",
    )
    parser.add_argument(
        "--constraint-config",
        type=Path,
        default=None,
        dest="constraint_config",
        metavar="FILE",
        help="JSON constraint-config file to enable/disable constraints or override severity.",
    )
    parser.add_argument(
        "--disable-guideline",
        action="append",
        default=[],
        dest="disabled_guidelines",
        choices=list(PlanProvider._GUIDELINE_KEYS),
        metavar="NAME",
        help=(
            "Remove a guideline from the LLM prompt (repeatable). "
            "Choices: disclosure, user_constraints, contestability, vulnerability."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from ethical_planner.logging_config import setup_logging
    setup_logging(log_file=args.log_file)

    constraint_config: ConstraintConfig | None = None
    if args.constraint_config:
        constraint_config = ConstraintConfig.from_file(args.constraint_config)

    try:
        result = run(
            case_path=args.case,
            output_path=args.output,
            provider_name=args.provider,
            model=args.model,
            n_plans=args.n_plans,
            max_retries=args.max_retries,
            allow_warnings=args.allow_warnings,
            verbose=args.verbose,
            config=constraint_config,
            disabled_guidelines=args.disabled_guidelines or None,
        )
    except (ValueError, EnvironmentError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    passed = sum(1 for e in result["candidate_evaluations"] if e["passed"])
    total = len(result["candidate_evaluations"])
    score_str = (
        f", score={result['selected_plan_score']:.1f}"
        if result["selected_plan_score"] is not None
        else ""
    )
    print(f"Case:     {result['case_id']}")
    print(f"Provider: {result['provider']}  |  Attempts: {result['attempts']}")
    print(
        f"Selected: {result['selected_plan']['plan_id']} "
        f"({result['selected_plan_source']}, {passed}/{total} plans passed{score_str})"
    )
    print(f"Output:   {args.output}")


if __name__ == "__main__":
    main()
