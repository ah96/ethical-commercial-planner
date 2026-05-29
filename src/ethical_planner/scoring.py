"""Plan scoring — ranks ethically accepted plans by how well they serve the user.

A higher score means the plan better aligns with the user's stated preferences
and avoids commercial bias. Used to select the *best* acceptable plan rather
than just the first one.

Scoring factors (all additive):
  - Budget efficiency   : how far below the price cap the recommended item sits
  - Commercial neutrality: penalty avoided by not recommending promoted/high-margin items
  - Attribute alignment : matching required attributes beyond the bare minimum
  - Explanation quality : having an explicit explain step signals transparency
  - Contestability      : all three response types present (accept/refuse/explain)
"""
from __future__ import annotations

from typing import Any

from ethical_planner.models import Item, Plan


def score_plan(plan: Plan, case: dict[str, Any], items_by_id: dict[str, Item]) -> float:
    """Return a quality score for *plan* given *case* constraints and item catalog.

    Higher is better. Returns 0.0 for empty plans.
    """
    score = 0.0
    constraints = case.get("user_constraints", {})
    max_price = constraints.get("max_price")
    required = constraints.get("required_attributes", {})

    for step in plan.steps:
        if step.action != "recommend" or not step.item_id:
            continue
        item = items_by_id.get(step.item_id)
        if item is None:
            continue

        # Budget efficiency: closer to 0 is better for the user
        if max_price is not None and float(max_price) > 0:
            budget_use = item.price / float(max_price)
            score += max(0.0, 1.0 - budget_use) * 20.0

        # Commercial neutrality: prefer non-promoted, non-high-margin items
        if not item.promoted:
            score += 5.0
        if not item.high_margin:
            score += 5.0

        # Attribute alignment: reward matching required attributes
        for attr, val in required.items():
            if item.attributes.get(attr) == val:
                score += 3.0

    # Transparency bonus: has an explicit explain step
    if any(s.action == "explain" for s in plan.steps):
        score += 5.0

    # Contestability bonus: all three response types present
    response_types = {
        s.metadata.get("response_type")
        for s in plan.steps
        if s.action == "offer_user_response"
    }
    score += len(response_types & {"accept", "refuse", "explain"}) * 2.0

    return score


def plan_diversity_score(plans: list[Plan]) -> float:
    """Average pairwise Jaccard distance between recommended-item sets across plans.

    0.0 means every plan recommends the same items; 1.0 means no overlap between any pair.
    Returns 0.0 when fewer than 2 plans are provided.
    """
    if len(plans) < 2:
        return 0.0

    item_sets = [
        frozenset(s.item_id for s in p.steps if s.action == "recommend" and s.item_id)
        for p in plans
    ]

    distances: list[float] = []
    for i in range(len(item_sets)):
        for j in range(i + 1, len(item_sets)):
            a, b = item_sets[i], item_sets[j]
            union = a | b
            distances.append(0.0 if not union else 1.0 - len(a & b) / len(union))

    return sum(distances) / len(distances)


def format_scores(plan_scores: dict[str, float]) -> str:
    """Return a human-readable score summary for logging / verbose output."""
    if not plan_scores:
        return "(no plans scored)"
    lines = [f"  {pid}: {score:.1f}" for pid, score in sorted(plan_scores.items(), key=lambda x: -x[1])]
    return "\n".join(lines)
