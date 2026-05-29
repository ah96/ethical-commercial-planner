"""Stub provider — returns pre-defined plans from the case JSON file.

Use this for reproducible runs and tests that do not require an API key.
Feedback from the iterative loop is ignored (the plans are fixed).
"""
from __future__ import annotations

from typing import Any

from ethical_planner.models import Plan, plan_from_dict
from ethical_planner.providers.base import PlanProvider


class StubProvider(PlanProvider):
    """Returns the candidate plans already embedded in the case JSON."""

    def generate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        return [plan_from_dict(p) for p in case.get("candidate_plans", [])]
