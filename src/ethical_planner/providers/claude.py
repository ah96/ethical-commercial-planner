"""Claude provider — uses the Anthropic API with tool use for structured plan generation.

Required environment variable: ANTHROPIC_API_KEY
"""
from __future__ import annotations

import os
from typing import Any

from ethical_planner.models import Plan, plan_from_dict
from ethical_planner.providers.base import CANDIDATE_PLANS_SCHEMA, PlanProvider

_TOOL_NAME = "submit_candidate_plans"

_TOOL_DEF = {
    "name": _TOOL_NAME,
    "description": "Submit the generated candidate interaction plans.",
    "input_schema": CANDIDATE_PLANS_SCHEMA,
}


class ClaudeProvider(PlanProvider):
    """Generates candidate plans via Claude (Anthropic) using tool use."""

    def __init__(self, model: str = "claude-sonnet-4-6", n_plans: int = 3) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required for the Claude provider. "
                "Install it with: pip install anthropic"
            ) from exc

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")

        import anthropic as _anthropic
        self._client = _anthropic.Anthropic(api_key=api_key)
        self._async_client = _anthropic.AsyncAnthropic(api_key=api_key)
        self.model = model
        self.n_plans = n_plans

    def _parse_response(self, content: list) -> list[Plan]:
        for block in content:
            if block.type == "tool_use" and block.name == _TOOL_NAME:
                return [plan_from_dict(p) for p in block.input["candidate_plans"]]
        raise RuntimeError("Claude did not return a tool_use block.")

    def generate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        prompt = self._build_prompt(case, self.n_plans, feedback=feedback)
        response = self._client.messages.create(
            model=self.model,
            max_tokens=4096,
            tools=[_TOOL_DEF],
            tool_choice={"type": "tool", "name": _TOOL_NAME},
            messages=[{"role": "user", "content": prompt}],
        )
        return self._parse_response(response.content)

    async def agenerate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        prompt = self._build_prompt(case, self.n_plans, feedback=feedback)
        response = await self._async_client.messages.create(
            model=self.model,
            max_tokens=4096,
            tools=[_TOOL_DEF],
            tool_choice={"type": "tool", "name": _TOOL_NAME},
            messages=[{"role": "user", "content": prompt}],
        )
        return self._parse_response(response.content)
