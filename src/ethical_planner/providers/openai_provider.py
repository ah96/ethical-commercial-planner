"""OpenAI provider — uses the OpenAI API with function calling for structured plan generation.

Required environment variable: OPENAI_API_KEY
"""
from __future__ import annotations

import json
import os
from typing import Any

from ethical_planner.models import Plan, plan_from_dict
from ethical_planner.providers.base import CANDIDATE_PLANS_SCHEMA, PlanProvider

_TOOL_NAME = "submit_candidate_plans"

_TOOL_DEF = {
    "type": "function",
    "function": {
        "name": _TOOL_NAME,
        "description": "Submit the generated candidate interaction plans.",
        "parameters": CANDIDATE_PLANS_SCHEMA,
    },
}
_TOOL_CHOICE = {"type": "function", "function": {"name": _TOOL_NAME}}


class OpenAIProvider(PlanProvider):
    """Generates candidate plans via OpenAI using function calling."""

    def __init__(self, model: str = "gpt-4o", n_plans: int = 3) -> None:
        try:
            import openai as _openai
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for the OpenAI provider. "
                "Install it with: pip install openai"
            ) from exc

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

        self._client = _openai.OpenAI(api_key=api_key)
        self._async_client = _openai.AsyncOpenAI(api_key=api_key)
        self.model = model
        self.n_plans = n_plans

    @staticmethod
    def _parse_tool_call(tool_calls: list) -> list[Plan]:
        if not tool_calls:
            raise RuntimeError("OpenAI did not return a tool call.")
        data = json.loads(tool_calls[0].function.arguments)
        return [plan_from_dict(p) for p in data["candidate_plans"]]

    def generate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        prompt = self._build_prompt(case, self.n_plans, feedback=feedback)
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            tools=[_TOOL_DEF],
            tool_choice=_TOOL_CHOICE,
        )
        return self._parse_tool_call(response.choices[0].message.tool_calls)

    async def agenerate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        prompt = self._build_prompt(case, self.n_plans, feedback=feedback)
        response = await self._async_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            tools=[_TOOL_DEF],
            tool_choice=_TOOL_CHOICE,
        )
        return self._parse_tool_call(response.choices[0].message.tool_calls)
