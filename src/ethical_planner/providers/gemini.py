"""Gemini provider — uses the Google Generative AI API with function calling.

Required environment variable: GOOGLE_API_KEY
"""
from __future__ import annotations

import os
from typing import Any

from ethical_planner.models import Plan, plan_from_dict
from ethical_planner.providers.base import PlanProvider

_TOOL_NAME = "submit_candidate_plans"


def _to_native(obj: Any) -> Any:
    """Recursively convert protobuf MapComposite / RepeatedComposite to plain Python types."""
    if isinstance(obj, dict) or hasattr(obj, "items"):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)) or (
        hasattr(obj, "__iter__") and not isinstance(obj, str)
    ):
        return [_to_native(v) for v in obj]
    return obj


class GeminiProvider(PlanProvider):
    """Generates candidate plans via Google Gemini using function calling."""

    def __init__(self, model: str = "gemini-2.0-flash", n_plans: int = 3) -> None:
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError(
                "The 'google-generativeai' package is required for the Gemini provider. "
                "Install it with: pip install google-generativeai"
            ) from exc

        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY environment variable is not set.")

        genai.configure(api_key=api_key)

        tool = genai.protos.Tool(
            function_declarations=[
                genai.protos.FunctionDeclaration(
                    name=_TOOL_NAME,
                    description="Submit the generated candidate interaction plans.",
                    parameters=genai.protos.Schema(
                        type=genai.protos.Type.OBJECT,
                        properties={
                            "candidate_plans": genai.protos.Schema(
                                type=genai.protos.Type.ARRAY,
                                items=genai.protos.Schema(
                                    type=genai.protos.Type.OBJECT,
                                    properties={
                                        "plan_id": genai.protos.Schema(type=genai.protos.Type.STRING),
                                        "description": genai.protos.Schema(type=genai.protos.Type.STRING),
                                        "steps": genai.protos.Schema(
                                            type=genai.protos.Type.ARRAY,
                                            items=genai.protos.Schema(
                                                type=genai.protos.Type.OBJECT,
                                                properties={
                                                    "action": genai.protos.Schema(type=genai.protos.Type.STRING),
                                                    "text": genai.protos.Schema(type=genai.protos.Type.STRING),
                                                    "item_id": genai.protos.Schema(type=genai.protos.Type.STRING),
                                                },
                                            ),
                                        ),
                                    },
                                ),
                            )
                        },
                        required=["candidate_plans"],
                    ),
                )
            ]
        )

        self._model = genai.GenerativeModel(model_name=model, tools=[tool])
        self.n_plans = n_plans

    def _parse_response(self, response: Any) -> list[Plan]:
        for part in response.parts:
            fc = getattr(part, "function_call", None)
            if fc and fc.name == _TOOL_NAME:
                data = _to_native(fc.args)
                return [plan_from_dict(p) for p in data.get("candidate_plans", [])]
        raise RuntimeError("Gemini did not return a function call.")

    def generate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        prompt = self._build_prompt(case, self.n_plans, feedback=feedback)
        response = self._model.generate_content(
            prompt,
            tool_config={"function_calling_config": {"mode": "ANY"}},
        )
        return self._parse_response(response)

    async def agenerate_candidate_plans(
        self, case: dict[str, Any], feedback: str | None = None
    ) -> list[Plan]:
        prompt = self._build_prompt(case, self.n_plans, feedback=feedback)
        response = await self._model.generate_content_async(
            prompt,
            tool_config={"function_calling_config": {"mode": "ANY"}},
        )
        return self._parse_response(response)
