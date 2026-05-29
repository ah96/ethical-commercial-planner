"""Provider registry — lazy-loads provider classes to avoid mandatory SDK dependencies."""
from __future__ import annotations

from typing import Any

from ethical_planner.providers.base import PlanProvider

_REGISTRY: dict[str, tuple[str, str]] = {
    "stub": ("ethical_planner.providers.stub", "StubProvider"),
    "claude": ("ethical_planner.providers.claude", "ClaudeProvider"),
    "openai": ("ethical_planner.providers.openai_provider", "OpenAIProvider"),
    "gemini": ("ethical_planner.providers.gemini", "GeminiProvider"),
}

PROVIDER_NAMES = list(_REGISTRY)


def get_provider(name: str, **kwargs: Any) -> PlanProvider:
    """Instantiate and return a provider by name.

    Args:
        name: One of 'stub', 'claude', 'openai', 'gemini'.
        **kwargs: Forwarded to the provider constructor (e.g. model=, n_plans=).

    Raises:
        ValueError: If *name* is not a known provider.
        ImportError: If the provider's SDK is not installed.
        EnvironmentError: If the required API key env var is missing.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown provider '{name}'. Available providers: {', '.join(PROVIDER_NAMES)}."
        )
    module_path, class_name = _REGISTRY[name]
    import importlib

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**kwargs)


__all__ = ["PlanProvider", "get_provider", "PROVIDER_NAMES"]
