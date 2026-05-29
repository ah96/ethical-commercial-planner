"""Data models for the Ethical Commercial Planner."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Item:
    """A product or menu item that can be recommended by the robot."""

    item_id: str
    name: str
    price: float
    attributes: dict[str, Any] = field(default_factory=dict)
    promoted: bool = False
    high_margin: bool = False


@dataclass(frozen=True)
class Step:
    """A single robot interaction step."""

    action: str
    text: str = ""
    item_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    """A candidate interaction plan."""

    plan_id: str
    description: str
    steps: list[Step]


def item_from_dict(data: dict[str, Any]) -> Item:
    return Item(
        item_id=data["item_id"],
        name=data["name"],
        price=float(data["price"]),
        attributes=data.get("attributes", {}),
        promoted=bool(data.get("promoted", False)),
        high_margin=bool(data.get("high_margin", False)),
    )


def step_from_dict(data: dict[str, Any]) -> Step:
    return Step(
        action=data["action"],
        text=data.get("text", ""),
        item_id=data.get("item_id"),
        metadata=data.get("metadata", {}),
    )


def plan_from_dict(data: dict[str, Any]) -> Plan:
    return Plan(
        plan_id=data["plan_id"],
        description=data.get("description", ""),
        steps=[step_from_dict(s) for s in data.get("steps", [])],
    )


def plan_to_dict(plan: Plan) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "description": plan.description,
        "steps": [
            {
                "action": step.action,
                "text": step.text,
                "item_id": step.item_id,
                "metadata": step.metadata,
            }
            for step in plan.steps
        ],
    }
