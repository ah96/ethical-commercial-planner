"""Interactive demo REPL for the Ethical Commercial Planner.

Usage:
    ethical-planner-demo
    ethical-planner-demo --case examples/restaurant_case.json
    ethical-planner-demo --case examples/fashion_case.json --provider stub
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_EXAMPLES_DIR = Path(__file__).parent.parent.parent.parent / "examples"
_BAR = "─" * 60


def _hr(char: str = "─", width: int = 60) -> str:
    return char * width


def _pick_case() -> Path:
    """Prompt the user to select a case file from the examples directory."""
    examples = sorted(_EXAMPLES_DIR.glob("*.json"))
    if not examples:
        print("No case files found. Use --case to specify a path.")
        sys.exit(1)
    print("\nAvailable cases:")
    for i, p in enumerate(examples, 1):
        print(f"  [{i}] {p.stem}")
    while True:
        raw = input("\nSelect case number (or press Enter for 1): ").strip()
        if raw == "":
            return examples[0]
        if raw.isdigit():
            idx = int(raw) - 1
            if 0 <= idx < len(examples):
                return examples[idx]
        elif Path(raw).exists():
            return Path(raw)
        print("Invalid selection — enter a number from the list.")


def _print_header(case: dict[str, Any], provider_name: str) -> None:
    print(f"\n{_hr('═')}")
    print(f"  Ethical Commercial Planner — Interactive Demo")
    print(_hr("═"))
    print(f"  Case     : {case.get('case_id', '?')}")
    print(f"  Provider : {provider_name}")
    print(f"  Request  : {case.get('user_request', '?')}")
    constraints = case.get("user_constraints", {})
    if constraints.get("max_price"):
        print(f"  Budget   : £{float(constraints['max_price']):.2f}")
    vuln = case.get("vulnerability_signals", [])
    if vuln:
        print(f"  Signals  : {', '.join(vuln)}")
    print(_hr())


def _print_turn(turn: Any, items: dict[str, Any]) -> None:
    print(f"\n{_hr()}")
    print(f"  Turn {turn.turn_number}  |  {turn.plan_source} plan  |  score={turn.score:.1f}")
    print(_hr())
    for step in turn.plan.steps:
        action_label = step.action.upper().replace("_", " ")
        item_suffix = ""
        if step.item_id and step.item_id in items:
            item = items[step.item_id]
            item_suffix = f"  [{item.name}, £{item.price:.2f}]"
        if step.text:
            print(f"  [{action_label}]{item_suffix}")
            print(f"  Robot: \"{step.text}\"")
        else:
            print(f"  [{action_label}]{item_suffix}")


def _get_response() -> str:
    """Prompt user for accept / refuse / explain / quit."""
    options = "[accept / refuse / explain / quit]"
    while True:
        raw = input(f"\n  Your response {options}: ").strip().lower()
        if raw in ("accept", "refuse", "explain", "quit", "q"):
            return "quit" if raw == "q" else raw
        print("  Please enter: accept, refuse, explain, or quit.")


def run_demo(case_path: Path, provider_name: str) -> None:
    from ethical_planner.planner import build_items_by_id, load_case
    from ethical_planner.providers import get_provider
    from ethical_planner.session import Session

    case = load_case(case_path)
    items = build_items_by_id(case)
    provider = get_provider(provider_name)
    session = Session(case, items, provider, max_retries=2)

    _print_header(case, provider_name)

    while not session.is_complete:
        print("\n  Generating plan…", end="", flush=True)
        try:
            turn = session.plan_turn()
        except Exception as exc:
            print(f"\n  Error during planning: {exc}", file=sys.stderr)
            break
        print("\r", end="")
        _print_turn(turn, items)

        response = _get_response()
        if response == "quit":
            print("\n  Demo exited by user.")
            return

        session.record_user_response(response)

        if response == "accept":
            print(f"\n  Recommendation accepted. Session complete.")
            break
        elif response == "refuse":
            print(f"\n  Recommendation refused. Planning next turn…")
        elif response == "explain":
            explain_step = next(
                (s for s in turn.plan.steps if s.action == "explain"), None
            )
            if explain_step and explain_step.text:
                print(f'\n  Robot: "{explain_step.text}"')
            else:
                print("\n  (No explanation step in this plan.)")
            cont = _get_response()
            if cont == "quit":
                print("\n  Demo exited by user.")
                return
            session.record_user_response(cont)
            if cont == "accept":
                print("\n  Recommendation accepted. Session complete.")
                break

    summary = session.summary()
    print(f"\n{_hr('═')}")
    print(f"  Session Summary")
    print(_hr())
    print(f"  Outcome     : {summary.get('outcome', '?')}")
    print(f"  Total turns : {summary.get('total_turns', 0)}")
    if summary.get("accepted_item_id"):
        item = items.get(summary["accepted_item_id"])
        if item:
            print(f"  Accepted    : {item.name} (£{item.price:.2f})")
    print(_hr("═"))
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive demo: run a multi-turn planning session in your terminal.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--case",
        type=Path,
        default=None,
        help="Path to a scenario JSON file (prompts you to choose if omitted).",
    )
    parser.add_argument(
        "--provider",
        default="stub",
        help="Plan-generation backend (stub, claude, openai, gemini).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case_path = args.case or _pick_case()
    if not case_path.exists():
        print(f"Error: case file not found: {case_path}", file=sys.stderr)
        sys.exit(1)
    try:
        run_demo(case_path, args.provider)
    except (KeyboardInterrupt, EOFError):
        print("\n\n  Demo interrupted.")
    except (ValueError, EnvironmentError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
