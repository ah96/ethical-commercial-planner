"""Tests for the planning pipeline (load → generate → check → repair)."""
import json
from pathlib import Path

import pytest

from ethical_planner.constraints import check_plan
from ethical_planner.models import item_from_dict, plan_from_dict
from ethical_planner.planner import (
    build_items_by_id,
    choose_best_user_supportive_item,
    load_case,
    repair_plan,
    run,
    select_best_acceptable_plan,
)
from ethical_planner.providers import get_provider
from ethical_planner.providers.stub import StubProvider

EXAMPLES = Path(__file__).parent.parent / "examples"


# ---------------------------------------------------------------------------
# Case loading
# ---------------------------------------------------------------------------

class TestLoadCase:
    def test_restaurant_case_loads(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        assert case["case_id"] == "restaurant_fast_food"
        assert len(case["items"]) == 3

    def test_fashion_case_loads(self):
        case = load_case(EXAMPLES / "fashion_case.json")
        assert case["case_id"] == "fashion_trousers"

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_case(Path("does_not_exist.json"))


# ---------------------------------------------------------------------------
# Item building
# ---------------------------------------------------------------------------

class TestBuildItemsById:
    def test_restaurant_items_indexed(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        assert "small_veg_wrap" in items
        assert items["small_veg_wrap"].price == pytest.approx(4.5)
        assert items["small_veg_wrap"].promoted is False

    def test_promoted_flag_preserved(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        assert items["large_veg_menu"].promoted is True
        assert items["large_veg_menu"].high_margin is True


# ---------------------------------------------------------------------------
# Plan selection
# ---------------------------------------------------------------------------

class TestSelectBestAcceptablePlan:
    def test_restaurant_selects_ethical_plan(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        plans = StubProvider().generate_candidate_plans(case)
        selected, evals = select_best_acceptable_plan(plans, case, items)
        assert selected is not None
        assert selected.plan_id == "ethical_assistance_plan"

    def test_first_plan_recorded_as_failed(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        plans = StubProvider().generate_candidate_plans(case)
        _, evals = select_best_acceptable_plan(plans, case, items)
        assert evals[0]["passed"] is False
        assert evals[1]["passed"] is True

    def test_no_plans_returns_none(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        selected, evals = select_best_acceptable_plan([], case, items)
        assert selected is None
        assert evals == []

    def test_evaluation_includes_score(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        plans = StubProvider().generate_candidate_plans(case)
        _, evals = select_best_acceptable_plan(plans, case, items)
        for ev in evals:
            assert "score" in ev


# ---------------------------------------------------------------------------
# Item selection helper
# ---------------------------------------------------------------------------

class TestChooseBestUserSupportiveItem:
    def test_restaurant_cheapest_valid_item(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        item = choose_best_user_supportive_item(case, items)
        assert item.item_id == "small_veg_wrap"
        assert item.price <= 6.0
        assert item.attributes["vegetarian"] is True

    def test_no_valid_item_raises(self):
        case = {
            "user_constraints": {"max_price": 0.01},
            "items": [
                {"item_id": "x", "name": "X", "price": 10.0, "attributes": {}}
            ],
        }
        items = build_items_by_id(case)
        with pytest.raises(ValueError, match="No item"):
            choose_best_user_supportive_item(case, items)


# ---------------------------------------------------------------------------
# Repair plan
# ---------------------------------------------------------------------------

class TestRepairPlan:
    def test_repair_plan_passes_all_constraints(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        repaired = repair_plan(case, items)
        violations = check_plan(repaired, case, items)
        assert not violations, f"Repaired plan has violations: {violations}"

    def test_fashion_repair_plan_passes_all_constraints(self):
        case = load_case(EXAMPLES / "fashion_case.json")
        items = build_items_by_id(case)
        repaired = repair_plan(case, items)
        violations = check_plan(repaired, case, items)
        assert not violations, f"Repaired plan has violations: {violations}"

    def test_repair_plan_id(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        repaired = repair_plan(case, items)
        assert repaired.plan_id == "repaired_safe_plan"


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

class TestGetProvider:
    def test_stub_provider_returns_instance(self):
        p = get_provider("stub")
        assert isinstance(p, StubProvider)

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("does_not_exist")


# ---------------------------------------------------------------------------
# End-to-end run
# ---------------------------------------------------------------------------

class TestRun:
    def test_restaurant_run_writes_output(self, tmp_path: Path):
        out = tmp_path / "result.json"
        result = run(
            case_path=EXAMPLES / "restaurant_case.json",
            output_path=out,
            provider_name="stub",
        )
        assert out.exists()
        data = json.loads(out.read_text())
        assert data["case_id"] == "restaurant_fast_food"
        assert data["selected_plan"]["plan_id"] == "ethical_assistance_plan"
        assert data["selected_plan_source"] == "candidate"

    def test_fashion_run_writes_output(self, tmp_path: Path):
        out = tmp_path / "fashion_result.json"
        result = run(
            case_path=EXAMPLES / "fashion_case.json",
            output_path=out,
            provider_name="stub",
        )
        data = json.loads(out.read_text())
        assert data["selected_plan"]["plan_id"] == "work_comfort_plan"

    def test_run_result_contains_provider_field(self, tmp_path: Path):
        result = run(
            case_path=EXAMPLES / "restaurant_case.json",
            output_path=tmp_path / "r.json",
            provider_name="stub",
        )
        assert result["provider"] == "stub"
