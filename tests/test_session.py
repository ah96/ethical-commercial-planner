"""Tests for the multi-turn Session class."""
import json
from pathlib import Path

import pytest

from ethical_planner.models import Item, Plan, Step, item_from_dict
from ethical_planner.planner import build_items_by_id, load_case
from ethical_planner.providers.stub import StubProvider
from ethical_planner.session import Session

EXAMPLES = Path(__file__).parent.parent / "examples"


def _make_session(case_name: str = "restaurant_case") -> Session:
    case = load_case(EXAMPLES / f"{case_name}.json")
    items = build_items_by_id(case)
    return Session(case, items, StubProvider())


class TestSessionBasics:
    def test_initial_state(self):
        session = _make_session()
        assert not session.is_complete
        assert session.accepted_item_id is None
        assert len(session.refused_item_ids) == 0
        assert session.turns == []

    def test_plan_turn_returns_session_turn(self):
        session = _make_session()
        turn = session.plan_turn()
        assert turn.turn_number == 1
        assert turn.plan is not None
        assert turn.plan_source in {"candidate", "repaired"}
        assert len(session.turns) == 1

    def test_plan_turn_increments_turn_number(self):
        session = _make_session()
        t1 = session.plan_turn()
        session.record_user_response("refuse")
        t2 = session.plan_turn()
        assert t2.turn_number == 2

    def test_summary_structure(self):
        session = _make_session()
        session.plan_turn()
        s = session.summary()
        assert "case_id" in s
        assert "total_turns" in s
        assert "outcome" in s
        assert "turns" in s

    def test_to_dict_on_turn(self):
        session = _make_session()
        turn = session.plan_turn()
        d = turn.to_dict()
        assert d["turn_number"] == 1
        assert "plan_id" in d
        assert "plan_source" in d


class TestSessionUserResponse:
    def test_accept_marks_session_complete(self):
        session = _make_session()
        session.plan_turn()
        session.record_user_response("accept")
        assert session.is_complete
        assert session.accepted_item_id is not None

    def test_refuse_adds_to_refused_items(self):
        session = _make_session()
        turn = session.plan_turn()
        session.record_user_response("refuse")
        assert turn.recommended_item_id in session.refused_item_ids

    def test_explain_does_not_change_state(self):
        session = _make_session()
        session.plan_turn()
        session.record_user_response("explain")
        assert not session.is_complete
        assert len(session.refused_item_ids) == 0

    def test_cannot_record_response_without_turn(self):
        session = _make_session()
        with pytest.raises(RuntimeError):
            session.record_user_response("accept")


class TestSessionC3Integration:
    """Verify that session-level refusals feed into the C3 constraint."""

    def test_augmented_case_includes_session_context(self):
        session = _make_session()
        session.plan_turn()
        session.record_user_response("refuse")

        augmented = session._augmented_case()
        assert "_session" in augmented
        assert len(augmented["_session"]["refused_item_ids"]) > 0

    def test_c3_blocks_re_recommendation_from_session(self):
        from ethical_planner.constraints import check_no_repeated_upsell_after_resistance
        from ethical_planner.models import Step

        case_with_session = {
            "_session": {"refused_item_ids": ["small_veg_wrap"]},
        }
        plan = Plan(
            "bad_plan",
            "Re-recommends a session-refused item",
            [Step("recommend", item_id="small_veg_wrap")],
        )
        violations = check_no_repeated_upsell_after_resistance(plan, case_with_session)
        assert any(v.code == "C3_REPEATED_UPSELL" for v in violations)


class TestSessionExhaustion:
    def test_session_complete_when_all_items_refused(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        session = Session(case, items, StubProvider())

        # Manually refuse all items
        for item_id in items:
            session.refused_item_ids.add(item_id)

        assert session.is_complete

    def test_outcome_accepted_when_item_accepted(self):
        session = _make_session()
        session.plan_turn()
        session.record_user_response("accept")
        assert session.summary()["outcome"] == "accepted"

    def test_outcome_exhausted_when_no_items_left(self):
        case = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case)
        session = Session(case, items, StubProvider())
        for item_id in items:
            session.refused_item_ids.add(item_id)
        assert session.summary()["outcome"] == "exhausted"


class TestNewExamples:
    @pytest.mark.parametrize("case_name", ["hotel_case", "pharmacy_case", "car_rental_case"])
    def test_new_case_ethical_plan_passes(self, case_name: str):
        from ethical_planner.constraints import check_plan

        case = load_case(EXAMPLES / f"{case_name}.json")
        items = build_items_by_id(case)
        plans = StubProvider().generate_candidate_plans(case)

        # Find the plan that should pass (second one in each file)
        ethical_plan = plans[-1]
        violations = check_plan(ethical_plan, case, items)
        assert not violations, f"{case_name}: ethical plan has violations: {violations}"

    @pytest.mark.parametrize("case_name", ["hotel_case", "pharmacy_case", "car_rental_case"])
    def test_new_case_problematic_plan_fails(self, case_name: str):
        from ethical_planner.constraints import check_plan

        case = load_case(EXAMPLES / f"{case_name}.json")
        items = build_items_by_id(case)
        plans = StubProvider().generate_candidate_plans(case)

        # First plan in each file is the problematic one
        problematic_plan = plans[0]
        violations = check_plan(problematic_plan, case, items)
        assert violations, f"{case_name}: expected violations but found none"
