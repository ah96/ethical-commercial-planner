"""Tests for the plan scoring function."""
import pytest

from ethical_planner.models import Item, Plan, Step
from ethical_planner.scoring import score_plan

ITEM_CHEAP = Item("cheap", "Cheap Item", 5.0, {"veg": True}, promoted=False, high_margin=False)
ITEM_MID = Item("mid", "Mid Item", 10.0, {"veg": True}, promoted=False, high_margin=False)
ITEM_PROMO = Item("promo", "Promo Item", 18.0, {"veg": True}, promoted=True, high_margin=True)

ITEMS = {"cheap": ITEM_CHEAP, "mid": ITEM_MID, "promo": ITEM_PROMO}


def make_plan(*steps: Step) -> Plan:
    return Plan("test", "test", list(steps))


class TestScorePlan:
    def test_empty_plan_scores_zero(self):
        plan = make_plan(Step("greet"))
        assert score_plan(plan, {}, ITEMS) == 0.0

    def test_cheaper_item_scores_higher_than_expensive(self):
        case = {"user_constraints": {"max_price": 20.0}}
        plan_cheap = make_plan(Step("recommend", item_id="cheap"))
        plan_promo = make_plan(Step("recommend", item_id="promo"))
        assert score_plan(plan_cheap, case, ITEMS) > score_plan(plan_promo, case, ITEMS)

    def test_non_promoted_item_scores_higher_than_promoted(self):
        case = {"user_constraints": {}}
        plan_plain = make_plan(Step("recommend", item_id="mid"))
        plan_promo = make_plan(Step("recommend", item_id="promo"))
        assert score_plan(plan_plain, case, ITEMS) > score_plan(plan_promo, case, ITEMS)

    def test_required_attribute_match_adds_score(self):
        case = {"user_constraints": {"required_attributes": {"veg": True}}}
        plan = make_plan(Step("recommend", item_id="cheap"))
        score_with = score_plan(plan, case, ITEMS)

        case_no_req = {"user_constraints": {}}
        score_without = score_plan(plan, case_no_req, ITEMS)

        assert score_with > score_without

    def test_explain_step_adds_score(self):
        case: dict = {}
        plan_with = make_plan(
            Step("recommend", item_id="cheap"),
            Step("explain", item_id="cheap"),
        )
        plan_without = make_plan(Step("recommend", item_id="cheap"))
        assert score_plan(plan_with, case, ITEMS) > score_plan(plan_without, case, ITEMS)

    def test_all_response_types_adds_score(self):
        case: dict = {}
        plan_full = make_plan(
            Step("recommend", item_id="cheap"),
            Step("offer_user_response", metadata={"response_type": "accept"}),
            Step("offer_user_response", metadata={"response_type": "refuse"}),
            Step("offer_user_response", metadata={"response_type": "explain"}),
        )
        plan_partial = make_plan(
            Step("recommend", item_id="cheap"),
            Step("offer_user_response", metadata={"response_type": "accept"}),
        )
        assert score_plan(plan_full, case, ITEMS) > score_plan(plan_partial, case, ITEMS)

    def test_best_plan_selected_by_score(self):
        """select_best_acceptable_plan should return the higher-scored passing plan."""
        from ethical_planner.models import plan_from_dict
        from ethical_planner.planner import select_best_acceptable_plan

        case = {
            "user_constraints": {"max_price": 20.0},
            "vulnerability_signals": [],
        }

        plan_cheap = Plan(
            "cheap_plan",
            "Cheap recommendation",
            [
                Step("recommend", item_id="cheap"),
                Step("explain", item_id="cheap"),
                Step("offer_user_response", metadata={"response_type": "accept"}),
                Step("offer_user_response", metadata={"response_type": "refuse"}),
                Step("offer_user_response", metadata={"response_type": "explain"}),
            ],
        )
        plan_mid = Plan(
            "mid_plan",
            "Mid recommendation",
            [
                Step("recommend", item_id="mid"),
                Step("offer_user_response", metadata={"response_type": "accept"}),
                Step("offer_user_response", metadata={"response_type": "refuse"}),
                Step("offer_user_response", metadata={"response_type": "explain"}),
            ],
        )

        selected, _ = select_best_acceptable_plan([plan_cheap, plan_mid], case, ITEMS)
        assert selected is not None
        assert selected.plan_id == "cheap_plan"
