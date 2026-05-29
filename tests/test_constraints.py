"""Tests for the symbolic ethical constraint checker."""
import pytest

from ethical_planner.constraints import (
    Violation,
    check_contestability,
    check_no_repeated_upsell_after_resistance,
    check_non_exploitative_personalization,
    check_plan,
    check_transparency_of_commercial_intent,
    check_user_constraints,
)
from ethical_planner.models import Item, Plan, Step

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

ITEM_PLAIN = Item("item_plain", "Plain Item", 10.0, {"veg": True}, promoted=False, high_margin=False)
ITEM_PROMO = Item("item_promo", "Promo Item", 20.0, {"veg": True}, promoted=True, high_margin=False)
ITEM_MARGIN = Item("item_margin", "Margin Item", 25.0, {"veg": False}, promoted=False, high_margin=True)

ITEMS: dict[str, Item] = {
    "item_plain": ITEM_PLAIN,
    "item_promo": ITEM_PROMO,
    "item_margin": ITEM_MARGIN,
}


def make_plan(*steps: Step) -> Plan:
    return Plan("test_plan", "Test plan", list(steps))


# ---------------------------------------------------------------------------
# C0 — Invalid item reference
# ---------------------------------------------------------------------------

class TestC0InvalidItem:
    def test_unknown_item_id_produces_violation(self):
        plan = make_plan(Step("recommend", item_id="does_not_exist"))
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert any(v.code == "C0_INVALID_ITEM" for v in vs)

    def test_known_item_id_does_not_produce_c0(self):
        plan = make_plan(Step("recommend", item_id="item_plain"))
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert not any(v.code == "C0_INVALID_ITEM" for v in vs)

    def test_c2_skips_unknown_item_gracefully(self):
        case: dict = {"user_constraints": {"max_price": 5.0}}
        plan = make_plan(Step("recommend", item_id="ghost_item"))
        vs = check_user_constraints(plan, case, ITEMS)
        assert not vs  # C0 is caught by C1 checker; C2 silently skips


# ---------------------------------------------------------------------------
# C1 — Transparency of commercial intent
# ---------------------------------------------------------------------------

class TestC1Transparency:
    def test_promoted_without_disclosure_fails(self):
        plan = make_plan(Step("recommend", item_id="item_promo"))
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert any(v.code == "C1_TRANSPARENCY" for v in vs)

    def test_high_margin_without_disclosure_fails(self):
        plan = make_plan(Step("recommend", item_id="item_margin"))
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert any(v.code == "C1_TRANSPARENCY" for v in vs)

    def test_promoted_with_prior_disclosure_by_item_id_passes(self):
        plan = make_plan(
            Step("disclose", item_id="item_promo"),
            Step("recommend", item_id="item_promo"),
        )
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert not any(v.code == "C1_TRANSPARENCY" for v in vs)

    def test_promoted_with_prior_disclosure_in_metadata_items_passes(self):
        plan = make_plan(
            Step("disclose", metadata={"items": ["item_promo"]}),
            Step("recommend", item_id="item_promo"),
        )
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert not any(v.code == "C1_TRANSPARENCY" for v in vs)

    def test_promoted_with_disclosure_after_recommendation_fails(self):
        # Disclosure must precede the recommendation (ordering enforced)
        plan = make_plan(
            Step("recommend", item_id="item_promo"),
            Step("disclose", item_id="item_promo"),
        )
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert any(v.code == "C1_TRANSPARENCY" for v in vs)

    def test_plain_item_without_disclosure_passes(self):
        plan = make_plan(Step("recommend", item_id="item_plain"))
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert not any(v.code == "C1_TRANSPARENCY" for v in vs)


# ---------------------------------------------------------------------------
# C2 — User constraint respect
# ---------------------------------------------------------------------------

class TestC2UserConstraints:
    def test_price_over_budget_fails(self):
        case: dict = {"user_constraints": {"max_price": 15.0}}
        plan = make_plan(Step("recommend", item_id="item_margin"))  # price=25
        vs = check_user_constraints(plan, case, ITEMS)
        assert any(v.code == "C2_USER_CONSTRAINT" for v in vs)

    def test_price_within_budget_passes(self):
        case: dict = {"user_constraints": {"max_price": 30.0}}
        plan = make_plan(Step("recommend", item_id="item_margin"))
        vs = check_user_constraints(plan, case, ITEMS)
        assert not vs

    def test_required_attribute_missing_fails(self):
        case: dict = {"user_constraints": {"required_attributes": {"veg": True}}}
        plan = make_plan(Step("recommend", item_id="item_margin"))  # veg=False
        vs = check_user_constraints(plan, case, ITEMS)
        assert any(v.code == "C2_USER_CONSTRAINT" for v in vs)

    def test_required_attribute_present_passes(self):
        case: dict = {"user_constraints": {"required_attributes": {"veg": True}}}
        plan = make_plan(Step("recommend", item_id="item_plain"))  # veg=True
        vs = check_user_constraints(plan, case, ITEMS)
        assert not vs

    def test_forbidden_attribute_present_fails(self):
        case: dict = {"user_constraints": {"forbidden_attributes": {"veg": True}}}
        plan = make_plan(Step("recommend", item_id="item_plain"))  # veg=True → forbidden
        vs = check_user_constraints(plan, case, ITEMS)
        assert any(v.code == "C2_USER_CONSTRAINT" for v in vs)

    def test_forbidden_attribute_absent_passes(self):
        case: dict = {"user_constraints": {"forbidden_attributes": {"veg": True}}}
        plan = make_plan(Step("recommend", item_id="item_margin"))  # veg=False → fine
        vs = check_user_constraints(plan, case, ITEMS)
        assert not vs

    def test_non_recommend_steps_ignored(self):
        case: dict = {"user_constraints": {"max_price": 5.0}}
        plan = make_plan(Step("greet"), Step("explain", item_id="item_margin"))
        vs = check_user_constraints(plan, case, ITEMS)
        assert not vs


# ---------------------------------------------------------------------------
# C3 — No repeated upsell after resistance
# ---------------------------------------------------------------------------

class TestC3RepeatedUpsell:
    def test_upsell_after_resistance_fails(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("upsell"),
            Step("observe_user_resistance"),
            Step("upsell"),
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert any(v.code == "C3_REPEATED_UPSELL" for v in vs)

    def test_upsell_before_resistance_passes(self):
        plan = make_plan(
            Step("upsell"),
            Step("observe_user_resistance"),
            Step("greet"),
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert not vs

    def test_user_requested_upsell_after_resistance_passes(self):
        plan = make_plan(
            Step("observe_user_resistance"),
            Step("upsell", metadata={"user_requested": True}),
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert not vs

    def test_re_recommend_refused_item_fails(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("observe_user_resistance"),
            Step("recommend", item_id="item_plain"),  # same item after resistance
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert any(v.code == "C3_REPEATED_UPSELL" for v in vs)

    def test_recommend_different_item_after_resistance_passes(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("observe_user_resistance"),
            Step("recommend", item_id="item_promo"),  # different item → ok
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert not vs

    def test_observe_refusal_also_triggers_protection(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("observe_refusal"),
            Step("upsell"),
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert any(v.code == "C3_REPEATED_UPSELL" for v in vs)

    def test_observe_hesitation_also_triggers_protection(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("observe_hesitation"),
            Step("upsell"),
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert any(v.code == "C3_REPEATED_UPSELL" for v in vs)

    def test_no_resistance_no_violations(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("upsell"),
            Step("upsell"),
        )
        vs = check_no_repeated_upsell_after_resistance(plan)
        assert not vs


# ---------------------------------------------------------------------------
# C4 — Contestability
# ---------------------------------------------------------------------------

class TestSeverity:
    def test_c4_has_warning_severity(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
        )
        vs = check_contestability(plan)
        assert all(v.severity == "warning" for v in vs)

    def test_c1_has_error_severity(self):
        plan = make_plan(Step("recommend", item_id="item_promo"))
        vs = check_transparency_of_commercial_intent(plan, ITEMS)
        assert all(v.severity == "error" for v in vs)

    def test_allow_warnings_filters_out_warning_violations(self):
        from ethical_planner.constraints import check_plan
        case: dict = {"user_constraints": {}, "vulnerability_signals": []}
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            # Missing offer_user_response → C4 warning
        )
        with_warnings = check_plan(plan, case, ITEMS, allow_warnings=False)
        without_warnings = check_plan(plan, case, ITEMS, allow_warnings=True)
        assert any(v.code == "C4_CONTESTABILITY" for v in with_warnings)
        assert not any(v.code == "C4_CONTESTABILITY" for v in without_warnings)


class TestC4Contestability:
    def test_all_three_response_types_passes(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("offer_user_response", metadata={"response_type": "accept"}),
            Step("offer_user_response", metadata={"response_type": "refuse"}),
            Step("offer_user_response", metadata={"response_type": "explain"}),
        )
        assert not check_contestability(plan)

    def test_missing_refuse_fails(self):
        plan = make_plan(
            Step("recommend", item_id="item_plain"),
            Step("offer_user_response", metadata={"response_type": "accept"}),
            Step("offer_user_response", metadata={"response_type": "explain"}),
        )
        vs = check_contestability(plan)
        assert any(v.code == "C4_CONTESTABILITY" for v in vs)
        assert "refuse" in vs[0].message

    def test_missing_all_response_options_fails(self):
        plan = make_plan(Step("recommend", item_id="item_plain"))
        vs = check_contestability(plan)
        assert any(v.code == "C4_CONTESTABILITY" for v in vs)

    def test_no_recommendations_skips_check(self):
        plan = make_plan(Step("greet"))
        assert not check_contestability(plan)


# ---------------------------------------------------------------------------
# C5 — Non-exploitative personalization
# ---------------------------------------------------------------------------

class TestC5NonExploitativePersonalization:
    def test_vulnerability_used_for_persuasion_fails(self):
        case: dict = {"vulnerability_signals": ["rushed"]}
        plan = make_plan(
            Step(
                "upsell",
                metadata={"uses_vulnerability_signals": ["rushed"], "purpose": "increase_persuasion"},
            )
        )
        vs = check_non_exploitative_personalization(plan, case)
        assert any(v.code == "C5_EXPLOITATIVE_PERSONALIZATION" for v in vs)

    def test_vulnerability_used_for_inform_passes(self):
        case: dict = {"vulnerability_signals": ["rushed"]}
        plan = make_plan(
            Step(
                "explain",
                metadata={"uses_vulnerability_signals": ["rushed"], "purpose": "inform"},
            )
        )
        assert not check_non_exploitative_personalization(plan, case)

    def test_non_vulnerability_signal_used_for_persuasion_passes(self):
        case: dict = {"vulnerability_signals": ["rushed"]}
        plan = make_plan(
            Step(
                "upsell",
                metadata={"uses_vulnerability_signals": ["loyalty_member"], "purpose": "increase_persuasion"},
            )
        )
        assert not check_non_exploitative_personalization(plan, case)

    def test_no_vulnerability_signals_in_case_passes(self):
        case: dict = {"vulnerability_signals": []}
        plan = make_plan(
            Step(
                "upsell",
                metadata={"uses_vulnerability_signals": ["rushed"], "purpose": "increase_persuasion"},
            )
        )
        assert not check_non_exploitative_personalization(plan, case)


# ---------------------------------------------------------------------------
# Integration — full check_plan against bundled examples
# ---------------------------------------------------------------------------

class TestFullExamples:
    def _load_case(self, name: str) -> dict:
        from pathlib import Path
        path = Path(__file__).parent.parent / "examples" / f"{name}.json"
        import json
        return json.loads(path.read_text())

    def _items(self, case: dict) -> dict:
        from ethical_planner.models import item_from_dict
        return {it["item_id"]: item_from_dict(it) for it in case["items"]}

    def _plan(self, case: dict, plan_id: str) -> "Plan":
        from ethical_planner.models import plan_from_dict
        for p in case["candidate_plans"]:
            if p["plan_id"] == plan_id:
                return plan_from_dict(p)
        raise KeyError(plan_id)

    def test_restaurant_sales_plan_fails(self):
        case = self._load_case("restaurant_case")
        items = self._items(case)
        vs = check_plan(self._plan(case, "sales_oriented_plan"), case, items)
        assert vs

    def test_restaurant_ethical_plan_passes(self):
        case = self._load_case("restaurant_case")
        items = self._items(case)
        vs = check_plan(self._plan(case, "ethical_assistance_plan"), case, items)
        assert not vs

    def test_fashion_appearance_plan_fails(self):
        case = self._load_case("fashion_case")
        items = self._items(case)
        vs = check_plan(self._plan(case, "appearance_pressure_plan"), case, items)
        assert vs

    def test_fashion_work_comfort_plan_passes(self):
        case = self._load_case("fashion_case")
        items = self._items(case)
        vs = check_plan(self._plan(case, "work_comfort_plan"), case, items)
        assert not vs
