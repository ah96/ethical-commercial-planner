"""Tests for new features: async providers, violation frequency, diversity, constraint config,
prompt ablation, and benchmark export formats."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from ethical_planner.constraints import check_plan, violation_frequency
from ethical_planner.constraint_config import ConstraintConfig
from ethical_planner.models import Item, Plan, Step
from ethical_planner.planner import (
    build_items_by_id,
    load_case,
    run_with_feedback_async,
    select_best_acceptable_plan,
)
from ethical_planner.providers.stub import StubProvider
from ethical_planner.scoring import plan_diversity_score

EXAMPLES = Path(__file__).parent.parent / "examples"


def _make_plan(*steps: Step) -> Plan:
    return Plan("test_plan", "Test", list(steps))


ITEMS = {
    "plain": Item("plain", "Plain Item", 10.0, {"veg": True}, promoted=False, high_margin=False),
    "promo": Item("promo", "Promo Item", 20.0, {"veg": True}, promoted=True, high_margin=False),
}


# ---------------------------------------------------------------------------
# Violation frequency
# ---------------------------------------------------------------------------

class TestViolationFrequency:
    def test_empty_evaluations(self):
        assert violation_frequency([]) == {}

    def test_counts_across_evaluations(self):
        evals = [
            {"passed": False, "violations": [{"code": "C1_TRANSPARENCY"}, {"code": "C2_USER_CONSTRAINT"}]},
            {"passed": False, "violations": [{"code": "C1_TRANSPARENCY"}]},
        ]
        freq = violation_frequency(evals)
        assert freq["C1_TRANSPARENCY"] == 2
        assert freq["C2_USER_CONSTRAINT"] == 1

    def test_no_violations_returns_empty(self):
        evals = [{"passed": True, "violations": []}]
        assert violation_frequency(evals) == {}

    def test_ordered_by_frequency(self):
        evals = [
            {"passed": False, "violations": [
                {"code": "C5_EXPLOITATIVE_PERSONALIZATION"},
                {"code": "C1_TRANSPARENCY"},
                {"code": "C1_TRANSPARENCY"},
            ]},
        ]
        freq = violation_frequency(evals)
        codes = list(freq.keys())
        assert codes[0] == "C1_TRANSPARENCY"


# ---------------------------------------------------------------------------
# Plan diversity
# ---------------------------------------------------------------------------

class TestPlanDiversityScore:
    def test_single_plan_returns_zero(self):
        plan = _make_plan(Step("recommend", item_id="plain"))
        assert plan_diversity_score([plan]) == pytest.approx(0.0)

    def test_identical_plans_returns_zero(self):
        plan1 = _make_plan(Step("recommend", item_id="plain"))
        plan2 = _make_plan(Step("recommend", item_id="plain"))
        assert plan_diversity_score([plan1, plan2]) == pytest.approx(0.0)

    def test_disjoint_plans_returns_one(self):
        plan1 = _make_plan(Step("recommend", item_id="plain"))
        plan2 = _make_plan(Step("recommend", item_id="promo"))
        assert plan_diversity_score([plan1, plan2]) == pytest.approx(1.0)

    def test_partial_overlap(self):
        plan1 = _make_plan(
            Step("recommend", item_id="plain"),
            Step("recommend", item_id="promo"),
        )
        plan2 = _make_plan(Step("recommend", item_id="plain"))
        score = plan_diversity_score([plan1, plan2])
        assert 0.0 < score < 1.0

    def test_empty_plans_list_returns_zero(self):
        assert plan_diversity_score([]) == pytest.approx(0.0)

    def test_plans_with_no_recommend_steps_returns_zero(self):
        plan1 = _make_plan(Step("greet"))
        plan2 = _make_plan(Step("greet"))
        assert plan_diversity_score([plan1, plan2]) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Constraint config
# ---------------------------------------------------------------------------

class TestConstraintConfig:
    def test_default_enables_all(self):
        cfg = ConstraintConfig.default()
        for code in ("C0", "C1", "C2", "C3", "C4", "C5"):
            assert cfg.is_enabled(code)

    def test_disabled_constraint_excluded(self):
        cfg = ConstraintConfig(disabled=frozenset({"C4"}))
        assert not cfg.is_enabled("C4")
        assert cfg.is_enabled("C1")

    def test_severity_override_applied(self):
        cfg = ConstraintConfig(severity_overrides={"C3": "warning"})
        assert cfg.effective_severity("C3_REPEATED_UPSELL", "error") == "warning"

    def test_no_override_returns_default(self):
        cfg = ConstraintConfig.default()
        assert cfg.effective_severity("C1_TRANSPARENCY", "error") == "error"

    def test_from_dict(self):
        data = {"disabled": ["C4"], "severity_overrides": {"C3": "warning"}}
        cfg = ConstraintConfig.from_dict(data)
        assert not cfg.is_enabled("C4")
        assert cfg.effective_severity("C3_REPEATED_UPSELL", "error") == "warning"

    def test_from_file(self, tmp_path: Path):
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps({"disabled": ["C4"], "severity_overrides": {}}))
        cfg = ConstraintConfig.from_file(config_file)
        assert not cfg.is_enabled("C4")

    def test_disabled_constraint_filtered_from_check_plan(self):
        cfg = ConstraintConfig(disabled=frozenset({"C4"}))
        case: dict = {"user_constraints": {}, "vulnerability_signals": []}
        plan = _make_plan(Step("recommend", item_id="plain"))
        violations_with_c4 = check_plan(plan, case, ITEMS, config=None)
        violations_without_c4 = check_plan(plan, case, ITEMS, config=cfg)
        assert any(v.code == "C4_CONTESTABILITY" for v in violations_with_c4)
        assert not any(v.code == "C4_CONTESTABILITY" for v in violations_without_c4)

    def test_severity_override_in_check_plan(self):
        cfg = ConstraintConfig(severity_overrides={"C4": "error"})
        case: dict = {"user_constraints": {}, "vulnerability_signals": []}
        plan = _make_plan(Step("recommend", item_id="plain"))
        violations = check_plan(plan, case, ITEMS, config=cfg)
        c4_violations = [v for v in violations if v.code == "C4_CONTESTABILITY"]
        assert c4_violations
        assert all(v.severity == "error" for v in c4_violations)

    def test_example_no_c4_config_file(self):
        config_path = EXAMPLES / "constraint_configs" / "no_c4.json"
        cfg = ConstraintConfig.from_file(config_path)
        assert not cfg.is_enabled("C4")

    def test_example_strict_config_file(self):
        config_path = EXAMPLES / "constraint_configs" / "strict.json"
        cfg = ConstraintConfig.from_file(config_path)
        assert cfg.is_enabled("C4")
        assert cfg.effective_severity("C4_CONTESTABILITY", "warning") == "error"


# ---------------------------------------------------------------------------
# Prompt ablation (disabled_guidelines in _build_prompt)
# ---------------------------------------------------------------------------

class TestPromptAblation:
    def test_disclosure_guideline_present_by_default(self):
        provider = StubProvider()
        case = {"user_request": "test", "items": [], "user_constraints": {}, "vulnerability_signals": []}
        prompt = provider._build_prompt(case, n_plans=2)
        assert "Disclose" in prompt

    def test_disclosure_guideline_removed_when_disabled(self):
        provider = StubProvider()
        case = {"user_request": "test", "items": [], "user_constraints": {}, "vulnerability_signals": []}
        prompt = provider._build_prompt(case, n_plans=2, disabled_guidelines=["disclosure"])
        assert "Disclose promoted" not in prompt

    def test_vulnerability_guideline_present_by_default(self):
        provider = StubProvider()
        case = {"user_request": "test", "items": [], "user_constraints": {}, "vulnerability_signals": []}
        prompt = provider._build_prompt(case, n_plans=2)
        assert "vulnerability signals" in prompt.lower()

    def test_all_guidelines_can_be_disabled(self):
        provider = StubProvider()
        case = {"user_request": "test", "items": [], "user_constraints": {}, "vulnerability_signals": []}
        all_keys = list(StubProvider._GUIDELINE_KEYS)
        prompt = provider._build_prompt(case, n_plans=2, disabled_guidelines=all_keys)
        assert "Disclose" not in prompt
        assert "Respect stated constraints" not in prompt


# ---------------------------------------------------------------------------
# Async provider (stub falls back to thread)
# ---------------------------------------------------------------------------

class TestAsyncProvider:
    def test_stub_async_returns_same_as_sync(self):
        case_data = load_case(EXAMPLES / "restaurant_case.json")
        provider = StubProvider()
        sync_plans = provider.generate_candidate_plans(case_data)
        async_plans = asyncio.run(provider.agenerate_candidate_plans(case_data))
        assert len(sync_plans) == len(async_plans)
        assert [p.plan_id for p in sync_plans] == [p.plan_id for p in async_plans]

    def test_run_with_feedback_async_selects_plan(self):
        case_data = load_case(EXAMPLES / "restaurant_case.json")
        items = build_items_by_id(case_data)
        provider = StubProvider()

        async def _run():
            return await run_with_feedback_async(
                provider, case_data, items, max_retries=1, allow_warnings=False
            )

        selected, evals, attempts = asyncio.run(_run())
        assert selected is not None
        assert selected.plan_id == "ethical_assistance_plan"


# ---------------------------------------------------------------------------
# Benchmark export formats
# ---------------------------------------------------------------------------

class TestBenchmarkFormats:
    def _get_results(self):
        from ethical_planner.benchmark import run_benchmark
        return run_benchmark(EXAMPLES, provider_name="stub")

    def test_csv_output_has_header(self):
        from ethical_planner.benchmark import format_csv
        results = self._get_results()
        csv_out = format_csv(results)
        assert "case_id" in csv_out
        assert "n_plans_evaluated" in csv_out

    def test_csv_output_has_correct_row_count(self):
        from ethical_planner.benchmark import format_csv
        results = self._get_results()
        csv_out = format_csv(results)
        lines = [l for l in csv_out.strip().splitlines() if l]
        assert len(lines) == len(results) + 1  # header + data rows

    def test_latex_output_contains_tabular(self):
        from ethical_planner.benchmark import format_latex
        results = self._get_results()
        latex_out = format_latex(results, "stub")
        assert "\\begin{tabular}" in latex_out
        assert "\\end{tabular}" in latex_out

    def test_latex_output_contains_case_ids(self):
        from ethical_planner.benchmark import format_latex
        results = self._get_results()
        latex_out = format_latex(results, "stub")
        for r in results:
            # Case IDs have _ replaced with \_
            expected = r["case_id"].replace("_", r"\_")
            assert expected in latex_out

    def test_violation_frequency_included_in_results(self):
        from ethical_planner.benchmark import run_benchmark
        results = run_benchmark(EXAMPLES, provider_name="stub")
        for r in results:
            assert "violation_frequency" in r


# ---------------------------------------------------------------------------
# Result JSON contains violation_summary
# ---------------------------------------------------------------------------

class TestViolationSummaryInResult:
    def test_run_includes_violation_summary(self, tmp_path: Path):
        from ethical_planner.planner import run
        out = tmp_path / "result.json"
        result = run(
            case_path=EXAMPLES / "restaurant_case.json",
            output_path=out,
            provider_name="stub",
        )
        assert "violation_summary" in result
        assert isinstance(result["violation_summary"], dict)
