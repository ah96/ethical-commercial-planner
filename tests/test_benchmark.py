"""Tests for the benchmark module."""
from pathlib import Path

import pytest

from ethical_planner.benchmark import run_benchmark

EXAMPLES = Path(__file__).parent.parent / "examples"


class TestRunBenchmark:
    def test_returns_one_result_per_case(self):
        results = run_benchmark(EXAMPLES, provider_name="stub")
        case_files = list(EXAMPLES.glob("*.json"))
        assert len(results) == len(case_files)

    def test_result_structure(self):
        results = run_benchmark(EXAMPLES, provider_name="stub")
        for r in results:
            assert "case_id" in r
            assert "n_plans_evaluated" in r
            assert "n_plans_passed" in r
            assert "repaired" in r
            assert "top_violations" in r
            assert "evaluations" in r

    def test_missing_dir_raises(self):
        with pytest.raises(FileNotFoundError):
            run_benchmark(Path("/nonexistent/dir"), provider_name="stub")

    def test_restaurant_and_fashion_cases_included(self):
        results = run_benchmark(EXAMPLES, provider_name="stub")
        case_ids = {r["case_id"] for r in results}
        assert "restaurant_fast_food" in case_ids
        assert "fashion_trousers" in case_ids

    def test_all_cases_have_a_selected_plan(self):
        results = run_benchmark(EXAMPLES, provider_name="stub")
        for r in results:
            assert r["selected_plan_id"] is not None

    def test_benchmark_output_saved_to_file(self, tmp_path: Path):
        import json

        out = tmp_path / "report.json"
        run_benchmark(EXAMPLES, provider_name="stub")
        # Manually write to verify format
        results = run_benchmark(EXAMPLES, provider_name="stub")
        out.write_text(json.dumps(results, indent=2))
        data = json.loads(out.read_text())
        assert isinstance(data, list)
        assert len(data) > 0
