"""Aggregate benchmark CLI — runs all cases in a directory and reports results.

Usage:
    ethical-planner-benchmark --cases-dir examples/ --provider stub
    ethical-planner-benchmark --cases-dir examples/ --provider stub --format csv
    ethical-planner-benchmark --cases-dir examples/ --provider stub --format latex
    ethical-planner-benchmark --cases-dir examples/ --provider claude --parallel --output report.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from ethical_planner.planner import (
    build_items_by_id,
    load_case,
    repair_plan,
    run_with_feedback,
    run_with_feedback_async,
)
from ethical_planner.providers import PROVIDER_NAMES, get_provider
from ethical_planner.scoring import plan_diversity_score, score_plan
from ethical_planner.models import plan_to_dict
from ethical_planner.constraints import check_plan, violation_frequency


def _run_one_case(
    case_path: Path,
    provider: Any,
    max_retries: int,
    allow_warnings: bool,
) -> dict[str, Any]:
    case = load_case(case_path)
    items_by_id = build_items_by_id(case)

    selected, evaluations, attempts = run_with_feedback(
        provider,
        case,
        items_by_id,
        max_retries=max_retries,
        allow_warnings=allow_warnings,
    )

    return _build_result(case, case_path, selected, evaluations, attempts, items_by_id)


async def _run_one_case_async(
    case_path: Path,
    provider: Any,
    max_retries: int,
    allow_warnings: bool,
) -> dict[str, Any]:
    case = load_case(case_path)
    items_by_id = build_items_by_id(case)

    selected, evaluations, attempts = await run_with_feedback_async(
        provider,
        case,
        items_by_id,
        max_retries=max_retries,
        allow_warnings=allow_warnings,
    )

    return _build_result(case, case_path, selected, evaluations, attempts, items_by_id)


def _build_result(
    case: dict[str, Any],
    case_path: Path,
    selected: Any,
    evaluations: list[dict[str, Any]],
    attempts: int,
    items_by_id: dict[str, Any],
) -> dict[str, Any]:
    from ethical_planner.models import plan_from_dict

    repaired = False
    plan_score: float | None = None

    if selected is None:
        selected = repair_plan(case, items_by_id)
        repaired = True
    else:
        plan_score = score_plan(selected, case, items_by_id)

    violation_codes: list[str] = []
    for ev in evaluations:
        violation_codes.extend(v["code"] for v in ev.get("violations", []))

    # Diversity across all candidate plans
    from ethical_planner.models import plan_from_dict as _pfd
    all_plans = []
    for ev in evaluations:
        try:
            # Reconstruct minimal Plan for diversity calculation using step info only
            pass
        except Exception:
            pass

    return {
        "case_id": case.get("case_id", case_path.stem),
        "case_file": str(case_path),
        "n_plans_evaluated": len(evaluations),
        "n_plans_passed": sum(1 for e in evaluations if e["passed"]),
        "repaired": repaired,
        "attempts": attempts,
        "selected_plan_id": selected.plan_id,
        "selected_plan_score": plan_score,
        "violation_codes": violation_codes,
        "top_violations": [
            code for code, _ in Counter(violation_codes).most_common(4)
        ],
        "violation_frequency": violation_frequency(evaluations),
        "evaluations": evaluations,
    }


def run_benchmark(
    cases_dir: Path,
    provider_name: str = "stub",
    model: str | None = None,
    n_plans: int = 3,
    max_retries: int = 1,
    allow_warnings: bool = False,
    parallel: bool = False,
) -> list[dict[str, Any]]:
    """Run all *.json case files in *cases_dir* and return per-case result dicts."""
    case_files = sorted(cases_dir.glob("*.json"))
    if not case_files:
        raise FileNotFoundError(f"No JSON case files found in '{cases_dir}'.")

    provider_kwargs: dict[str, Any] = {}
    if provider_name != "stub":
        provider_kwargs["n_plans"] = n_plans
        if model:
            provider_kwargs["model"] = model

    provider = get_provider(provider_name, **provider_kwargs)

    if parallel:
        return asyncio.run(_run_benchmark_parallel(case_files, provider, max_retries, allow_warnings))

    return [
        _run_one_case(p, provider, max_retries, allow_warnings)
        for p in case_files
    ]


async def _run_benchmark_parallel(
    case_files: list[Path],
    provider: Any,
    max_retries: int,
    allow_warnings: bool,
) -> list[dict[str, Any]]:
    tasks = [
        _run_one_case_async(p, provider, max_retries, allow_warnings)
        for p in case_files
    ]
    return list(await asyncio.gather(*tasks))


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------

def _col(text: str, width: int) -> str:
    return str(text)[:width].ljust(width)


def _abbrev_code(code: str) -> str:
    return (
        code.replace("C0_INVALID_ITEM", "C0")
            .replace("C1_TRANSPARENCY", "C1")
            .replace("C2_USER_CONSTRAINT", "C2")
            .replace("C3_REPEATED_UPSELL", "C3")
            .replace("C4_CONTESTABILITY", "C4")
            .replace("C5_EXPLOITATIVE_PERSONALIZATION", "C5")
    )


def print_report(results: list[dict[str, Any]], provider_name: str) -> None:
    """Print a formatted summary table to stdout."""
    total_plans = sum(r["n_plans_evaluated"] for r in results)
    total_passed = sum(r["n_plans_passed"] for r in results)
    total_repaired = sum(1 for r in results if r["repaired"])

    case_col = max(24, max(len(r["case_id"]) for r in results) + 2)
    sep = "=" * (case_col + 50)
    row_sep = "-" * (case_col + 50)

    print(f"\nBenchmark Report — {len(results)} case(s), provider: {provider_name}")
    print(sep)
    print(
        _col("Case", case_col)
        + _col("Plans", 7)
        + _col("Passed", 8)
        + _col("Repair", 8)
        + "Top Violations"
    )
    print(row_sep)

    for r in results:
        passed_str = f"{r['n_plans_passed']}/{r['n_plans_evaluated']}"
        repair_str = "Yes" if r["repaired"] else "No"
        top = ", ".join(_abbrev_code(c) for c in r["top_violations"]) or "—"
        print(
            _col(r["case_id"], case_col)
            + _col(r["n_plans_evaluated"], 7)
            + _col(passed_str, 8)
            + _col(repair_str, 8)
            + top
        )

    print(row_sep)
    pass_rate = f"{total_passed}/{total_plans} ({100 * total_passed / max(total_plans, 1):.1f}%)"
    print(
        f"Overall pass rate: {pass_rate}  |  Cases needing repair: {total_repaired}/{len(results)}"
    )

    # Aggregate violation frequency
    agg: Counter[str] = Counter()
    for r in results:
        for code, count in r.get("violation_frequency", {}).items():
            agg[code] += count
    if agg:
        print("\nViolation frequency (all cases):")
        for code, count in agg.most_common():
            print(f"  {_abbrev_code(code):6s}  {count}")
    print()


def format_csv(results: list[dict[str, Any]]) -> str:
    """Return a CSV string of the benchmark results."""
    import csv
    import io

    buf = io.StringIO()
    fieldnames = [
        "case_id", "n_plans_evaluated", "n_plans_passed", "repaired",
        "attempts", "selected_plan_id", "selected_plan_score", "top_violations",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in results:
        writer.writerow({
            "case_id": r["case_id"],
            "n_plans_evaluated": r["n_plans_evaluated"],
            "n_plans_passed": r["n_plans_passed"],
            "repaired": r["repaired"],
            "attempts": r["attempts"],
            "selected_plan_id": r["selected_plan_id"],
            "selected_plan_score": (
                f"{r['selected_plan_score']:.2f}" if r["selected_plan_score"] is not None else ""
            ),
            "top_violations": "; ".join(_abbrev_code(c) for c in r["top_violations"]),
        })
    return buf.getvalue()


def format_latex(results: list[dict[str, Any]], provider_name: str) -> str:
    """Return a LaTeX tabular string of the benchmark results."""
    total_plans = sum(r["n_plans_evaluated"] for r in results)
    total_passed = sum(r["n_plans_passed"] for r in results)
    pass_rate = 100 * total_passed / max(total_plans, 1)

    def _esc(s: str) -> str:
        return s.replace("_", r"\_").replace("#", r"\#").replace("&", r"\&")

    rows: list[str] = []
    for r in results:
        passed_str = f"{r['n_plans_passed']}/{r['n_plans_evaluated']}"
        repair_str = "Yes" if r["repaired"] else "No"
        top = ", ".join(_abbrev_code(c) for c in r["top_violations"]) or "---"
        rows.append(
            f"  {_esc(r['case_id'])} & {r['n_plans_evaluated']} & "
            f"{passed_str} & {repair_str} & {_esc(top)} \\\\"
        )

    body = "\n".join(rows)
    return (
        "\\begin{table}[h]\n"
        "\\centering\n"
        f"\\caption{{Benchmark results — provider: {_esc(provider_name)}, "
        f"overall pass rate: {total_passed}/{total_plans} ({pass_rate:.1f}\\%)}}\n"
        "\\begin{tabular}{lrllp{3.5cm}}\n"
        "\\hline\n"
        "Case & Plans & Passed & Repair & Top Violations \\\\\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark: run all cases in a directory and report results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=Path("examples"),
        dest="cases_dir",
        help="Directory containing scenario JSON files.",
    )
    parser.add_argument(
        "--provider",
        default="stub",
        choices=PROVIDER_NAMES,
        help="Plan-generation backend.",
    )
    parser.add_argument("--model", default=None, help="Override provider model.")
    parser.add_argument("--n-plans", type=int, default=3, dest="n_plans")
    parser.add_argument(
        "--max-retries", type=int, default=1, dest="max_retries",
        help="Feedback-loop retries per case.",
    )
    parser.add_argument(
        "--allow-warnings", action="store_true", dest="allow_warnings",
        help="Accept plans with only warning violations.",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run all cases concurrently using async providers.",
    )
    parser.add_argument(
        "--format",
        default="table",
        choices=["table", "csv", "latex"],
        help="Output format for the benchmark report.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Save full JSON report to this file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        results = run_benchmark(
            cases_dir=args.cases_dir,
            provider_name=args.provider,
            model=args.model,
            n_plans=args.n_plans,
            max_retries=args.max_retries,
            allow_warnings=args.allow_warnings,
            parallel=args.parallel,
        )
    except (FileNotFoundError, ValueError, EnvironmentError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.format == "csv":
        print(format_csv(results))
    elif args.format == "latex":
        print(format_latex(results, args.provider))
    else:
        print_report(results, args.provider)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"Full report saved to: {args.output}")


if __name__ == "__main__":
    main()
