"""Priority 2 benchmark validation tests: reproducibility, consistency, and zero hardcoding."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.dataset import load_dataset_json
from benchmarks.runner import render_markdown_report, run_benchmark


REPORTS_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "reports"


def test_saved_benchmark_report_reproduces_live_run():
    """Saved benchmark_report.json must match a fresh execution on all non-latency metrics."""
    saved = json.loads((REPORTS_DIR / "benchmark_report.json").read_text(encoding="utf-8"))
    fresh = run_benchmark(tracks=("structured", "raw_nl")).model_dump(mode="json")

    assert saved["dataset_version"] == fresh["dataset_version"]
    assert saved["total_dataset_scenarios"] == fresh["total_dataset_scenarios"] == 100
    assert saved["total_rbac_scenarios"] == fresh["total_rbac_scenarios"] == 25
    assert saved["algorithm_transparency_notes"] == fresh["algorithm_transparency_notes"]

    for track_name in ("structured", "raw_nl"):
        s_tr = saved["tracks"][track_name]
        f_tr = fresh["tracks"][track_name]
        assert s_tr["evaluated_scenario_count"] == f_tr["evaluated_scenario_count"]
        assert s_tr["not_supported_scenario_count"] == f_tr["not_supported_scenario_count"]
        assert s_tr["not_supported_scenarios"] == f_tr["not_supported_scenarios"]

        for sys_name in ("memorymesh", "naive_rag", "metadata_rbac_naive_rag"):
            s_sys = dict(s_tr["systems"][sys_name])
            f_sys = dict(f_tr["systems"][sys_name])
            s_sys.pop("latency", None)
            f_sys.pop("latency", None)
            assert s_sys == f_sys, f"Drift detected for {track_name}.{sys_name}"


def test_verified_benchmark_invariants_and_baseline_breakdown():
    """Verify audited structured/Raw-NL numbers, abstention split, and public duplicate rates."""
    saved = json.loads((REPORTS_DIR / "benchmark_report.json").read_text(encoding="utf-8"))

    structured = saved["tracks"]["structured"]
    assert structured["evaluated_scenario_count"] == 100
    assert structured["not_supported_scenario_count"] == 0

    mm_s = structured["systems"]["memorymesh"]
    nr_s = structured["systems"]["naive_rag"]
    mr_s = structured["systems"]["metadata_rbac_naive_rag"]

    assert mm_s["retrieval"]["overall_accuracy_at_k"] == 1.0
    assert nr_s["retrieval"]["overall_accuracy_at_k"] == 0.13
    assert mr_s["retrieval"]["overall_accuracy_at_k"] == 0.36
    assert mr_s["retrieval"]["abstention_correct"] == 23
    assert mr_s["retrieval"]["answerable_correct"] == 13
    assert mr_s["retrieval"]["answerable_scenarios"] == 70
    assert mm_s["conflict"]["precision"] == 1.0
    assert mm_s["conflict"]["recall"] == 1.0
    assert mm_s["duplicate"]["public_retrieval_duplicate_rate"] == 0.0
    assert nr_s["duplicate"]["public_retrieval_duplicate_rate"] == 1.0
    assert mr_s["duplicate"]["public_retrieval_duplicate_rate"] == 1.0
    assert mr_s["duplicate"]["retrieval_duplicate_rate"] == 0.8462

    raw_nl = saved["tracks"]["raw_nl"]
    assert raw_nl["evaluated_scenario_count"] == 86
    assert raw_nl["not_supported_scenario_count"] == 14
    assert len(raw_nl["not_supported_scenarios"]) == 14
    assert raw_nl["systems"]["memorymesh"]["retrieval"]["overall_accuracy_at_k"] == 1.0
    assert raw_nl["systems"]["naive_rag"]["retrieval"]["overall_accuracy_at_k"] == 0.1512
    assert raw_nl["systems"]["metadata_rbac_naive_rag"]["retrieval"]["overall_accuracy_at_k"] == 0.407
    assert raw_nl["systems"]["memorymesh"]["conflict"]["precision"] == 1.0
    assert raw_nl["systems"]["memorymesh"]["conflict"]["recall"] == 1.0


def test_markdown_report_contains_limitations_boundary_and_duplicate_split():
    """benchmark_report.md must document synthetic limitations, Raw-NL boundary, 36% split, and public dup rate."""
    md = (REPORTS_DIR / "benchmark_report.md").read_text(encoding="utf-8")

    assert "Synthetic Benchmark Limitation" in md
    assert "Raw-NL Boundary" in md
    assert "Public Retrieval Duplicate Rate" in md
    assert "Baseline Breakdown & Evaluation Limitations (`structured`)" in md
    assert "`23` of its `36` passing scenarios come from empty RBAC abstentions" in md
    assert "`13/77` (`16.9%`" in md
    assert "14 NOT_SUPPORTED" in md


def test_render_markdown_report_computes_dynamically_without_hardcoding():
    """Running on a 2-scenario subset produces subset counts and scores rather than hardcoded 100-scenario numbers."""
    ds = load_dataset_json()
    subset_scenarios = [s for s in ds.scenarios if s.scenario_id in ("STALE-01", "DUP-01")]
    cat_counts = {k: 0 for k in ds.category_counts}
    for s in subset_scenarios:
        cat_counts[s.category.value] += 1

    mini_ds = ds.model_copy(
        update={
            "total_scenarios": len(subset_scenarios),
            "category_counts": cat_counts,
            "rbac_scenario_count": 0,
            "raw_nl_offline_supported_count": len(subset_scenarios),
            "raw_nl_offline_unsupported_ids": [],
            "scenarios": subset_scenarios,
        }
    )
    mini_report = run_benchmark(dataset=mini_ds, tracks=("structured",))
    mini_md = render_markdown_report(mini_report)

    assert "Track: `structured` (2 evaluated, 0 NOT_SUPPORTED)" in mini_md
    assert "Standard Naive RAG (`1/2` clean hits, `1` failures)" in mini_md
    assert "36.0%" not in mini_md
    assert "13.0%" not in mini_md
