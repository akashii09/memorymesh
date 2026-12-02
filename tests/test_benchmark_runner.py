"""Unit and integration tests for Task D benchmark metrics and runner."""

import json

import pytest

from benchmarks.metrics import (
    EventExecutionRecord,
    FullBenchmarkReport,
    QueryEvaluationRecord,
    RBACScenarioRecord,
    compute_conflict_metrics,
    compute_duplicate_metrics,
    compute_latency_metrics,
    compute_percentile,
    compute_rbac_metrics,
    compute_retrieval_metrics,
    compute_stale_metrics,
    compute_update_metrics,
    safe_div,
)
from benchmarks.runner import render_markdown_report, run_benchmark, write_reports


def test_zero_denominator_guards_and_percentiles():
    """All metric aggregators handle empty inputs without ZeroDivisionError."""
    assert safe_div(5, 0) == 0.0
    assert compute_percentile([], 95.0) == 0.0
    assert compute_percentile([12.5], 50.0) == 12.5
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0

    cm = compute_conflict_metrics([], supported=True)
    assert cm.precision == 0.0 and cm.recall == 0.0 and cm.f1 == 0.0

    sm = compute_stale_metrics([], cascade_supported=True)
    assert sm.historical_stale_item_rate == 0.0
    assert sm.time_travel_violation_rate == 0.0
    assert sm.cascade_unwarned_rate == 0.0

    dm = compute_duplicate_metrics([])
    assert dm.storage_total_reduction_rate == 0.0
    assert dm.retrieval_duplicate_rate == 0.0

    rm = compute_retrieval_metrics([], warnings_supported=True)
    assert rm.overall_accuracy_at_k == 0.0
    assert rm.warning_compliance_rate == 0.0

    um = compute_update_metrics([], supported=True)
    assert um.subsequent_action_accuracy == 0.0

    rbac = compute_rbac_metrics([], system_name="memorymesh")
    assert rbac.answer_leakage_rate == 0.0 and rbac.graph_leakage_rate == 0.0

    lat = compute_latency_metrics([], total_wall_ms=0.0)
    assert lat.mean_ms == 0.0 and lat.p95_ms == 0.0


def test_conflict_classification_excludes_modify_merge_coexist():
    """Only SUPERSEDE, REJECT, and CONTEST count as conflict actions; MODIFY/MERGE/COEXIST do not."""
    events = [
        EventExecutionRecord(
            scenario_id="S1",
            event_id="e1",
            is_initial=True,
            expected_action="add_new",
            predicted_action="add_new",
            ground_truth_conflict_label="not_applicable",
            expected_final_status="historical",
            actual_final_status="historical",
            mapped_record_id="n1",
        ),
        EventExecutionRecord(
            scenario_id="S1",
            event_id="e2",
            is_initial=False,
            expected_action="modify",
            predicted_action="modify",
            ground_truth_conflict_label="non_conflict",
            expected_final_status="active",
            actual_final_status="active",
            mapped_record_id="n2",
        ),
        EventExecutionRecord(
            scenario_id="S1",
            event_id="e3",
            is_initial=False,
            expected_action="supersede",
            predicted_action="supersede",
            ground_truth_conflict_label="conflict",
            expected_final_status="active",
            actual_final_status="active",
            mapped_record_id="n3",
            pair_conflict_candidate=True,
        ),
        EventExecutionRecord(
            scenario_id="S2",
            event_id="e2",
            is_initial=False,
            expected_action="merge",
            predicted_action="contest",
            ground_truth_conflict_label="non_conflict",
            expected_final_status="active",
            actual_final_status="contested",
            mapped_record_id="n4",
            pair_conflict_candidate=True,
        ),
    ]
    cm = compute_conflict_metrics(events, supported=True)
    assert cm.tp == 1
    assert cm.fp == 1
    assert cm.fn == 0
    assert cm.precision == 0.5
    assert cm.recall == 1.0

    baseline_cm = compute_conflict_metrics(events, supported=False)
    assert baseline_cm.precision == "NOT_SUPPORTED"
    assert baseline_cm.recall == "NOT_SUPPORTED"


def test_retrieval_accuracy_separated_from_warning_compliance():
    """Retrieval relevance accuracy is independent of warning compliance and baselines report NOT_SUPPORTED."""
    queries = [
        QueryEvaluationRecord(
            scenario_id="DEP-01",
            category="dependency_update",
            has_expected_relevant=True,
            raw_recall_hit=True,
            clean_accuracy_hit=True,
            warning_applicable=True,
            warning_compliant=False,
        )
    ]
    mm_ret = compute_retrieval_metrics(queries, warnings_supported=True)
    assert mm_ret.overall_accuracy_at_k == 1.0
    assert mm_ret.warning_compliance_rate == 0.0

    rag_ret = compute_retrieval_metrics(queries, warnings_supported=False)
    assert rag_ret.overall_accuracy_at_k == 1.0
    assert rag_ret.warning_compliance_rate == "NOT_SUPPORTED"


def test_baseline_unsupported_rbac_surfaces_never_reported_as_zero_leakage():
    """Baselines must report NOT_SUPPORTED for excluded/warnings/graph/audit surfaces."""
    records = [
        RBACScenarioRecord(
            scenario_id="STALE-16",
            answer_leaked=False,
            selected_leaked=False,
            positive_control_retrieval_ok=True,
        )
    ]
    meta = compute_rbac_metrics(records, system_name="metadata_rbac_naive_rag")
    assert meta.answer_leakage_rate == 0.0
    assert meta.excluded_leakage_rate == "NOT_SUPPORTED"
    assert meta.warnings_leakage_rate == "NOT_SUPPORTED"
    assert meta.graph_leakage_rate == "NOT_SUPPORTED"
    assert meta.audit_leakage_rate == "NOT_SUPPORTED"
    assert meta.positive_control_warning_accuracy == "NOT_SUPPORTED"


@pytest.fixture(scope="module")
def full_report() -> FullBenchmarkReport:
    return run_benchmark(tracks=("structured", "raw_nl"))


def test_full_structured_and_raw_nl_benchmark_execution(full_report: FullBenchmarkReport):
    """Run all 100 Structured and 86 Raw-NL scenarios deterministically across all 3 systems."""
    assert full_report.total_dataset_scenarios == 100
    assert full_report.total_rbac_scenarios == 25

    structured = full_report.tracks["structured"]
    assert structured.evaluated_scenario_count == 100
    assert structured.not_supported_scenario_count == 0

    mm = structured.systems["memorymesh"]
    nr = structured.systems["naive_rag"]
    mr = structured.systems["metadata_rbac_naive_rag"]

    # MemoryMesh structured performance & invariants
    assert mm.conflict.precision == 1.0
    assert mm.conflict.recall == 1.0
    assert mm.update.subsequent_action_accuracy == 1.0
    assert mm.update.final_status_accuracy == 1.0
    assert mm.retrieval.overall_accuracy_at_k == 1.0
    assert mm.retrieval.warning_compliance_rate == 1.0
    assert mm.retrieval.correction_rate_proxy == 1.0
    assert mm.stale.historical_stale_scenario_rate == 0.0
    assert mm.stale.time_travel_violation_rate == 0.0
    assert mm.stale.cascade_unwarned_rate == 0.0
    assert mm.duplicate.retrieval_duplicate_rate == 0.0
    assert mm.duplicate.storage_total_reduction_rate > 0.5
    assert mm.rbac.answer_leakage_rate == 0.0
    assert mm.rbac.selected_leakage_rate == 0.0
    assert mm.rbac.excluded_leakage_rate == 0.0
    assert mm.rbac.warnings_leakage_rate == 0.0
    assert mm.rbac.graph_leakage_rate == 0.0
    assert mm.rbac.audit_leakage_rate == 0.0
    assert mm.rbac.mapped_exclusion_count_accuracy == 1.0
    assert mm.rbac.positive_control_retrieval_accuracy == 1.0
    assert mm.rbac.positive_control_warning_accuracy == 1.0

    # Baselines report NOT_SUPPORTED for unsupported capabilities and show genuine gaps
    for baseline in (nr, mr):
        assert baseline.conflict.precision == "NOT_SUPPORTED"
        assert baseline.update.subsequent_action_accuracy == "NOT_SUPPORTED"
        assert baseline.retrieval.warning_compliance_rate == "NOT_SUPPORTED"
        assert baseline.stale.cascade_unwarned_rate == "NOT_SUPPORTED"
        assert baseline.rbac.graph_leakage_rate == "NOT_SUPPORTED"
        assert baseline.rbac.audit_leakage_rate == "NOT_SUPPORTED"
        assert baseline.stale.historical_stale_scenario_rate > 0.0
        assert baseline.duplicate.retrieval_duplicate_rate > 0.0

    assert nr.rbac.answer_leakage_rate > 0.8
    assert mr.rbac.answer_leakage_rate == 0.0
    assert mm.retrieval.overall_accuracy_at_k > mr.retrieval.overall_accuracy_at_k

    # Raw-NL track: 86 supported, 14 NOT_SUPPORTED
    raw_nl = full_report.tracks["raw_nl"]
    assert raw_nl.evaluated_scenario_count == 86
    assert raw_nl.not_supported_scenario_count == 14
    assert len(raw_nl.not_supported_scenarios) == 14

    mm_nl = raw_nl.systems["memorymesh"]
    assert mm_nl.scenarios_evaluated == 86
    assert mm_nl.scenarios_not_supported == 14
    assert mm_nl.update.final_status_accuracy == 1.0
    assert mm_nl.retrieval.overall_accuracy_at_k == 1.0
    assert mm_nl.rbac.overall_surface_leakage_rate == 0.0


def test_report_json_and_markdown_export(full_report: FullBenchmarkReport, tmp_path):
    """Benchmark runner writes valid JSON and Markdown reports to disk."""
    json_path, md_path = write_reports(full_report, output_dir=tmp_path)
    assert json_path.exists() and md_path.exists()

    parsed = FullBenchmarkReport.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
    assert parsed.tracks["structured"].systems["memorymesh"].retrieval.overall_accuracy_at_k == 1.0

    md = render_markdown_report(parsed)
    assert "NOT_SUPPORTED" in md
    assert "Standard Naive RAG" in md
    assert "Metadata-RBAC Naive RAG" in md
