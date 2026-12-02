"""
Unit and integration tests for independent Conflict Detection Precision, Recall, F1,
per-outcome classification, category-wise aggregation, and failure reporting.
"""

from benchmarks.metrics import (
    EventExecutionRecord,
    compute_conflict_metrics,
)
from benchmarks.runner import render_markdown_report, run_benchmark


def _make_event(
    *,
    scenario_id: str,
    event_id: str,
    expected_action: str,
    predicted_action: str | None,
    ground_truth_conflict_label: str,
    category: str = "contradictory",
    is_initial: bool = False,
) -> EventExecutionRecord:
    return EventExecutionRecord(
        scenario_id=scenario_id,
        event_id=event_id,
        category=category,
        is_initial=is_initial,
        expected_action=expected_action,
        predicted_action=predicted_action,
        ground_truth_conflict_label=ground_truth_conflict_label,
        expected_final_status="active",
        actual_final_status="active",
        mapped_record_id=f"node_{scenario_id}_{event_id}",
        pair_conflict_candidate=not is_initial,
    )


def test_correct_detections_across_all_supported_outcomes():
    """Perfect predictions across contradiction, supersession, rejection, coexistence, modification, merge."""
    events = [
        _make_event(
            scenario_id="S1",
            event_id="e1",
            expected_action="add_new",
            predicted_action="add_new",
            ground_truth_conflict_label="not_applicable",
            is_initial=True,
        ),
        _make_event(
            scenario_id="CONTRA-01",
            event_id="e2",
            expected_action="contest",
            predicted_action="contest",
            ground_truth_conflict_label="conflict",
            category="contradictory",
        ),
        _make_event(
            scenario_id="STALE-01",
            event_id="e2",
            expected_action="supersede",
            predicted_action="supersede",
            ground_truth_conflict_label="conflict",
            category="outdated_stale",
        ),
        _make_event(
            scenario_id="UNCERT-01",
            event_id="e2",
            expected_action="reject",
            predicted_action="reject",
            ground_truth_conflict_label="conflict",
            category="uncertain_unverified",
        ),
        _make_event(
            scenario_id="CTX-01",
            event_id="e2",
            expected_action="coexist",
            predicted_action="coexist",
            ground_truth_conflict_label="non_conflict",
            category="context_switching",
        ),
        _make_event(
            scenario_id="STALE-02",
            event_id="e2",
            expected_action="modify",
            predicted_action="modify",
            ground_truth_conflict_label="non_conflict",
            category="outdated_stale",
        ),
        _make_event(
            scenario_id="DUP-01",
            event_id="e2",
            expected_action="merge",
            predicted_action="merge",
            ground_truth_conflict_label="non_conflict",
            category="duplicate",
        ),
    ]

    cm = compute_conflict_metrics(events, supported=True)
    assert cm.tp == 3
    assert cm.fp == 0
    assert cm.fn == 0
    assert cm.precision == 1.0
    assert cm.recall == 1.0
    assert cm.f1 == 1.0
    assert cm.exact_action_precision == 1.0
    assert cm.exact_action_recall == 1.0
    assert cm.exact_action_f1 == 1.0
    assert cm.failure_cases == []

    expected_labels = {
        "contest": ("contradiction", True),
        "supersede": ("supersession", True),
        "reject": ("rejection", True),
        "coexist": ("coexistence", False),
        "modify": ("modification", False),
        "merge": ("merge_dedup", False),
    }
    for action, (label, is_conflict) in expected_labels.items():
        om = cm.per_outcome[action]
        assert om.label == label
        assert om.is_conflict_outcome is is_conflict
        assert om.support == 1
        assert om.tp == 1 and om.fp == 0 and om.fn == 0
        assert om.precision == 1.0 and om.recall == 1.0 and om.f1 == 1.0


def test_missed_conflicts_false_negatives_and_failure_details():
    """Missed conflicts increment FN, lower recall/F1, and emit scenario-level failure details."""
    events = [
        _make_event(
            scenario_id="CONTRA-02",
            event_id="e2",
            expected_action="contest",
            predicted_action="contest",
            ground_truth_conflict_label="conflict",
            category="contradictory",
        ),
        _make_event(
            scenario_id="STALE-05",
            event_id="e2",
            expected_action="supersede",
            predicted_action="merge",
            ground_truth_conflict_label="conflict",
            category="outdated_stale",
        ),
        _make_event(
            scenario_id="UNCERT-03",
            event_id="e2",
            expected_action="reject",
            predicted_action="coexist",
            ground_truth_conflict_label="conflict",
            category="uncertain_unverified",
        ),
    ]

    cm = compute_conflict_metrics(events, supported=True)
    assert cm.tp == 1
    assert cm.fp == 0
    assert cm.fn == 2
    assert cm.precision == 1.0
    assert cm.recall == 0.3333
    assert cm.f1 == 0.5

    assert cm.per_outcome["supersede"].fn == 1
    assert cm.per_outcome["supersede"].recall == 0.0
    assert cm.per_outcome["merge"].fp == 1
    assert cm.per_outcome["reject"].fn == 1
    assert cm.per_outcome["coexist"].fp == 1

    assert len(cm.failure_cases) == 2
    assert {f.scenario_id for f in cm.failure_cases} == {"STALE-05", "UNCERT-03"}
    assert all(f.failure_type == "false_negative" for f in cm.failure_cases)


def test_false_alarms_false_positives_and_failure_details():
    """False alarms increment FP, lower precision/F1, and record scenario IDs."""
    events = [
        _make_event(
            scenario_id="STALE-01",
            event_id="e2",
            expected_action="supersede",
            predicted_action="supersede",
            ground_truth_conflict_label="conflict",
            category="outdated_stale",
        ),
        _make_event(
            scenario_id="CTX-04",
            event_id="e2",
            expected_action="coexist",
            predicted_action="supersede",
            ground_truth_conflict_label="non_conflict",
            category="context_switching",
        ),
        _make_event(
            scenario_id="DUP-07",
            event_id="e2",
            expected_action="merge",
            predicted_action="contest",
            ground_truth_conflict_label="non_conflict",
            category="duplicate",
        ),
    ]

    cm = compute_conflict_metrics(events, supported=True)
    assert cm.tp == 1
    assert cm.fp == 2
    assert cm.fn == 0
    assert cm.precision == 0.3333
    assert cm.recall == 1.0
    assert cm.f1 == 0.5

    assert cm.per_outcome["supersede"].tp == 1
    assert cm.per_outcome["supersede"].fp == 1
    assert cm.per_outcome["supersede"].precision == 0.5
    assert cm.per_outcome["coexist"].fn == 1

    assert len(cm.failure_cases) == 2
    assert {f.scenario_id for f in cm.failure_cases} == {"CTX-04", "DUP-07"}
    assert all(f.failure_type == "false_positive" for f in cm.failure_cases)


def test_distinguishes_conflict_detection_from_resolution_mismatch():
    """Detecting a conflict with wrong resolution action yields binary TP but independent exact-action loss."""
    events = [
        _make_event(
            scenario_id="CONTRA-08",
            event_id="e2",
            expected_action="contest",
            predicted_action="supersede",
            ground_truth_conflict_label="conflict",
            category="contradictory",
        ),
        _make_event(
            scenario_id="STALE-01",
            event_id="e2",
            expected_action="supersede",
            predicted_action="supersede",
            ground_truth_conflict_label="conflict",
            category="outdated_stale",
        ),
        _make_event(
            scenario_id="DUP-01",
            event_id="e2",
            expected_action="merge",
            predicted_action="reject",
            ground_truth_conflict_label="non_conflict",
            category="duplicate",
        ),
    ]

    cm = compute_conflict_metrics(events, supported=True)
    # Binary conflict detection: 2 TP, 1 FP, 0 FN -> P=0.6667, R=1.0, F1=0.8
    assert cm.tp == 2 and cm.fp == 1 and cm.fn == 0
    assert cm.precision == 0.6667 and cm.recall == 1.0 and cm.f1 == 0.8
    # Exact-action conflict resolution: only 1 of 2 TP matched exact action -> P=0.3333, R=0.5, F1=0.4
    assert cm.exact_tp == 1
    assert cm.exact_action_precision == 0.3333
    assert cm.exact_action_recall == 0.5
    assert cm.exact_action_f1 == 0.4
    assert cm.per_outcome["contest"].fn == 1 and cm.per_outcome["contest"].recall == 0.0
    assert cm.per_outcome["supersede"].tp == 1 and cm.per_outcome["supersede"].fp == 1
    assert cm.per_outcome["reject"].fp == 1 and cm.per_outcome["reject"].precision == 0.0
    assert {f.failure_type for f in cm.failure_cases} == {"resolution_mismatch", "false_positive"}
    assert {f.scenario_id for f in cm.failure_cases} == {"CONTRA-08", "DUP-01"}


def test_empty_and_zero_denominator_conventions():
    """Empty inputs, initial-only inputs, all-FP, and all-FN handle zero denominators cleanly."""
    # Empty list
    empty_cm = compute_conflict_metrics([], supported=True)
    assert empty_cm.precision == 0.0
    assert empty_cm.recall == 0.0
    assert empty_cm.f1 == 0.0
    assert empty_cm.exact_action_f1 == 0.0
    assert empty_cm.per_category == {}
    assert empty_cm.failure_cases == []
    assert "0.0" in empty_cm.zero_denominator_convention

    # Only initial events (ignored for conflict detection)
    init_only = [
        _make_event(
            scenario_id="S0",
            event_id="e1",
            expected_action="add_new",
            predicted_action="add_new",
            ground_truth_conflict_label="not_applicable",
            is_initial=True,
        )
    ]
    init_cm = compute_conflict_metrics(init_only, supported=True)
    assert init_cm.tp == 0 and init_cm.fp == 0 and init_cm.fn == 0
    assert init_cm.precision == 0.0 and init_cm.recall == 0.0 and init_cm.f1 == 0.0

    # False alarms only (tp=0, fp=1, fn=0) -> recall denominator=0, f1=0.0
    fp_only = [
        _make_event(
            scenario_id="DUP-02",
            event_id="e2",
            expected_action="merge",
            predicted_action="reject",
            ground_truth_conflict_label="non_conflict",
            category="duplicate",
        )
    ]
    fp_cm = compute_conflict_metrics(fp_only, supported=True)
    assert fp_cm.precision == 0.0 and fp_cm.recall == 0.0 and fp_cm.f1 == 0.0

    # Missed conflicts only (tp=0, fp=0, fn=1) -> precision denominator=0, f1=0.0
    fn_only = [
        _make_event(
            scenario_id="STALE-03",
            event_id="e2",
            expected_action="supersede",
            predicted_action="merge",
            ground_truth_conflict_label="conflict",
            category="outdated_stale",
        )
    ]
    fn_cm = compute_conflict_metrics(fn_only, supported=True)
    assert fn_cm.precision == 0.0 and fn_cm.recall == 0.0 and fn_cm.f1 == 0.0

    # Unsupported baseline
    unsupported_cm = compute_conflict_metrics(fn_only, supported=False)
    assert unsupported_cm.precision == "NOT_SUPPORTED"
    assert unsupported_cm.recall == "NOT_SUPPORTED"
    assert unsupported_cm.f1 == "NOT_SUPPORTED"
    assert unsupported_cm.exact_action_f1 == "NOT_SUPPORTED"


def test_category_wise_aggregation_and_na_convention():
    """
    Category-wise metrics return None (N/A) when denominator==0 (zero support and zero
    predicted positives), while preserving genuine 0.0 whenever a denominator > 0.
    """
    events = [
        # contradictory: 2 TP, 0 FP, 1 FN -> P=1.0, R=0.6667, F1=0.8
        _make_event(
            scenario_id="CONTRA-01",
            event_id="e2",
            expected_action="contest",
            predicted_action="contest",
            ground_truth_conflict_label="conflict",
            category="contradictory",
        ),
        _make_event(
            scenario_id="CONTRA-02",
            event_id="e2",
            expected_action="reject",
            predicted_action="reject",
            ground_truth_conflict_label="conflict",
            category="contradictory",
        ),
        _make_event(
            scenario_id="CONTRA-03",
            event_id="e2",
            expected_action="supersede",
            predicted_action="merge",
            ground_truth_conflict_label="conflict",
            category="contradictory",
        ),
        # duplicate: 0 TP, 1 FP, 0 FN -> P=0.0 (denom=1), R=None (denom=0), F1=0.0 (denom=1)
        _make_event(
            scenario_id="DUP-01",
            event_id="e2",
            expected_action="merge",
            predicted_action="contest",
            ground_truth_conflict_label="non_conflict",
            category="duplicate",
        ),
        # outdated_stale: 0 TP, 1 FP, 1 FN -> all denominators > 0, all genuine 0.0
        _make_event(
            scenario_id="STALE-01",
            event_id="e2",
            expected_action="supersede",
            predicted_action="merge",
            ground_truth_conflict_label="conflict",
            category="outdated_stale",
        ),
        _make_event(
            scenario_id="STALE-02",
            event_id="e2",
            expected_action="modify",
            predicted_action="supersede",
            ground_truth_conflict_label="non_conflict",
            category="outdated_stale",
        ),
        # context_switching: 0 support, 0 predicted positives -> N/A (None) for P, R, F1
        _make_event(
            scenario_id="CTX-01",
            event_id="e2",
            expected_action="coexist",
            predicted_action="coexist",
            ground_truth_conflict_label="non_conflict",
            category="context_switching",
        ),
    ]

    cm = compute_conflict_metrics(events, supported=True)
    contra = cm.per_category["contradictory"]
    assert contra.total_subsequent_events == 3
    assert contra.support == 3
    assert contra.predicted_positives == 2
    assert contra.tp == 2 and contra.fp == 0 and contra.fn == 1
    assert contra.precision == 1.0
    assert contra.recall == 0.6667
    assert contra.f1 == 0.8

    dup = cm.per_category["duplicate"]
    assert dup.total_subsequent_events == 1
    assert dup.support == 0 and dup.predicted_positives == 1
    assert dup.tp == 0 and dup.fp == 1 and dup.fn == 0
    assert dup.precision == 0.0
    assert dup.recall is None
    assert dup.f1 == 0.0

    stale = cm.per_category["outdated_stale"]
    assert stale.support == 1 and stale.predicted_positives == 1
    assert stale.tp == 0 and stale.fp == 1 and stale.fn == 1
    assert stale.precision == 0.0
    assert stale.recall == 0.0
    assert stale.f1 == 0.0

    ctx = cm.per_category["context_switching"]
    assert ctx.total_subsequent_events == 1
    assert ctx.support == 0 and ctx.predicted_positives == 0
    assert ctx.tp == 0 and ctx.fp == 0 and ctx.fn == 0
    assert ctx.precision is None
    assert ctx.recall is None
    assert ctx.f1 is None


def test_benchmark_report_integrates_per_outcome_and_per_category_metrics():
    """Full benchmark preserves existing scores, marks zero-support categories N/A, and excludes unsupported raw-NL."""
    report = run_benchmark(tracks=("structured", "raw_nl"))
    mm_struct = report.tracks["structured"].systems["memorymesh"].conflict
    assert mm_struct.precision == 1.0
    assert mm_struct.recall == 1.0
    assert mm_struct.f1 == 1.0
    assert mm_struct.exact_action_f1 == 1.0
    assert mm_struct.tp == 64 and mm_struct.fp == 0 and mm_struct.fn == 0
    assert mm_struct.failure_cases == []

    # Categories with zero ground-truth conflict support and zero FP show None (N/A)
    for zero_cat in ("context_switching", "duplicate"):
        cat_m = mm_struct.per_category[zero_cat]
        assert cat_m.support == 0 and cat_m.predicted_positives == 0
        assert cat_m.precision is None and cat_m.recall is None and cat_m.f1 is None

    # Raw-NL track evaluates only the 86 supported scenarios (55 conflict events, not 64)
    mm_nl = report.tracks["raw_nl"].systems["memorymesh"].conflict
    assert mm_nl.tp == 55 and mm_nl.fp == 0 and mm_nl.fn == 0
    assert report.tracks["raw_nl"].not_supported_scenario_count == 14

    # Verify exact dataset outcome supports on structured track (total 112 subsequent events)
    assert mm_struct.per_outcome["contest"].support == 11
    assert mm_struct.per_outcome["supersede"].support == 37
    assert mm_struct.per_outcome["reject"].support == 16
    assert mm_struct.per_outcome["coexist"].support == 15
    assert mm_struct.per_outcome["modify"].support == 6
    assert mm_struct.per_outcome["merge"].support == 27
    assert set(mm_struct.per_category.keys()) == {
        "context_switching",
        "contradictory",
        "dependency_update",
        "duplicate",
        "outdated_stale",
        "uncertain_unverified",
    }

    md = render_markdown_report(report)
    assert "Conflict F1 (Event)" in md
    assert "Conflict & Resolution Outcome Metrics" in md
    assert "Conflict Detection by Category" in md
    assert "| N/A | N/A | N/A |" in md


def test_no_ground_truth_leakage_into_engine_or_predicted_action(tmp_path, monkeypatch):
    """
    Verify _evaluate_memorymesh_scenario never passes expected_action or
    ground_truth_conflict_label into MemoryEngine.ingest, raw-NL omits structured fields,
    and predicted_action reflects actual engine output even when the engine errs.
    """
    from benchmarks.dataset import load_dataset_json
    from benchmarks.runner import _evaluate_memorymesh_scenario
    from memorymesh.engine import MemoryEngine
    from memorymesh.models import IngestionResult, ResolutionAction

    ds = load_dataset_json()
    scenario = next(s for s in ds.scenarios if s.scenario_id == "STALE-01")
    captured_kwargs: list[dict] = []
    orig_ingest = MemoryEngine.ingest

    def spy_ingest(self, **kwargs):
        captured_kwargs.append(dict(kwargs))
        res = orig_ingest(self, **kwargs)
        # Force a wrong prediction on subsequent events to prove metrics read engine output, not ground truth
        if len(captured_kwargs) > len(scenario.initial_events):
            return IngestionResult(
                action=ResolutionAction.MERGE,
                primary_node=res.primary_node,
                explanation="Forced wrong action for leakage test",
            )
        return res

    monkeypatch.setattr(MemoryEngine, "ingest", spy_ingest)

    ev_recs, _, _, _ = _evaluate_memorymesh_scenario(
        scenario,
        db_path=tmp_path / "leak_check.db",
        raw_nl=True,
    )

    for kw in captured_kwargs:
        assert "expected_action" not in kw
        assert "ground_truth_conflict_label" not in kw
        # Raw-NL track must NOT pass structured entity/attribute/value/context_scope
        assert "entity" not in kw
        assert "attribute" not in kw
        assert "value" not in kw
        assert "context_scope" not in kw

    sub_recs = [r for r in ev_recs if not r.is_initial]
    assert sub_recs[0].expected_action == "supersede"
    assert sub_recs[0].predicted_action == "merge"

    cm = compute_conflict_metrics(ev_recs, supported=True)
    assert cm.tp == 0 and cm.fn == 1 and cm.recall == 0.0 and cm.f1 == 0.0
    assert cm.failure_cases[0].scenario_id == "STALE-01"
    assert cm.failure_cases[0].failure_type == "false_negative"
