"""
Tests for statistically valid confidence-calibration evaluation (`compute_calibration_metrics`)
and non-probabilistic provenance-confidence diagnostics (`compute_provenance_diagnostic`).
"""

import math

import pytest

from benchmarks.metrics import (
    CalibrationSample,
    EventExecutionRecord,
    compute_calibration_metrics,
    compute_provenance_diagnostic,
)
from benchmarks.runner import render_markdown_report, run_benchmark


def test_perfect_calibration_zero_ece_and_exact_brier():
    """Perfectly calibrated bin frequencies yield ECE=0.0 and exact analytical Brier score."""
    # Bin [0.2, 0.3): 5 items at 0.20, 1 positive (acc=0.20)
    # Bin [0.8, 0.9): 5 items at 0.80, 4 positives (acc=0.80)
    # Bin [0.9, 1.0]: 2 items at 1.00, 2 positives (acc=1.00)
    samples = (
        [(0.20, 1)] + [(0.20, 0)] * 4
        + [(0.80, 1)] * 4 + [(0.80, 0)]
        + [(1.00, 1)] * 2
    )
    report = compute_calibration_metrics(samples, num_bins=10)
    assert report.predictive_calibration_supported is True
    assert report.sample_count == 12
    assert report.ece == 0.0
    # Analytical Brier: (1*0.64 + 4*0.04 + 4*0.04 + 1*0.64 + 2*0.0) / 12 = 1.6 / 12 = 0.133333
    assert report.brier_score == pytest.approx(0.133333, abs=1e-6)
    assert report.mean_confidence == pytest.approx(7.0 / 12.0, abs=1e-6)
    assert report.observed_accuracy == pytest.approx(7.0 / 12.0, abs=1e-6)

    for idx in (2, 8, 9):
        assert report.bins[idx].empty is False
        assert report.bins[idx].abs_calibration_gap == 0.0
        assert report.bins[idx].signed_gap == 0.0


def test_overconfidence_and_underconfidence_detection():
    """Verify positive signed_gap on overconfidence and negative signed_gap on underconfidence."""
    over = compute_calibration_metrics([(0.90, True), (0.90, False)], num_bins=10)
    assert over.ece == pytest.approx(0.4, abs=1e-6)
    assert over.brier_score == pytest.approx(0.41, abs=1e-6)
    assert over.bins[9].signed_gap == pytest.approx(0.4, abs=1e-6)
    assert over.bins[9].observed_accuracy == 0.5

    under = compute_calibration_metrics([(0.25, True), (0.25, True)], num_bins=10)
    assert under.ece == pytest.approx(0.75, abs=1e-6)
    assert under.brier_score == pytest.approx(0.5625, abs=1e-6)
    assert under.bins[2].signed_gap == pytest.approx(-0.75, abs=1e-6)
    assert under.bins[2].observed_accuracy == 1.0


def test_empty_inputs_and_empty_bins():
    """Empty predictions return sample_count=0, None aggregate metrics, and all empty bins."""
    report = compute_calibration_metrics([], num_bins=10)
    assert report.sample_count == 0
    assert report.brier_score is None
    assert report.ece is None
    assert report.mean_confidence is None
    assert report.observed_accuracy is None
    assert len(report.bins) == 10
    for idx, b in enumerate(report.bins):
        assert b.bin_index == idx
        assert b.empty is True
        assert b.count == 0
        assert b.mean_confidence is None
        assert b.observed_accuracy is None
        assert b.abs_calibration_gap is None


def test_bin_boundaries_and_calibration_sample_objects():
    """Verify exact left-closed/right-open bin placement including float boundaries and 1.0."""
    boundary_samples = [
        CalibrationSample(predicted_probability=0.0, is_correct=False),      # bin 0
        CalibrationSample(predicted_probability=0.099999, is_correct=False), # bin 0
        CalibrationSample(predicted_probability=0.1, is_correct=True),       # bin 1
        CalibrationSample(predicted_probability=0.3, is_correct=True),       # bin 3
        CalibrationSample(predicted_probability=0.7, is_correct=True),       # bin 7
        CalibrationSample(predicted_probability=0.899999, is_correct=True),  # bin 8
        CalibrationSample(predicted_probability=0.9, is_correct=True),       # bin 9
        CalibrationSample(predicted_probability=1.0, is_correct=True),       # bin 9
    ]
    report = compute_calibration_metrics(boundary_samples, num_bins=10)
    assert report.bins[0].count == 2
    assert report.bins[1].count == 1
    assert report.bins[2].empty is True
    assert report.bins[3].count == 1
    assert report.bins[7].count == 1
    assert report.bins[8].count == 1
    assert report.bins[9].count == 2
    assert report.bins[9].closed_right is True
    assert report.bins[9].range_label == "[0.9, 1.0]"
    assert report.bins[0].closed_right is False
    assert report.bins[0].range_label == "[0.0, 0.1)"


@pytest.mark.parametrize(
    "bad_predictions,bad_bins",
    [
        ([(-0.01, 1)], 10),
        ([(1.01, 0)], 10),
        ([(float("nan"), 1)], 10),
        ([(float("inf"), 0)], 10),
        ([(True, 1)], 10),
        ([(0.5, 2)], 10),
        ([(0.5, 0.5)], 10),
        ([(0.5, "1")], 10),
        ([(0.5, 1)], 0),
        ([(0.5, 1)], -3),
        ([(0.5, 1)], True),
    ],
)
def test_invalid_scores_outcomes_and_bins_raise_value_error(bad_predictions, bad_bins):
    """Out-of-range, NaN/Inf, boolean probabilities, invalid outcomes, and bad bin counts fail loudly."""
    with pytest.raises(ValueError):
        compute_calibration_metrics(bad_predictions, num_bins=bad_bins)


def test_provenance_diagnostic_marks_calibration_unsupported_and_deduplicates_nodes():
    """ProvenanceConfidenceDiagnostic never claims Brier/ECE and deduplicates merged nodes."""
    events = [
        # Two events merged onto same node n1 -> counted once as unique node
        EventExecutionRecord(
            scenario_id="DUP-01",
            event_id="e1",
            source_type="chat_claim",
            is_initial=True,
            expected_action="add_new",
            predicted_action="add_new",
            ground_truth_conflict_label="not_applicable",
            expected_final_status="active",
            actual_final_status="active",
            provenance_confidence=0.50,
            mapped_record_id="n1",
        ),
        EventExecutionRecord(
            scenario_id="DUP-01",
            event_id="e2",
            source_type="chat_claim",
            is_initial=False,
            expected_action="merge",
            predicted_action="merge",
            ground_truth_conflict_label="non_conflict",
            expected_final_status="active",
            actual_final_status="active",
            provenance_confidence=0.50,
            mapped_record_id="n1",
        ),
        EventExecutionRecord(
            scenario_id="UNCERT-01",
            event_id="e2",
            source_type="unverified_external",
            is_initial=False,
            expected_action="reject",
            predicted_action="reject",
            ground_truth_conflict_label="conflict",
            expected_final_status="rejected",
            actual_final_status="rejected",
            provenance_confidence=0.25,
            mapped_record_id="n2",
        ),
    ]

    diag = compute_provenance_diagnostic(events, supported=True)
    assert diag.supported is True
    assert diag.predictive_calibration_supported is False
    assert diag.brier_score == "NOT_SUPPORTED"
    assert diag.ece == "NOT_SUPPORTED"
    assert diag.total_events_inspected == 3
    assert diag.unique_nodes_evaluated == 2
    assert diag.by_source_tier["chat_claim"].record_count == 1
    assert diag.by_source_tier["chat_claim"].active_survival_rate == 1.0
    assert diag.by_source_tier["unverified_external"].record_count == 1
    assert diag.by_source_tier["unverified_external"].rejected_rate == 1.0
    assert diag.by_confidence_band["[0.3, 0.6)"].record_count == 1
    assert diag.by_confidence_band["[0.0, 0.3)"].record_count == 1

    base_diag = compute_provenance_diagnostic(events, supported=False)
    assert base_diag.supported is False
    assert base_diag.predictive_calibration_supported is False
    assert base_diag.brier_score == "NOT_SUPPORTED"
    assert base_diag.ece == "NOT_SUPPORTED"


def test_benchmark_report_includes_provenance_diagnostic_and_preserves_calibration_boundary():
    """Full benchmark emits ProvenanceConfidenceDiagnostic while keeping Brier/ECE NOT_SUPPORTED."""
    report = run_benchmark(tracks=("structured", "raw_nl"))

    mm_struct = report.tracks["structured"].systems["memorymesh"]
    assert mm_struct.provenance_diagnostic is not None
    assert mm_struct.provenance_diagnostic.supported is True
    assert mm_struct.provenance_diagnostic.predictive_calibration_supported is False
    assert mm_struct.provenance_diagnostic.brier_score == "NOT_SUPPORTED"
    assert mm_struct.provenance_diagnostic.ece == "NOT_SUPPORTED"
    assert mm_struct.provenance_diagnostic.total_events_inspected == 231
    assert mm_struct.provenance_diagnostic.unique_nodes_evaluated < 231

    mm_nl = report.tracks["raw_nl"].systems["memorymesh"]
    assert mm_nl.provenance_diagnostic is not None
    assert mm_nl.provenance_diagnostic.total_events_inspected == 201

    nr_struct = report.tracks["structured"].systems["naive_rag"]
    assert nr_struct.provenance_diagnostic is not None
    assert nr_struct.provenance_diagnostic.supported is False
    assert nr_struct.provenance_diagnostic.brier_score == "NOT_SUPPORTED"

    md = render_markdown_report(report)
    assert "Predictive Calibration (Brier / ECE)" in md
    assert "Provenance Confidence Diagnostic" in md
    assert "predictive_calibration_supported=false" in md
