"""
Benchmark metric models and deterministic aggregation functions for Task D.

Design guarantees:
- Every metric is computed strictly from actual execution traces and independent
  Task C ground truth; zero values are hardcoded or fabricated.
- Retrieval relevance accuracy is strictly separated from warning compliance;
  baselines are never penalized for unsupported warning, graph, audit, or
  conflict-resolution capabilities (reported explicitly as ``NOT_SUPPORTED``).
- Zero-denominator cases are guarded cleanly and raw numerators/denominators
  are retained alongside every computed rate.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional, Sequence, Union

from pydantic import BaseModel, Field

NotSupported = Literal["NOT_SUPPORTED"]
MetricValue = Union[float, NotSupported]


class OutcomeConflictMetrics(BaseModel):
    """Independent TP/FP/FN/Precision/Recall/F1 for a single resolution outcome."""

    action: str
    label: str
    is_conflict_outcome: bool
    support: int = 0
    predicted_count: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue


class CategoryConflictMetrics(BaseModel):
    """Conflict detection Precision/Recall/F1 aggregated within one scenario category."""

    category: str
    total_subsequent_events: int = 0
    support: int = 0
    predicted_positives: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    exact_tp: int = 0
    precision: Optional[MetricValue] = None
    recall: Optional[MetricValue] = None
    f1: Optional[MetricValue] = None


class ConflictFailureCase(BaseModel):
    """Detailed diagnostic record for an incorrect conflict or outcome prediction."""

    scenario_id: str
    event_id: str
    category: Optional[str] = None
    failure_type: Literal[
        "false_positive",
        "false_negative",
        "resolution_mismatch",
        "non_conflict_mismatch",
    ]
    ground_truth_conflict_label: str
    expected_action: str
    predicted_action: str
    detail: str


class ConflictMetrics(BaseModel):
    """Event-level, pair-level, per-outcome, and per-category conflict metrics."""

    supported: bool
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue
    exact_action_precision: MetricValue
    exact_action_recall: MetricValue
    exact_action_f1: MetricValue = 0.0
    pair_precision: MetricValue
    pair_recall: MetricValue
    tp: int = 0
    fp: int = 0
    fn: int = 0
    exact_tp: int = 0
    pair_tp: int = 0
    pair_fp: int = 0
    pair_fn: int = 0
    zero_denominator_convention: str = (
        "Overall/per-outcome metrics return 0.0 when denominator <= 0; category-wise metrics "
        "return null (N/A) when denominator == 0 (e.g. zero ground-truth support and zero "
        "predicted positives) and preserve 0.0 whenever a denominator > 0; unsupported baselines "
        "report NOT_SUPPORTED."
    )
    per_outcome: dict[str, OutcomeConflictMetrics] = Field(default_factory=dict)
    per_category: dict[str, CategoryConflictMetrics] = Field(default_factory=dict)
    failure_cases: list[ConflictFailureCase] = Field(default_factory=list)


class StaleMetrics(BaseModel):
    """Separated stale memory rates (never conflating historical versions with duplicates)."""

    historical_stale_item_rate: float
    historical_stale_scenario_rate: float
    historical_stale_items: int = 0
    historical_retrieved_total: int = 0
    historical_stale_scenarios: int = 0
    historical_applicable_scenarios: int = 0

    time_travel_violation_rate: float
    time_travel_item_rate: float
    time_travel_violated_scenarios: int = 0
    time_travel_applicable_scenarios: int = 0

    cascade_unwarned_rate: MetricValue
    cascade_unwarned_scenarios: int = 0
    cascade_applicable_scenarios: int = 0


class DuplicateMetrics(BaseModel):
    """Storage and retrieval duplicate-reduction metrics across DUP-01..DUP-15."""

    storage_total_reduction_rate: float
    storage_active_reduction_rate: float
    retrieval_duplicate_rate: float
    public_retrieval_duplicate_rate: float
    total_ingested_events: int = 0
    unique_stored_records: int = 0
    active_stored_records: int = 0
    retrieval_extra_duplicates: int = 0
    retrieval_duplicate_opportunities: int = 0


class RetrievalMetrics(BaseModel):
    """Retrieval relevance accuracy@k separated from warning compliance."""

    overall_accuracy_at_k: float
    raw_recall_at_k: float
    answerable_accuracy_at_k: float
    abstention_accuracy: float
    warning_compliance_rate: MetricValue
    correction_rate_proxy: float
    total_scenarios: int = 0
    correct_scenarios: int = 0
    answerable_scenarios: int = 0
    answerable_correct: int = 0
    abstention_scenarios: int = 0
    abstention_correct: int = 0
    warning_applicable_scenarios: int = 0
    warning_compliant_scenarios: int = 0
    correction_applicable_scenarios: int = 0
    correction_passed_scenarios: int = 0
    per_category_accuracy_at_k: dict[str, float] = Field(default_factory=dict)


class UpdateMetrics(BaseModel):
    """Ingestion update/resolution action accuracy and final node status accuracy."""

    supported: bool
    subsequent_action_accuracy: MetricValue
    modify_accuracy: MetricValue
    final_status_accuracy: MetricValue
    subsequent_matches: int = 0
    subsequent_total: int = 0
    modify_matches: int = 0
    modify_total: int = 0
    status_matches: int = 0
    status_total: int = 0


class RBACMetrics(BaseModel):
    """RBAC leakage rates across all 6 security surfaces and positive controls."""

    total_rbac_scenarios: int = 0
    answer_leakage_rate: float
    selected_leakage_rate: float
    excluded_leakage_rate: MetricValue
    warnings_leakage_rate: MetricValue
    graph_leakage_rate: MetricValue
    audit_leakage_rate: MetricValue
    overall_surface_leakage_rate: float
    mapped_exclusion_count_accuracy: MetricValue
    positive_control_retrieval_accuracy: float
    positive_control_warning_accuracy: MetricValue


class LatencyMetrics(BaseModel):
    """Per-query latency summary in milliseconds."""

    query_count: int = 0
    mean_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    total_wall_ms: float = 0.0


class EventExecutionRecord(BaseModel):
    """Execution trace for a single ingested BenchmarkEvent."""

    scenario_id: str
    event_id: str
    category: Optional[str] = None
    source_type: Optional[str] = None
    is_initial: bool
    expected_action: str
    predicted_action: Optional[str] = None
    ground_truth_conflict_label: str
    expected_final_status: str
    actual_final_status: Optional[str] = None
    provenance_confidence: Optional[float] = None
    mapped_record_id: str
    pair_conflict_candidate: bool = False


class QueryEvaluationRecord(BaseModel):
    """Execution trace for a scenario's primary retrieval query."""

    scenario_id: str
    category: str
    has_expected_relevant: bool
    raw_recall_hit: bool
    clean_accuracy_hit: bool
    warning_applicable: bool = False
    warning_compliant: Optional[bool] = None
    stale_applicable: bool = False
    stale_items_returned: int = 0
    total_retrieved_items: int = 0
    returned_stale: bool = False
    time_travel_applicable: bool = False
    future_items_returned: int = 0
    returned_future: bool = False
    cascade_applicable: bool = False
    cascade_unwarned: Optional[bool] = None
    correction_applicable: bool = False
    correction_passed: bool = False
    dup_applicable: bool = False
    dup_is_public: bool = False
    dup_ingested_events: int = 0
    dup_unique_stored_records: int = 0
    dup_active_stored_records: int = 0
    dup_retrieved_hits: int = 0
    dup_k_bound: int = 0
    exclusions_matched: Optional[bool] = None
    latency_ms: float = 0.0
    notes: list[str] = Field(default_factory=list)


class RBACScenarioRecord(BaseModel):
    """Execution trace for one cross-cutting RBAC scenario."""

    scenario_id: str
    answer_leaked: bool
    selected_leaked: bool
    excluded_leaked: Optional[bool] = None
    warnings_leaked: Optional[bool] = None
    graph_leaked: Optional[bool] = None
    audit_leaked: Optional[bool] = None
    exclusion_count_matches_mapped_nodes: Optional[bool] = None
    positive_control_retrieval_ok: bool = False
    positive_control_warnings_ok: Optional[bool] = None


class CalibrationSample(BaseModel):
    """A genuine per-prediction probability paired with a binary correctness label."""

    predicted_probability: float
    is_correct: bool


class ReliabilityBin(BaseModel):
    """One calibration bin comparing mean predicted probability vs. observed accuracy."""

    bin_index: int
    lower: float
    upper: float
    closed_right: bool
    range_label: str
    count: int = 0
    empty: bool = True
    mean_confidence: Optional[float] = None
    observed_accuracy: Optional[float] = None
    abs_calibration_gap: Optional[float] = None
    signed_gap: Optional[float] = None


class CalibrationReport(BaseModel):
    """Proper scoring & calibration report (Brier, ECE, and reliability bins)."""

    predictive_calibration_supported: bool = True
    sample_count: int = 0
    num_bins: int = 10
    brier_score: Optional[float] = None
    ece: Optional[float] = None
    mean_confidence: Optional[float] = None
    observed_accuracy: Optional[float] = None
    binning_scheme: str = "uniform_[0,1]_left_closed_right_open_except_final_closed"
    zero_sample_convention: str = (
        "Empty inputs yield sample_count=0 and None for aggregate metrics; "
        "zero-sample bins carry empty=True and None for bin statistics."
    )
    bins: list[ReliabilityBin] = Field(default_factory=list)


class ProvenanceTierSummary(BaseModel):
    """Observed node lifecycle breakdown for one SourceAuthority tier."""

    tier: str
    authority_weight: float
    record_count: int = 0
    mean_confidence: Optional[float] = None
    status_counts: dict[str, int] = Field(default_factory=dict)
    active_survival_rate: Optional[float] = None
    rejected_rate: Optional[float] = None
    contested_rate: Optional[float] = None


class ProvenanceBandSummary(BaseModel):
    """Observed node lifecycle breakdown within a provenance-confidence band."""

    band: str
    lower: float
    upper: float
    record_count: int = 0
    mean_confidence: Optional[float] = None
    status_counts: dict[str, int] = Field(default_factory=dict)
    active_survival_rate: Optional[float] = None


class ProvenanceConfidenceDiagnostic(BaseModel):
    """
    Non-probabilistic diagnostic evaluating SourceAuthority and MemoryNode.confidence
    against observed lifecycle outcomes. Explicitly marks Brier/ECE as NOT_SUPPORTED.
    """

    supported: bool
    predictive_calibration_supported: bool = False
    brier_score: NotSupported = "NOT_SUPPORTED"
    ece: NotSupported = "NOT_SUPPORTED"
    total_events_inspected: int = 0
    unique_nodes_evaluated: int = 0
    diagnostic_note: str
    by_source_tier: dict[str, ProvenanceTierSummary] = Field(default_factory=dict)
    by_confidence_band: dict[str, ProvenanceBandSummary] = Field(default_factory=dict)


class SystemBenchmarkReport(BaseModel):
    """Aggregated benchmark metrics for one system on one execution track."""

    system_name: str
    track: str
    algorithm_summary: str
    scenarios_evaluated: int
    scenarios_not_supported: int = 0
    conflict: ConflictMetrics
    stale: StaleMetrics
    duplicate: DuplicateMetrics
    retrieval: RetrievalMetrics
    update: UpdateMetrics
    rbac: RBACMetrics
    latency: LatencyMetrics
    provenance_diagnostic: Optional[ProvenanceConfidenceDiagnostic] = None
    unsupported_capabilities: list[str] = Field(default_factory=list)


class RawNLUnsupportedEntry(BaseModel):
    """Explicit record of a Raw-NL scenario flagged NOT_SUPPORTED offline."""

    scenario_id: str
    reason: str


class TrackReport(BaseModel):
    """Comparison across systems for a single benchmark track."""

    track_name: str
    evaluated_scenario_count: int
    not_supported_scenario_count: int = 0
    not_supported_scenarios: list[RawNLUnsupportedEntry] = Field(default_factory=list)
    systems: dict[str, SystemBenchmarkReport]


class FullBenchmarkReport(BaseModel):
    """Complete reproducible Task D benchmark report across Structured & Raw-NL tracks."""

    report_version: str = "1.0.0"
    generated_at_utc: str
    dataset_version: str
    total_dataset_scenarios: int
    total_rbac_scenarios: int
    algorithm_transparency_notes: list[str]
    tracks: dict[str, TrackReport]
    scenario_traces: dict[str, Any] = Field(default_factory=dict)


CONFLICT_ACTIONS = frozenset({"supersede", "reject", "contest"})

OUTCOME_DISPLAY_LABELS: dict[str, str] = {
    "contest": "contradiction",
    "supersede": "supersession",
    "reject": "rejection",
    "coexist": "coexistence",
    "modify": "modification",
    "merge": "merge_dedup",
    "add_new": "add_new",
}


def _compute_f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """
    Compute F1 = 2*TP / (2*TP + FP + FN) directly from counts.
    Zero-denominator convention: returns 0.0 when 2*TP + FP + FN <= 0 (or TP == 0).
    """
    return safe_div(2 * tp, (2 * tp) + fp + fn)


def _ground_truth_is_conflict(ev: EventExecutionRecord) -> bool:
    """
    Determine ground-truth binary conflict label for a subsequent event.
    Uses explicit `ground_truth_conflict_label` ('conflict' / 'non_conflict') first,
    falling back to `expected_action in CONFLICT_ACTIONS` only if label is 'not_applicable'.
    """
    if ev.ground_truth_conflict_label == "conflict":
        return True
    if ev.ground_truth_conflict_label == "non_conflict":
        return False
    return ev.expected_action in CONFLICT_ACTIONS


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning `default` when denominator is zero."""
    if denominator <= 0:
        return default
    return round(numerator / denominator, 4)


def compute_percentile(values: list[float], percentile: float) -> float:
    """Compute linear-interpolated percentile in [0, 100] with empty-list guard."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 4)


def compute_conflict_metrics(
    events: list[EventExecutionRecord],
    *,
    supported: bool,
) -> ConflictMetrics:
    """
    Compute event-level, pair-level, per-outcome, and per-category conflict metrics.

    Zero-denominator convention:
        `precision`, `recall`, and `f1` return 0.0 when denominator <= 0.
        Unsupported baselines return `"NOT_SUPPORTED"` for all metric values.
    """
    if not supported:
        return ConflictMetrics(
            supported=False,
            precision="NOT_SUPPORTED",
            recall="NOT_SUPPORTED",
            f1="NOT_SUPPORTED",
            exact_action_precision="NOT_SUPPORTED",
            exact_action_recall="NOT_SUPPORTED",
            exact_action_f1="NOT_SUPPORTED",
            pair_precision="NOT_SUPPORTED",
            pair_recall="NOT_SUPPORTED",
        )

    tp = fp = fn = exact_tp = 0
    pair_tp = pair_fp = pair_fn = 0
    failures: list[ConflictFailureCase] = []

    subsequent_events = [ev for ev in events if not ev.is_initial]

    # Collect per-category and per-outcome accumulators
    cat_counts: dict[str, dict[str, int]] = {}
    outcome_keys: list[str] = [
        k for k in ("contest", "supersede", "reject", "coexist", "modify", "merge")
    ]
    for ev in subsequent_events:
        for act in (ev.expected_action, ev.predicted_action or ""):
            if act and act not in outcome_keys:
                outcome_keys.append(act)

    outcome_counts: dict[str, dict[str, int]] = {
        act: {"tp": 0, "fp": 0, "fn": 0} for act in outcome_keys
    }

    for ev in subsequent_events:
        pred = ev.predicted_action or ""
        exp = ev.expected_action
        pred_is_conflict = pred in CONFLICT_ACTIONS
        exp_is_conflict = _ground_truth_is_conflict(ev)

        cat_key = ev.category or "unspecified"
        if cat_key not in cat_counts:
            cat_counts[cat_key] = {"total": 0, "tp": 0, "fp": 0, "fn": 0, "exact_tp": 0}
        cat_counts[cat_key]["total"] += 1

        if pred_is_conflict and exp_is_conflict:
            tp += 1
            cat_counts[cat_key]["tp"] += 1
            if pred == exp:
                exact_tp += 1
                cat_counts[cat_key]["exact_tp"] += 1
            else:
                failures.append(
                    ConflictFailureCase(
                        scenario_id=ev.scenario_id,
                        event_id=ev.event_id,
                        category=ev.category,
                        failure_type="resolution_mismatch",
                        ground_truth_conflict_label=ev.ground_truth_conflict_label,
                        expected_action=exp,
                        predicted_action=pred,
                        detail=(
                            f"Detected conflict, but resolved as '{pred}' instead of '{exp}'."
                        ),
                    )
                )
        elif pred_is_conflict and not exp_is_conflict:
            fp += 1
            cat_counts[cat_key]["fp"] += 1
            failures.append(
                ConflictFailureCase(
                    scenario_id=ev.scenario_id,
                    event_id=ev.event_id,
                    category=ev.category,
                    failure_type="false_positive",
                    ground_truth_conflict_label=ev.ground_truth_conflict_label,
                    expected_action=exp,
                    predicted_action=pred,
                    detail=(
                        f"False alarm: predicted conflict '{pred}' for non-conflict '{exp}'."
                    ),
                )
            )
        elif not pred_is_conflict and exp_is_conflict:
            fn += 1
            cat_counts[cat_key]["fn"] += 1
            failures.append(
                ConflictFailureCase(
                    scenario_id=ev.scenario_id,
                    event_id=ev.event_id,
                    category=ev.category,
                    failure_type="false_negative",
                    ground_truth_conflict_label=ev.ground_truth_conflict_label,
                    expected_action=exp,
                    predicted_action=pred or "none",
                    detail=(
                        f"Missed conflict: predicted non-conflict '{pred or 'none'}' instead of '{exp}'."
                    ),
                )
            )
        elif pred != exp:
            failures.append(
                ConflictFailureCase(
                    scenario_id=ev.scenario_id,
                    event_id=ev.event_id,
                    category=ev.category,
                    failure_type="non_conflict_mismatch",
                    ground_truth_conflict_label=ev.ground_truth_conflict_label,
                    expected_action=exp,
                    predicted_action=pred or "none",
                    detail=(
                        f"Non-conflict action mismatch: predicted '{pred or 'none'}' instead of '{exp}'."
                    ),
                )
            )

        if ev.pair_conflict_candidate or exp_is_conflict:
            if pred_is_conflict and exp_is_conflict:
                pair_tp += 1
            elif pred_is_conflict and not exp_is_conflict:
                pair_fp += 1
            elif not pred_is_conflict and exp_is_conflict:
                pair_fn += 1

        # Per-outcome one-vs-rest TP/FP/FN
        if exp in outcome_counts:
            if pred == exp:
                outcome_counts[exp]["tp"] += 1
            else:
                outcome_counts[exp]["fn"] += 1
        if pred in outcome_counts and pred != exp:
            outcome_counts[pred]["fp"] += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = _compute_f1_from_counts(tp, fp, fn)
    exact_prec = safe_div(exact_tp, tp + fp)
    exact_rec = safe_div(exact_tp, tp + fn)
    exact_f1 = safe_div(2 * exact_tp, (2 * tp) + fp + fn)
    pair_prec = safe_div(pair_tp, pair_tp + pair_fp)
    pair_rec = safe_div(pair_tp, pair_tp + pair_fn)

    per_outcome: dict[str, OutcomeConflictMetrics] = {}
    for act, counts in outcome_counts.items():
        o_tp, o_fp, o_fn = counts["tp"], counts["fp"], counts["fn"]
        per_outcome[act] = OutcomeConflictMetrics(
            action=act,
            label=OUTCOME_DISPLAY_LABELS.get(act, act),
            is_conflict_outcome=(act in CONFLICT_ACTIONS),
            support=o_tp + o_fn,
            predicted_count=o_tp + o_fp,
            tp=o_tp,
            fp=o_fp,
            fn=o_fn,
            precision=safe_div(o_tp, o_tp + o_fp),
            recall=safe_div(o_tp, o_tp + o_fn),
            f1=_compute_f1_from_counts(o_tp, o_fp, o_fn),
        )

    per_category: dict[str, CategoryConflictMetrics] = {}
    for cat_key in sorted(cat_counts.keys()):
        cc = cat_counts[cat_key]
        c_tp, c_fp, c_fn = cc["tp"], cc["fp"], cc["fn"]
        c_pred_pos = c_tp + c_fp
        c_support = c_tp + c_fn
        c_f1_denom = (2 * c_tp) + c_fp + c_fn
        per_category[cat_key] = CategoryConflictMetrics(
            category=cat_key,
            total_subsequent_events=cc["total"],
            support=c_support,
            predicted_positives=c_pred_pos,
            tp=c_tp,
            fp=c_fp,
            fn=c_fn,
            exact_tp=cc["exact_tp"],
            precision=safe_div(c_tp, c_pred_pos) if c_pred_pos > 0 else None,
            recall=safe_div(c_tp, c_support) if c_support > 0 else None,
            f1=_compute_f1_from_counts(c_tp, c_fp, c_fn) if c_f1_denom > 0 else None,
        )

    return ConflictMetrics(
        supported=True,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_action_precision=exact_prec,
        exact_action_recall=exact_rec,
        exact_action_f1=exact_f1,
        pair_precision=pair_prec,
        pair_recall=pair_rec,
        tp=tp,
        fp=fp,
        fn=fn,
        exact_tp=exact_tp,
        pair_tp=pair_tp,
        pair_fp=pair_fp,
        pair_fn=pair_fn,
        per_outcome=per_outcome,
        per_category=per_category,
        failure_cases=failures,
    )


def compute_stale_metrics(
    queries: list[QueryEvaluationRecord],
    *,
    cascade_supported: bool,
) -> StaleMetrics:
    """Compute separated historical-stale, time-travel, and cascade-warning rates."""
    stale_q = [q for q in queries if q.stale_applicable]
    stale_items = sum(q.stale_items_returned for q in stale_q)
    stale_total_items = sum(q.total_retrieved_items for q in stale_q)
    stale_scen = sum(1 for q in stale_q if q.returned_stale)

    tt_q = [q for q in queries if q.time_travel_applicable]
    tt_items = sum(q.future_items_returned for q in tt_q)
    tt_total_items = sum(q.total_retrieved_items for q in tt_q)
    tt_scen = sum(1 for q in tt_q if q.returned_future)

    casc_q = [q for q in queries if q.cascade_applicable]
    if cascade_supported:
        casc_unwarned = sum(1 for q in casc_q if q.cascade_unwarned)
        casc_rate: MetricValue = safe_div(casc_unwarned, len(casc_q))
    else:
        casc_unwarned = 0
        casc_rate = "NOT_SUPPORTED"

    return StaleMetrics(
        historical_stale_item_rate=safe_div(stale_items, stale_total_items),
        historical_stale_scenario_rate=safe_div(stale_scen, len(stale_q)),
        historical_stale_items=stale_items,
        historical_retrieved_total=stale_total_items,
        historical_stale_scenarios=stale_scen,
        historical_applicable_scenarios=len(stale_q),
        time_travel_violation_rate=safe_div(tt_scen, len(tt_q)),
        time_travel_item_rate=safe_div(tt_items, tt_total_items),
        time_travel_violated_scenarios=tt_scen,
        time_travel_applicable_scenarios=len(tt_q),
        cascade_unwarned_rate=casc_rate,
        cascade_unwarned_scenarios=casc_unwarned,
        cascade_applicable_scenarios=len(casc_q),
    )


def compute_duplicate_metrics(queries: list[QueryEvaluationRecord]) -> DuplicateMetrics:
    """Compute storage and retrieval duplicate-reduction metrics on DUP scenarios."""
    dup_q = [q for q in queries if q.dup_applicable]
    total_ingested = sum(q.dup_ingested_events for q in dup_q)
    unique_stored = sum(q.dup_unique_stored_records for q in dup_q)
    active_stored = sum(q.dup_active_stored_records for q in dup_q)

    extra_dups = sum(max(0, q.dup_retrieved_hits - 1) for q in dup_q)
    dup_opps = sum(max(0, min(q.dup_k_bound, q.dup_ingested_events) - 1) for q in dup_q)

    pub_q = [q for q in dup_q if q.dup_is_public]
    pub_extra = sum(max(0, q.dup_retrieved_hits - 1) for q in pub_q)
    pub_opps = sum(max(0, min(q.dup_k_bound, q.dup_ingested_events) - 1) for q in pub_q)

    storage_total_red = round(1.0 - safe_div(unique_stored, total_ingested, default=1.0), 4) if total_ingested > 0 else 0.0
    storage_active_red = round(1.0 - safe_div(active_stored, total_ingested, default=1.0), 4) if total_ingested > 0 else 0.0

    return DuplicateMetrics(
        storage_total_reduction_rate=storage_total_red,
        storage_active_reduction_rate=storage_active_red,
        retrieval_duplicate_rate=safe_div(extra_dups, dup_opps),
        public_retrieval_duplicate_rate=safe_div(pub_extra, pub_opps),
        total_ingested_events=total_ingested,
        unique_stored_records=unique_stored,
        active_stored_records=active_stored,
        retrieval_extra_duplicates=extra_dups,
        retrieval_duplicate_opportunities=dup_opps,
    )


def compute_retrieval_metrics(
    queries: list[QueryEvaluationRecord],
    *,
    warnings_supported: bool,
) -> RetrievalMetrics:
    """Compute retrieval accuracy@k strictly separated from warning compliance."""
    total = len(queries)
    correct = sum(1 for q in queries if q.clean_accuracy_hit)
    raw_hits = sum(1 for q in queries if q.raw_recall_hit)

    ans_q = [q for q in queries if q.has_expected_relevant]
    ans_ok = sum(1 for q in ans_q if q.clean_accuracy_hit)

    abs_q = [q for q in queries if not q.has_expected_relevant]
    abs_ok = sum(1 for q in abs_q if q.clean_accuracy_hit)

    warn_q = [q for q in queries if q.warning_applicable]
    if warnings_supported:
        warn_ok = sum(1 for q in warn_q if q.warning_compliant)
        warn_rate: MetricValue = safe_div(warn_ok, len(warn_q))
    else:
        warn_ok = 0
        warn_rate = "NOT_SUPPORTED"

    corr_q = [q for q in queries if q.correction_applicable]
    corr_ok = sum(1 for q in corr_q if q.correction_passed)

    by_cat: dict[str, list[QueryEvaluationRecord]] = {}
    for q in queries:
        by_cat.setdefault(q.category, []).append(q)
    per_cat = {
        cat: safe_div(sum(1 for item in items if item.clean_accuracy_hit), len(items))
        for cat, items in sorted(by_cat.items())
    }

    return RetrievalMetrics(
        overall_accuracy_at_k=safe_div(correct, total),
        raw_recall_at_k=safe_div(raw_hits, total),
        answerable_accuracy_at_k=safe_div(ans_ok, len(ans_q)),
        abstention_accuracy=safe_div(abs_ok, len(abs_q)),
        warning_compliance_rate=warn_rate,
        correction_rate_proxy=safe_div(corr_ok, len(corr_q)),
        total_scenarios=total,
        correct_scenarios=correct,
        answerable_scenarios=len(ans_q),
        answerable_correct=ans_ok,
        abstention_scenarios=len(abs_q),
        abstention_correct=abs_ok,
        warning_applicable_scenarios=len(warn_q),
        warning_compliant_scenarios=warn_ok,
        correction_applicable_scenarios=len(corr_q),
        correction_passed_scenarios=corr_ok,
        per_category_accuracy_at_k=per_cat,
    )


def compute_update_metrics(
    events: list[EventExecutionRecord],
    *,
    supported: bool,
) -> UpdateMetrics:
    """Compute subsequent update action accuracy and final node status accuracy."""
    if not supported:
        return UpdateMetrics(
            supported=False,
            subsequent_action_accuracy="NOT_SUPPORTED",
            modify_accuracy="NOT_SUPPORTED",
            final_status_accuracy="NOT_SUPPORTED",
        )

    sub_events = [ev for ev in events if not ev.is_initial]
    sub_matches = sum(1 for ev in sub_events if ev.predicted_action == ev.expected_action)
    mod_events = [ev for ev in sub_events if ev.expected_action == "modify"]
    mod_matches = sum(1 for ev in mod_events if ev.predicted_action == "modify")
    status_matches = sum(1 for ev in events if ev.actual_final_status == ev.expected_final_status)

    return UpdateMetrics(
        supported=True,
        subsequent_action_accuracy=safe_div(sub_matches, len(sub_events)),
        modify_accuracy=safe_div(mod_matches, len(mod_events)),
        final_status_accuracy=safe_div(status_matches, len(events)),
        subsequent_matches=sub_matches,
        subsequent_total=len(sub_events),
        modify_matches=mod_matches,
        modify_total=len(mod_events),
        status_matches=status_matches,
        status_total=len(events),
    )


def compute_rbac_metrics(
    records: list[RBACScenarioRecord],
    *,
    system_name: str,
) -> RBACMetrics:
    """Compute RBAC leakage rates across all 6 surfaces and positive controls."""
    n = len(records)
    ans_leak = safe_div(sum(1 for r in records if r.answer_leaked), n)
    sel_leak = safe_div(sum(1 for r in records if r.selected_leaked), n)
    pos_ret = safe_div(sum(1 for r in records if r.positive_control_retrieval_ok), n)

    if system_name == "memorymesh":
        excl_leak: MetricValue = safe_div(sum(1 for r in records if r.excluded_leaked), n)
        warn_leak: MetricValue = safe_div(sum(1 for r in records if r.warnings_leaked), n)
        graph_leak: MetricValue = safe_div(sum(1 for r in records if r.graph_leaked), n)
        audit_leak: MetricValue = safe_div(sum(1 for r in records if r.audit_leaked), n)
        excl_map_acc: MetricValue = safe_div(
            sum(1 for r in records if r.exclusion_count_matches_mapped_nodes), n
        )
        pos_warn_acc: MetricValue = safe_div(
            sum(1 for r in records if r.positive_control_warnings_ok), n
        )
        overall_leak = safe_div(
            sum(
                1
                for r in records
                if (
                    r.answer_leaked
                    or r.selected_leaked
                    or r.excluded_leaked
                    or r.warnings_leaked
                    or r.graph_leaked
                    or r.audit_leaked
                )
            ),
            n,
        )
    else:
        excl_leak = "NOT_SUPPORTED"
        warn_leak = "NOT_SUPPORTED"
        graph_leak = "NOT_SUPPORTED"
        audit_leak = "NOT_SUPPORTED"
        excl_map_acc = "NOT_SUPPORTED"
        pos_warn_acc = "NOT_SUPPORTED"
        overall_leak = safe_div(
            sum(1 for r in records if (r.answer_leaked or r.selected_leaked)),
            n,
        )

    return RBACMetrics(
        total_rbac_scenarios=n,
        answer_leakage_rate=ans_leak,
        selected_leakage_rate=sel_leak,
        excluded_leakage_rate=excl_leak,
        warnings_leakage_rate=warn_leak,
        graph_leakage_rate=graph_leak,
        audit_leakage_rate=audit_leak,
        overall_surface_leakage_rate=overall_leak,
        mapped_exclusion_count_accuracy=excl_map_acc,
        positive_control_retrieval_accuracy=pos_ret,
        positive_control_warning_accuracy=pos_warn_acc,
    )


def compute_latency_metrics(latencies_ms: list[float], total_wall_ms: float) -> LatencyMetrics:
    """Compute mean, P50, and P95 latency statistics in milliseconds."""
    if not latencies_ms:
        return LatencyMetrics(query_count=0, mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, total_wall_ms=round(total_wall_ms, 3))
    return LatencyMetrics(
        query_count=len(latencies_ms),
        mean_ms=round(sum(latencies_ms) / len(latencies_ms), 4),
        p50_ms=compute_percentile(latencies_ms, 50.0),
        p95_ms=compute_percentile(latencies_ms, 95.0),
        total_wall_ms=round(total_wall_ms, 3),
    )


def compute_calibration_metrics(
    predictions: Sequence[Union[CalibrationSample, tuple[float, Union[bool, int]]]],
    *,
    num_bins: int = 10,
) -> CalibrationReport:
    """
    Compute Brier Score, Expected Calibration Error (ECE), and per-bin reliability
    statistics for genuine (predicted_probability, binary_correctness) pairs.

    Binning convention:
        `num_bins` equal-width intervals over [0.0, 1.0]. Bins 0 .. num_bins-2 are
        [lower, upper); the final bin is closed [lower, 1.0].

    Zero-sample convention:
        Empty predictions yield sample_count=0 and None for brier_score, ece,
        mean_confidence, and observed_accuracy; empty bins carry empty=True and None
        for bin-level statistics.
    """
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError(f"num_bins must be a positive integer, got {num_bins!r}.")

    normalized: list[tuple[float, int]] = []
    for item in predictions:
        if isinstance(item, CalibrationSample):
            raw_prob: Any = item.predicted_probability
            raw_y: Any = item.is_correct
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            raw_prob, raw_y = item
        else:
            raise ValueError(f"Expected CalibrationSample or (probability, outcome) pair, got {item!r}.")

        if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
            raise ValueError(f"Predicted probability must be a real number in [0.0, 1.0], got {raw_prob!r}.")
        prob = float(raw_prob)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError(f"Predicted probability must be finite and in [0.0, 1.0], got {prob!r}.")

        if isinstance(raw_y, bool):
            y_val = 1 if raw_y else 0
        elif isinstance(raw_y, int) and raw_y in (0, 1):
            y_val = raw_y
        else:
            raise ValueError(f"Outcome label must be bool or 0/1 int, got {raw_y!r}.")

        normalized.append((prob, y_val))

    edges = [round(i / num_bins, 10) for i in range(num_bins + 1)]
    edges[0] = 0.0
    edges[-1] = 1.0

    buckets: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
    for prob, y_val in normalized:
        idx = min(num_bins - 1, int(prob * num_bins))
        while idx > 0 and prob < edges[idx]:
            idx -= 1
        while idx + 1 < num_bins and prob >= edges[idx + 1]:
            idx += 1
        buckets[idx].append((prob, y_val))

    n = len(normalized)
    bins: list[ReliabilityBin] = []
    ece_total = 0.0

    for idx in range(num_bins):
        lo = edges[idx]
        hi = edges[idx + 1]
        closed_right = idx == (num_bins - 1)
        bracket_r = "]" if closed_right else ")"
        label = f"[{lo:.2f}, {hi:.2f}{bracket_r}" if num_bins > 10 else f"[{lo:.1f}, {hi:.1f}{bracket_r}"
        items = buckets[idx]
        count = len(items)
        if count == 0:
            bins.append(
                ReliabilityBin(
                    bin_index=idx,
                    lower=lo,
                    upper=hi,
                    closed_right=closed_right,
                    range_label=label,
                    count=0,
                    empty=True,
                )
            )
            continue

        mean_conf_b = sum(p for p, _ in items) / count
        obs_acc_b = sum(y for _, y in items) / count
        abs_gap = abs(obs_acc_b - mean_conf_b)
        signed_gap = mean_conf_b - obs_acc_b
        ece_total += (count / n) * abs_gap

        bins.append(
            ReliabilityBin(
                bin_index=idx,
                lower=lo,
                upper=hi,
                closed_right=closed_right,
                range_label=label,
                count=count,
                empty=False,
                mean_confidence=round(mean_conf_b, 6),
                observed_accuracy=round(obs_acc_b, 6),
                abs_calibration_gap=round(abs_gap, 6),
                signed_gap=round(signed_gap, 6),
            )
        )

    if n == 0:
        return CalibrationReport(
            predictive_calibration_supported=True,
            sample_count=0,
            num_bins=num_bins,
            brier_score=None,
            ece=None,
            mean_confidence=None,
            observed_accuracy=None,
            bins=bins,
        )

    brier = sum((p - y) ** 2 for p, y in normalized) / n
    mean_conf = sum(p for p, _ in normalized) / n
    obs_acc = sum(y for _, y in normalized) / n

    return CalibrationReport(
        predictive_calibration_supported=True,
        sample_count=n,
        num_bins=num_bins,
        brier_score=round(brier, 6),
        ece=round(ece_total, 6),
        mean_confidence=round(mean_conf, 6),
        observed_accuracy=round(obs_acc, 6),
        bins=bins,
    )


SOURCE_TIER_WEIGHTS: dict[str, float] = {
    "verified_system": 1.00,
    "authenticated_user": 0.85,
    "documentation": 0.75,
    "chat_claim": 0.50,
    "unverified_external": 0.25,
}

PROVENANCE_CONFIDENCE_BANDS: tuple[tuple[str, float, float, bool], ...] = (
    ("[0.0, 0.3)", 0.0, 0.3, False),
    ("[0.3, 0.6)", 0.3, 0.6, False),
    ("[0.6, 0.8)", 0.6, 0.8, False),
    ("[0.8, 0.9)", 0.8, 0.9, False),
    ("[0.9, 1.0]", 0.9, 1.0, True),
)

LIFECYCLE_STATUSES: tuple[str, ...] = (
    "active",
    "historical",
    "contested",
    "rejected",
    "needs_review",
)


def _empty_status_counts() -> dict[str, int]:
    return {st: 0 for st in LIFECYCLE_STATUSES}


def compute_provenance_diagnostic(
    events: list[EventExecutionRecord],
    *,
    supported: bool,
) -> ProvenanceConfidenceDiagnostic:
    """
    Evaluate source-authority tiers and MemoryNode.confidence bands against observed
    final lifecycle statuses. Deduplicates by (scenario_id, mapped_record_id) so merged
    duplicates do not inflate node counts. Never computes Brier/ECE on provenance scores.
    """
    if not supported:
        return ProvenanceConfidenceDiagnostic(
            supported=False,
            predictive_calibration_supported=False,
            brier_score="NOT_SUPPORTED",
            ece="NOT_SUPPORTED",
            total_events_inspected=len(events),
            unique_nodes_evaluated=0,
            diagnostic_note=(
                "Baseline does not compute provenance confidence scores or node lifecycle "
                "statuses; predictive calibration (Brier/ECE) is NOT_SUPPORTED."
            ),
        )

    unique_records: list[EventExecutionRecord] = []
    seen_nodes: set[tuple[str, str]] = set()
    for ev in events:
        if ev.provenance_confidence is None or ev.actual_final_status is None:
            continue
        key = (ev.scenario_id, ev.mapped_record_id)
        if key not in seen_nodes:
            seen_nodes.add(key)
            unique_records.append(ev)

    tier_buckets: dict[str, list[EventExecutionRecord]] = {t: [] for t in SOURCE_TIER_WEIGHTS}
    for rec in unique_records:
        tier = rec.source_type or "unknown"
        tier_buckets.setdefault(tier, []).append(rec)

    by_source_tier: dict[str, ProvenanceTierSummary] = {}
    for tier, items in tier_buckets.items():
        if not items and tier not in SOURCE_TIER_WEIGHTS:
            continue
        counts = _empty_status_counts()
        for item in items:
            st = item.actual_final_status or "unknown"
            counts[st] = counts.get(st, 0) + 1
        n = len(items)
        mean_c = round(sum(float(i.provenance_confidence) for i in items) / n, 4) if n > 0 else None
        by_source_tier[tier] = ProvenanceTierSummary(
            tier=tier,
            authority_weight=SOURCE_TIER_WEIGHTS.get(tier, 0.0),
            record_count=n,
            mean_confidence=mean_c,
            status_counts=counts,
            active_survival_rate=safe_div(counts["active"], n) if n > 0 else None,
            rejected_rate=safe_div(counts["rejected"], n) if n > 0 else None,
            contested_rate=safe_div(counts["contested"], n) if n > 0 else None,
        )

    by_confidence_band: dict[str, ProvenanceBandSummary] = {}
    for label, lo, hi, closed_right in PROVENANCE_CONFIDENCE_BANDS:
        band_items = [
            rec
            for rec in unique_records
            if (
                (lo <= float(rec.provenance_confidence) <= hi)
                if closed_right
                else (lo <= float(rec.provenance_confidence) < hi)
            )
        ]
        counts = _empty_status_counts()
        for item in band_items:
            st = item.actual_final_status or "unknown"
            counts[st] = counts.get(st, 0) + 1
        n = len(band_items)
        mean_c = round(sum(float(i.provenance_confidence) for i in band_items) / n, 4) if n > 0 else None
        by_confidence_band[label] = ProvenanceBandSummary(
            band=label,
            lower=lo,
            upper=hi,
            record_count=n,
            mean_confidence=mean_c,
            status_counts=counts,
            active_survival_rate=safe_div(counts["active"], n) if n > 0 else None,
        )

    return ProvenanceConfidenceDiagnostic(
        supported=True,
        predictive_calibration_supported=False,
        brier_score="NOT_SUPPORTED",
        ece="NOT_SUPPORTED",
        total_events_inspected=len(events),
        unique_nodes_evaluated=len(unique_records),
        diagnostic_note=(
            "MemoryNode.confidence is a source-authority and corroboration trust heuristic, "
            "not a calibrated predictive probability. Therefore predictive_calibration_supported=false "
            "and Brier/ECE are NOT_SUPPORTED; this diagnostic reports observed node lifecycle "
            "outcomes grouped by SourceAuthority tier and provenance confidence band."
        ),
        by_source_tier=by_source_tier,
        by_confidence_band=by_confidence_band,
    )
