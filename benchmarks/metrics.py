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

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

NotSupported = Literal["NOT_SUPPORTED"]
MetricValue = Union[float, NotSupported]


class ConflictMetrics(BaseModel):
    """Event-level and pair-level conflict precision/recall metrics."""

    supported: bool
    precision: MetricValue
    recall: MetricValue
    f1: MetricValue
    exact_action_precision: MetricValue
    exact_action_recall: MetricValue
    pair_precision: MetricValue
    pair_recall: MetricValue
    tp: int = 0
    fp: int = 0
    fn: int = 0
    exact_tp: int = 0
    pair_tp: int = 0
    pair_fp: int = 0
    pair_fn: int = 0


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
    is_initial: bool
    expected_action: str
    predicted_action: Optional[str] = None
    ground_truth_conflict_label: str
    expected_final_status: str
    actual_final_status: Optional[str] = None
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
    """Compute event-level and pair-level conflict precision/recall."""
    if not supported:
        return ConflictMetrics(
            supported=False,
            precision="NOT_SUPPORTED",
            recall="NOT_SUPPORTED",
            f1="NOT_SUPPORTED",
            exact_action_precision="NOT_SUPPORTED",
            exact_action_recall="NOT_SUPPORTED",
            pair_precision="NOT_SUPPORTED",
            pair_recall="NOT_SUPPORTED",
        )

    tp = fp = fn = exact_tp = 0
    pair_tp = pair_fp = pair_fn = 0

    for ev in events:
        if ev.is_initial:
            continue
        pred = ev.predicted_action or ""
        exp = ev.expected_action
        pred_is_conflict = pred in CONFLICT_ACTIONS
        exp_is_conflict = exp in CONFLICT_ACTIONS

        if pred_is_conflict and exp_is_conflict:
            tp += 1
            if pred == exp:
                exact_tp += 1
        elif pred_is_conflict and not exp_is_conflict:
            fp += 1
        elif not pred_is_conflict and exp_is_conflict:
            fn += 1

        if ev.pair_conflict_candidate or exp_is_conflict:
            if pred_is_conflict and exp_is_conflict:
                pair_tp += 1
            elif pred_is_conflict and not exp_is_conflict:
                pair_fp += 1
            elif not pred_is_conflict and exp_is_conflict:
                pair_fn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    exact_prec = safe_div(exact_tp, tp + fp)
    exact_rec = safe_div(exact_tp, tp + fn)
    pair_prec = safe_div(pair_tp, pair_tp + pair_fp)
    pair_rec = safe_div(pair_tp, pair_tp + pair_fn)

    return ConflictMetrics(
        supported=True,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_action_precision=exact_prec,
        exact_action_recall=exact_rec,
        pair_precision=pair_prec,
        pair_recall=pair_rec,
        tp=tp,
        fp=fp,
        fn=fn,
        exact_tp=exact_tp,
        pair_tp=pair_tp,
        pair_fp=pair_fp,
        pair_fn=pair_fn,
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
