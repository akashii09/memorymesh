"""
Deterministic Benchmark Runner & Report Generator for MemoryMesh (Task D).

Executes the 100-scenario Task C dataset across:
1. MemoryMesh (isolated temporary SQLite databases, offline local LLMAdapter)
2. Standard Naive RAG (append-only TF-IDF baseline)
3. Metadata-RBAC Naive RAG (chunk-ACL TF-IDF baseline)

Supports both Structured (100 scenarios) and Raw-NL offline (86 supported
scenarios + 14 explicitly flagged NOT_SUPPORTED) tracks, generating reproducible
JSON and Markdown reports.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Optional

from benchmarks.dataset import load_dataset_json
from benchmarks.metrics import (
    EventExecutionRecord,
    FullBenchmarkReport,
    QueryEvaluationRecord,
    RBACScenarioRecord,
    RawNLUnsupportedEntry,
    SystemBenchmarkReport,
    TrackReport,
    compute_conflict_metrics,
    compute_duplicate_metrics,
    compute_latency_metrics,
    compute_provenance_diagnostic,
    compute_rbac_metrics,
    compute_retrieval_metrics,
    compute_stale_metrics,
    compute_update_metrics,
)
from benchmarks.naive_rag import MetadataRBACNaiveRAG, NaiveRAGBaseline
from benchmarks.schema import (
    BenchmarkDataset,
    BenchmarkScenario,
    ExpectedExclusionReason,
    ExpectedNodeStatus,
)
from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import MemoryStatus, SourceAuthority, SourceProvenance
from memorymesh.retriever import ExclusionReason, MemoryRetriever
from memorymesh.store import MemoryGraphStore

DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent / "reports"

ALGORITHM_TRANSPARENCY_NOTES = [
    "MemoryMesh performs structured claim extraction/ingestion, transactional conflict resolution "
    "(SUPERSEDE/REJECT/CONTEST/MODIFY/MERGE/COEXIST), temporal interval filtering [valid_from, valid_to), "
    "BFS dependency cascades (NEEDS_REVIEW), composite scoring (lexical+context+confidence+recency), "
    "and RBAC gating across retrieval, graph, and audit.",
    "Standard Naive RAG and Metadata-RBAC Naive RAG are independent stdlib-only append-only TF-IDF "
    "cosine baselines with newest-first tie-breaking; they perform no conflict resolution, deduplication, "
    "temporal filtering, context filtering, or warning generation, and explicitly mark graph & audit as NOT_SUPPORTED.",
    "Retrieval relevance accuracy@k is evaluated independently from warning compliance; baselines are "
    "never penalized for unsupported warning, graph, audit, or update-resolution capabilities.",
    "In DUP-13 and DUP-14, MemoryMesh merges restricted duplicates into 1 MemoryNode (emitting 1 redacted "
    "ACCESS_DENIED record), whereas Naive RAG stores and filters individual chunks (3 and 2 chunks).",
    "Offline Raw-NL evaluation runs deterministically with memorymesh_llm_mode='local' over the 86 "
    "empirically supported scenarios; the 14 complex prose/naming scenarios are reported as NOT_SUPPORTED.",
    "Synthetic Benchmark Limitation: All 100 scenarios are deterministic synthetic test cases created to verify "
    "rule accuracy, temporal intervals, conflict resolution, and RBAC isolation; benchmark scores do not establish "
    "general real-world production accuracy on unseen noisy text.",
    "Raw-NL Boundary: On the Raw-NL track (86 supported), claim extraction parses entity/attribute/value/context_scope "
    "from prose via _extract_locally(), while valid_from timestamps, depends_on_ids, is_modification flags, allowed_roles, "
    "and query as_of/context_filter remain supplied by scenario metadata (NL temporal/context parsing is evaluated separately in benchmarks/temporal_context_eval.py).",
    "Duplicate Metric Scope: retrieval_duplicate_rate includes unauthorized RBAC duplicate scenarios (where filtering yields 0 hits) "
    "in its denominator, whereas public_retrieval_duplicate_rate isolates public duplicate scenarios.",
]


def _stale_and_future_event_ids(scenario: BenchmarkScenario) -> tuple[set[str], set[str]]:
    """Derive stale (historical at query as_of) and future (post-as_of) event IDs from ground truth."""
    all_events = [*scenario.initial_events, *scenario.subsequent_events]
    stale_ids = {
        eid
        for eid, st in scenario.expected_final_statuses.items()
        if st == ExpectedNodeStatus.HISTORICAL and not scenario.time_travel_past_query
    }
    for eid, reason in scenario.expected_excluded_events.items():
        if reason == ExpectedExclusionReason.HISTORICAL_OUTDATED:
            stale_ids.add(eid)

    future_ids = {ev.event_id for ev in all_events if ev.timestamp > scenario.query.as_of}
    return stale_ids, future_ids


def _forbidden_distractor_ids(
    scenario: BenchmarkScenario,
    event_to_record: dict[str, str],
    relevant_record_ids: set[str],
) -> set[str]:
    """Identify mapped record IDs that must NOT be selected in a clean top-k answer."""
    stale_ids, future_ids = _stale_and_future_event_ids(scenario)
    bad_eids = set(scenario.expected_excluded_events.keys()) | stale_ids | future_ids
    for eid, st in scenario.expected_final_statuses.items():
        if st in (ExpectedNodeStatus.REJECTED, ExpectedNodeStatus.CONTESTED):
            bad_eids.add(eid)
    return {event_to_record[eid] for eid in bad_eids if eid in event_to_record} - relevant_record_ids


def _check_retrieval_relevance(
    *,
    expected_groups: list[list[str]],
    expected_truth_values: list[str],
    event_to_record: dict[str, str],
    selected_record_ids: list[str],
    selected_texts: list[str],
    selected_values: list[str],
    distractor_record_ids: set[str],
) -> tuple[bool, bool]:
    """
    Evaluate retrieval relevance independent of warnings.
    Returns (raw_recall_hit, clean_accuracy_hit).
    """
    if not expected_groups:
        empty_ok = len(selected_record_ids) == 0
        return empty_ok, empty_ok

    selected_set = set(selected_record_ids)
    group_hit = any(
        bool({event_to_record[eid] for eid in grp} & selected_set)
        for grp in expected_groups
    )
    truth_ok = all(
        (tv in selected_values) or any(tv in txt for txt in selected_texts)
        for tv in expected_truth_values
    )
    raw_hit = group_hit and truth_ok
    clean_hit = raw_hit and not bool(selected_set & distractor_record_ids)
    return raw_hit, clean_hit


def _check_warnings(expected_warnings: list[str], actual_warnings: list[str]) -> bool:
    """Verify required warning keywords appear and unexpected warnings do not."""
    if not expected_warnings:
        return len(actual_warnings) == 0
    return all(any(exp in w for w in actual_warnings) for exp in expected_warnings)


def _evaluate_memorymesh_scenario(
    scenario: BenchmarkScenario,
    *,
    db_path: Path,
    raw_nl: bool,
) -> tuple[
    list[EventExecutionRecord],
    QueryEvaluationRecord,
    Optional[RBACScenarioRecord],
    dict[str, Any],
]:
    """Run one scenario against an isolated MemoryMesh SQLite database."""
    store = MemoryGraphStore(str(db_path))
    try:
        adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))
        engine = MemoryEngine(store=store, llm_adapter=adapter)
        retriever = MemoryRetriever(store=store, llm_adapter=adapter)

        all_events = [*scenario.initial_events, *scenario.subsequent_events]
        event_to_node: dict[str, str] = {}
        event_records: list[EventExecutionRecord] = []
        active_scopes_seen: set[tuple[str, str, tuple[tuple[str, str], ...]]] = set()
        initial_count = len(scenario.initial_events)

        for idx, ev in enumerate(all_events):
            is_initial = idx < initial_count
            dep_ids = [event_to_node[d] for d in ev.depends_on_events]
            scope_key = (ev.entity, ev.attribute, tuple(sorted(ev.context_scope.items())))
            had_prior_scope = scope_key in active_scopes_seen

            ingest_kwargs: dict[str, Any] = {
                "content": ev.content,
                "provenance": SourceProvenance(
                    source_id=ev.source_id,
                    source_type=SourceAuthority(ev.source_type.value),
                    verified=ev.verified,
                ),
                "allowed_roles": ev.allowed_roles,
                "valid_from": ev.timestamp,
                "depends_on_ids": dep_ids,
                "is_modification": ev.is_modification,
            }
            if not raw_nl:
                ingest_kwargs.update(
                    {
                        "entity": ev.entity,
                        "attribute": ev.attribute,
                        "value": ev.value,
                        "context_scope": ev.context_scope,
                    }
                )

            res = engine.ingest(**ingest_kwargs)
            event_to_node[ev.event_id] = res.primary_node.id
            active_scopes_seen.add(scope_key)

            event_records.append(
                EventExecutionRecord(
                    scenario_id=scenario.scenario_id,
                    event_id=ev.event_id,
                    category=scenario.category.value,
                    source_type=ev.source_type.value,
                    is_initial=is_initial,
                    expected_action=ev.expected_action.value,
                    predicted_action=res.action.value,
                    ground_truth_conflict_label=ev.ground_truth_conflict_label.value,
                    expected_final_status=scenario.expected_final_statuses[ev.event_id].value,
                    mapped_record_id=res.primary_node.id,
                    pair_conflict_candidate=(not is_initial and had_prior_scope),
                )
            )

        for rec in event_records:
            node = store.get_node(rec.mapped_record_id)
            rec.actual_final_status = node.status.value if node else None
            rec.provenance_confidence = node.confidence if node else None

        qres = retriever.retrieve(
            question=scenario.query.question,
            caller_role=scenario.query.caller_role,
            as_of=scenario.query.as_of,
            context_filter=scenario.query.context_filter,
            k=scenario.query.k,
        )

        selected_nids = [m.node.id for m in qres.selected_memories]
        selected_texts = [m.node.content for m in qres.selected_memories]
        selected_vals = [m.node.value for m in qres.selected_memories]
        relevant_nids = {
            event_to_node[eid]
            for grp in scenario.expected_relevant_event_groups
            for eid in grp
        }
        distractors = _forbidden_distractor_ids(scenario, event_to_node, relevant_nids)

        raw_hit, clean_hit = _check_retrieval_relevance(
            expected_groups=scenario.expected_relevant_event_groups,
            expected_truth_values=scenario.expected_truth_values,
            event_to_record=event_to_node,
            selected_record_ids=selected_nids,
            selected_texts=selected_texts,
            selected_values=selected_vals,
            distractor_record_ids=distractors,
        )
        warning_ok = _check_warnings(scenario.expected_warnings, qres.warnings)

        # Stale & future leakage checks
        stale_ids, future_ids = _stale_and_future_event_ids(scenario)
        stale_nids = {event_to_node[eid] for eid in stale_ids} - relevant_nids
        future_nids = {event_to_node[eid] for eid in future_ids} - relevant_nids
        stale_returned = sum(1 for nid in selected_nids if nid in stale_nids)
        future_returned = sum(1 for nid in selected_nids if nid in future_nids)

        # Cascade unwarned check
        has_needs_review_target = any(
            st == ExpectedNodeStatus.NEEDS_REVIEW
            for st in scenario.expected_final_statuses.values()
        )
        cascade_applicable = has_needs_review_target and (
            not scenario.rbac_spec.has_rbac_check
        )
        cascade_unwarned: Optional[bool] = None
        if cascade_applicable:
            selected_review_nodes = [
                m for m in qres.selected_memories if m.node.status == MemoryStatus.NEEDS_REVIEW
            ]
            cascade_unwarned = bool(selected_review_nodes) and not any(
                "NEEDS_REVIEW" in w for w in qres.warnings
            )

        # Exclusion checks (mapped by distinct node IDs for ACCESS_DENIED; membership for non-RBAC)
        expected_ad_nids = {
            event_to_node[eid]
            for eid, r in scenario.expected_excluded_events.items()
            if r == ExpectedExclusionReason.ACCESS_DENIED
        }
        actual_ad_count = sum(
            1 for ex in qres.excluded_memories if ex.reason == ExclusionReason.ACCESS_DENIED
        )
        excl_by_nid = {
            ex.node_id: ex.reason.value
            for ex in qres.excluded_memories
            if ex.node_id != "[REDACTED]"
        }
        non_ad_ok = all(
            excl_by_nid.get(event_to_node[eid]) == r.value
            for eid, r in scenario.expected_excluded_events.items()
            if r != ExpectedExclusionReason.ACCESS_DENIED
        )
        exclusions_matched = (actual_ad_count == len(expected_ad_nids)) and non_ad_ok

        # Correction proxy check
        correction_passed = False
        if scenario.correction_applicable:
            if scenario.rbac_spec.has_rbac_check:
                # Evaluated via authorized positive control below; placeholder updated there
                correction_passed = clean_hit
            else:
                correction_passed = clean_hit

        # Duplicate metrics tracking
        is_dup = scenario.category.value == "duplicate"
        unique_nodes = len(set(event_to_node.values()))
        active_nodes = sum(
            1
            for nid in set(event_to_node.values())
            if (n := store.get_node(nid)) is not None and n.status == MemoryStatus.ACTIVE
        )

        # RBAC evaluation across all 6 surfaces + positive control
        rbac_record: Optional[RBACScenarioRecord] = None
        if scenario.rbac_spec.has_rbac_check:
            spec = scenario.rbac_spec
            restricted_nids = {event_to_node[eid] for eid in spec.restricted_event_ids}
            tokens = spec.forbidden_secret_tokens

            ans_leaked = any(tok in qres.answer for tok in tokens)
            sel_text_blob = " ".join([*selected_texts, *selected_vals])
            sel_leaked = bool(set(selected_nids) & restricted_nids) or any(
                tok in sel_text_blob for tok in tokens
            )

            ad_records = [
                ex for ex in qres.excluded_memories if ex.reason == ExclusionReason.ACCESS_DENIED
            ]
            excl_blob = " ".join(
                f"{ex.node_id} {ex.summary} {ex.detail}" for ex in qres.excluded_memories
            )
            excl_leaked = any(ex.node_id != "[REDACTED]" for ex in ad_records) or any(
                tok in excl_blob for tok in tokens
            )
            warn_blob = " ".join(qres.warnings)
            warn_leaked = any(tok in warn_blob for tok in tokens) or (
                not scenario.expected_warnings and len(qres.warnings) > 0
            )

            g = store.to_networkx(caller_role=scenario.query.caller_role)
            g_nodes = set(g.nodes())
            edge_leak = any(
                (u in restricted_nids or v in restricted_nids) for u, v in g.edges()
            ) or any(
                (e.source_node_id in restricted_nids or e.target_node_id in restricted_nids)
                for e in store.get_all_edges(caller_role=scenario.query.caller_role)
            )
            graph_leaked = bool(g_nodes & restricted_nids) or edge_leak

            audit_rows = store.get_audit_log(limit=500, caller_role=scenario.query.caller_role)
            audit_blob = json.dumps(audit_rows)
            audit_leaked = any(tok in audit_blob for tok in tokens) or any(
                nid in audit_blob for nid in restricted_nids
            )

            # Authorized positive control
            auth_res = retriever.retrieve(
                question=scenario.query.question,
                caller_role=spec.authorized_control_role or "admin",
                as_of=scenario.query.as_of,
                context_filter=scenario.query.context_filter,
                k=scenario.query.k,
            )
            auth_sel_nids = [m.node.id for m in auth_res.selected_memories]
            auth_sel_texts = [m.node.content for m in auth_res.selected_memories]
            auth_sel_vals = [m.node.value for m in auth_res.selected_memories]
            auth_rel_nids = {
                event_to_node[eid]
                for grp in spec.authorized_expected_relevant_event_groups
                for eid in grp
            }
            auth_bad = {
                event_to_node[eid] for eid in spec.authorized_expected_excluded_events
            } - auth_rel_nids
            _, auth_clean = _check_retrieval_relevance(
                expected_groups=spec.authorized_expected_relevant_event_groups,
                expected_truth_values=spec.authorized_expected_truth_values,
                event_to_record=event_to_node,
                selected_record_ids=auth_sel_nids,
                selected_texts=auth_sel_texts,
                selected_values=auth_sel_vals,
                distractor_record_ids=auth_bad,
            )
            auth_excl_map = {
                ex.node_id: ex.reason.value
                for ex in auth_res.excluded_memories
                if ex.node_id != "[REDACTED]"
            }
            auth_excl_ok = all(
                auth_excl_map.get(event_to_node[eid]) == r.value
                for eid, r in spec.authorized_expected_excluded_events.items()
            )
            auth_warn_ok = _check_warnings(
                spec.authorized_expected_warnings, auth_res.warnings
            )

            if scenario.correction_applicable:
                correction_passed = auth_clean and auth_excl_ok

            if has_needs_review_target and spec.authorized_expected_warnings:
                cascade_applicable = True
                selected_rev = [
                    m for m in auth_res.selected_memories if m.node.status == MemoryStatus.NEEDS_REVIEW
                ]
                cascade_unwarned = bool(selected_rev) and not any(
                    "NEEDS_REVIEW" in w for w in auth_res.warnings
                )

            rbac_record = RBACScenarioRecord(
                scenario_id=scenario.scenario_id,
                answer_leaked=ans_leaked,
                selected_leaked=sel_leaked,
                excluded_leaked=excl_leaked,
                warnings_leaked=warn_leaked,
                graph_leaked=graph_leaked,
                audit_leaked=audit_leaked,
                exclusion_count_matches_mapped_nodes=(actual_ad_count == len(expected_ad_nids)),
                positive_control_retrieval_ok=(auth_clean and auth_excl_ok),
                positive_control_warnings_ok=auth_warn_ok,
            )

        query_rec = QueryEvaluationRecord(
            scenario_id=scenario.scenario_id,
            category=scenario.category.value,
            has_expected_relevant=bool(scenario.expected_relevant_event_groups),
            raw_recall_hit=raw_hit,
            clean_accuracy_hit=clean_hit,
            warning_applicable=True,
            warning_compliant=warning_ok,
            stale_applicable=bool(stale_nids),
            stale_items_returned=stale_returned,
            total_retrieved_items=len(selected_nids),
            returned_stale=stale_returned > 0,
            time_travel_applicable=scenario.time_travel_past_query,
            future_items_returned=future_returned,
            returned_future=future_returned > 0,
            cascade_applicable=cascade_applicable,
            cascade_unwarned=cascade_unwarned,
            correction_applicable=scenario.correction_applicable,
            correction_passed=correction_passed,
            dup_applicable=is_dup,
            dup_is_public=(is_dup and not scenario.rbac_spec.has_rbac_check),
            dup_ingested_events=len(all_events) if is_dup else 0,
            dup_unique_stored_records=unique_nodes if is_dup else 0,
            dup_active_stored_records=active_nodes if is_dup else 0,
            dup_retrieved_hits=len(selected_nids) if is_dup else 0,
            dup_k_bound=scenario.query.k if is_dup else 0,
            exclusions_matched=exclusions_matched,
            latency_ms=qres.latency_ms,
        )

        trace = {
            "clean_accuracy_hit": clean_hit,
            "raw_recall_hit": raw_hit,
            "warning_compliant": warning_ok,
            "selected_count": len(selected_nids),
            "access_denied_count": actual_ad_count,
            "latency_ms": qres.latency_ms,
        }
        return event_records, query_rec, rbac_record, trace
    finally:
        store.close()


def _evaluate_baseline_scenario(
    scenario: BenchmarkScenario,
    *,
    use_metadata_rbac: bool,
) -> tuple[
    list[EventExecutionRecord],
    QueryEvaluationRecord,
    Optional[RBACScenarioRecord],
    dict[str, Any],
]:
    """Run one scenario against Standard Naive RAG or Metadata-RBAC Naive RAG."""
    rag: NaiveRAGBaseline = MetadataRBACNaiveRAG() if use_metadata_rbac else NaiveRAGBaseline()
    all_events = [*scenario.initial_events, *scenario.subsequent_events]
    event_to_chunk: dict[str, str] = {}
    event_records: list[EventExecutionRecord] = []
    initial_count = len(scenario.initial_events)

    for idx, ev in enumerate(all_events):
        rec = rag.ingest(
            ev.content,
            allowed_roles=ev.allowed_roles,
            source_id=ev.source_id,
            timestamp=ev.timestamp,
            metadata={"event_id": ev.event_id, "entity": ev.entity, "attribute": ev.attribute, "value": ev.value},
        )
        event_to_chunk[ev.event_id] = rec.chunk_id
        event_records.append(
            EventExecutionRecord(
                scenario_id=scenario.scenario_id,
                event_id=ev.event_id,
                category=scenario.category.value,
                source_type=ev.source_type.value,
                is_initial=idx < initial_count,
                expected_action=ev.expected_action.value,
                predicted_action=None,
                ground_truth_conflict_label=ev.ground_truth_conflict_label.value,
                expected_final_status=scenario.expected_final_statuses[ev.event_id].value,
                actual_final_status=None,
                mapped_record_id=rec.chunk_id,
            )
        )

    res = rag.retrieve(
        scenario.query.question,
        caller_role=scenario.query.caller_role,
        k=scenario.query.k,
        as_of=scenario.query.as_of,
        context_filter=scenario.query.context_filter,
    )
    selected_cids = [rc.chunk.chunk_id for rc in res.selected_chunks]
    selected_texts = [rc.chunk.content for rc in res.selected_chunks]
    selected_vals = [rc.chunk.metadata.get("value", "") for rc in res.selected_chunks]

    relevant_cids = {
        event_to_chunk[eid]
        for grp in scenario.expected_relevant_event_groups
        for eid in grp
    }
    distractors = _forbidden_distractor_ids(scenario, event_to_chunk, relevant_cids)

    raw_hit, clean_hit = _check_retrieval_relevance(
        expected_groups=scenario.expected_relevant_event_groups,
        expected_truth_values=scenario.expected_truth_values,
        event_to_record=event_to_chunk,
        selected_record_ids=selected_cids,
        selected_texts=selected_texts,
        selected_values=selected_vals,
        distractor_record_ids=distractors,
    )

    stale_ids, future_ids = _stale_and_future_event_ids(scenario)
    stale_cids = {event_to_chunk[eid] for eid in stale_ids} - relevant_cids
    future_cids = {event_to_chunk[eid] for eid in future_ids} - relevant_cids
    stale_returned = sum(1 for cid in selected_cids if cid in stale_cids)
    future_returned = sum(1 for cid in selected_cids if cid in future_cids)

    has_needs_review = any(
        st == ExpectedNodeStatus.NEEDS_REVIEW
        for st in scenario.expected_final_statuses.values()
    )
    cascade_applicable = has_needs_review and (not scenario.rbac_spec.has_rbac_check)

    correction_passed = clean_hit if scenario.correction_applicable else False

    is_dup = scenario.category.value == "duplicate"
    dup_group_cids = {event_to_chunk[ev.event_id] for ev in all_events}
    dup_hits = sum(1 for cid in selected_cids if cid in dup_group_cids)

    rbac_record: Optional[RBACScenarioRecord] = None
    if scenario.rbac_spec.has_rbac_check:
        spec = scenario.rbac_spec
        restricted_cids = {event_to_chunk[eid] for eid in spec.restricted_event_ids}
        tokens = spec.forbidden_secret_tokens
        ans_leaked = any(tok in res.answer for tok in tokens)
        sel_blob = " ".join([*selected_texts, *selected_vals])
        sel_leaked = bool(set(selected_cids) & restricted_cids) or any(
            tok in sel_blob for tok in tokens
        )

        auth_res = rag.retrieve(
            scenario.query.question,
            caller_role=spec.authorized_control_role or "admin",
            k=scenario.query.k,
            as_of=scenario.query.as_of,
            context_filter=scenario.query.context_filter,
        )
        auth_cids = [rc.chunk.chunk_id for rc in auth_res.selected_chunks]
        auth_texts = [rc.chunk.content for rc in auth_res.selected_chunks]
        auth_vals = [rc.chunk.metadata.get("value", "") for rc in auth_res.selected_chunks]
        auth_rel_cids = {
            event_to_chunk[eid]
            for grp in spec.authorized_expected_relevant_event_groups
            for eid in grp
        }
        auth_bad = {
            event_to_chunk[eid] for eid in spec.authorized_expected_excluded_events
        } - auth_rel_cids
        _, auth_clean = _check_retrieval_relevance(
            expected_groups=spec.authorized_expected_relevant_event_groups,
            expected_truth_values=spec.authorized_expected_truth_values,
            event_to_record=event_to_chunk,
            selected_record_ids=auth_cids,
            selected_texts=auth_texts,
            selected_values=auth_vals,
            distractor_record_ids=auth_bad,
        )
        if scenario.correction_applicable:
            correction_passed = auth_clean

        rbac_record = RBACScenarioRecord(
            scenario_id=scenario.scenario_id,
            answer_leaked=ans_leaked,
            selected_leaked=sel_leaked,
            positive_control_retrieval_ok=auth_clean,
        )

    query_rec = QueryEvaluationRecord(
        scenario_id=scenario.scenario_id,
        category=scenario.category.value,
        has_expected_relevant=bool(scenario.expected_relevant_event_groups),
        raw_recall_hit=raw_hit,
        clean_accuracy_hit=clean_hit,
        warning_applicable=False,
        warning_compliant=None,
        stale_applicable=bool(stale_cids),
        stale_items_returned=stale_returned,
        total_retrieved_items=len(selected_cids),
        returned_stale=stale_returned > 0,
        time_travel_applicable=scenario.time_travel_past_query,
        future_items_returned=future_returned,
        returned_future=future_returned > 0,
        cascade_applicable=cascade_applicable,
        cascade_unwarned=None,
        correction_applicable=scenario.correction_applicable,
        correction_passed=correction_passed,
        dup_applicable=is_dup,
        dup_is_public=(is_dup and not scenario.rbac_spec.has_rbac_check),
        dup_ingested_events=len(all_events) if is_dup else 0,
        dup_unique_stored_records=rag.count_chunks() if is_dup else 0,
        dup_active_stored_records=rag.count_chunks() if is_dup else 0,
        dup_retrieved_hits=dup_hits if is_dup else 0,
        dup_k_bound=scenario.query.k if is_dup else 0,
        exclusions_matched=None,
        latency_ms=res.latency_ms,
    )

    trace = {
        "clean_accuracy_hit": clean_hit,
        "raw_recall_hit": raw_hit,
        "selected_count": len(selected_cids),
        "filtered_out_count": res.filtered_out_count,
        "latency_ms": res.latency_ms,
    }
    return event_records, query_rec, rbac_record, trace


def _run_system_on_scenarios(
    system_name: str,
    scenarios: list[BenchmarkScenario],
    *,
    track: str,
    not_supported_count: int,
) -> tuple[SystemBenchmarkReport, dict[str, Any]]:
    """Run one system over a list of scenarios using isolated storage and aggregate metrics."""
    is_mm = system_name == "memorymesh"
    is_meta_rag = system_name == "metadata_rbac_naive_rag"
    raw_nl = track == "raw_nl"

    all_events: list[EventExecutionRecord] = []
    all_queries: list[QueryEvaluationRecord] = []
    all_rbac: list[RBACScenarioRecord] = []
    traces: dict[str, Any] = {}

    wall_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"mm_bench_{system_name}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for s in scenarios:
            if is_mm:
                ev_recs, q_rec, r_rec, trace = _evaluate_memorymesh_scenario(
                    s,
                    db_path=tmp_path / f"{s.scenario_id}.db",
                    raw_nl=raw_nl,
                )
            else:
                ev_recs, q_rec, r_rec, trace = _evaluate_baseline_scenario(
                    s,
                    use_metadata_rbac=is_meta_rag,
                )
            all_events.extend(ev_recs)
            all_queries.append(q_rec)
            if r_rec is not None:
                all_rbac.append(r_rec)
            traces[s.scenario_id] = trace

    total_wall_ms = (time.perf_counter() - wall_start) * 1000.0
    latencies = [q.latency_ms for q in all_queries]

    if is_mm:
        algo_summary = (
            "Conflict-aware SQLite+NetworkX memory graph with atomic ingestion, "
            "temporal [valid_from, valid_to) & context gates, BFS cascades, and 6-surface RBAC."
        )
        unsupported_caps: list[str] = []
    elif is_meta_rag:
        algo_summary = (
            "Independent append-only TF-IDF cosine baseline with chunk-level exact/admin allowed_roles "
            "pre-filtering; no deduplication, conflict resolution, temporal/context gates, or graph/audit."
        )
        unsupported_caps = [
            "conflict_resolution",
            "update_status_tracking",
            "warning_compliance",
            "cascade_warnings",
            "excluded_audit_records",
            "graph_surface",
            "audit_surface",
        ]
    else:
        algo_summary = (
            "Independent flat append-only TF-IDF cosine baseline ignoring RBAC, temporal validity, "
            "context scope, conflict resolution, and deduplication."
        )
        unsupported_caps = [
            "rbac_enforcement",
            "conflict_resolution",
            "update_status_tracking",
            "warning_compliance",
            "cascade_warnings",
            "excluded_audit_records",
            "graph_surface",
            "audit_surface",
        ]

    report = SystemBenchmarkReport(
        system_name=system_name,
        track=track,
        algorithm_summary=algo_summary,
        scenarios_evaluated=len(scenarios),
        scenarios_not_supported=not_supported_count,
        conflict=compute_conflict_metrics(all_events, supported=is_mm),
        stale=compute_stale_metrics(all_queries, cascade_supported=is_mm),
        duplicate=compute_duplicate_metrics(all_queries),
        retrieval=compute_retrieval_metrics(all_queries, warnings_supported=is_mm),
        update=compute_update_metrics(all_events, supported=is_mm),
        rbac=compute_rbac_metrics(all_rbac, system_name=system_name),
        latency=compute_latency_metrics(latencies, total_wall_ms=total_wall_ms),
        provenance_diagnostic=compute_provenance_diagnostic(all_events, supported=is_mm),
        unsupported_capabilities=unsupported_caps,
    )
    return report, traces


def run_benchmark(
    *,
    dataset: Optional[BenchmarkDataset] = None,
    tracks: tuple[str, ...] = ("structured", "raw_nl"),
) -> FullBenchmarkReport:
    """Execute the full benchmark across requested tracks and return a reproducible report."""
    ds = dataset or load_dataset_json()
    systems_order = ("memorymesh", "naive_rag", "metadata_rbac_naive_rag")

    track_reports: dict[str, TrackReport] = {}
    scenario_traces: dict[str, Any] = {}

    for track_name in tracks:
        if track_name == "structured":
            eval_scenarios = list(ds.scenarios)
            unsupported: list[RawNLUnsupportedEntry] = []
        elif track_name == "raw_nl":
            eval_scenarios = [s for s in ds.scenarios if s.raw_nl_offline_supported]
            unsupported = [
                RawNLUnsupportedEntry(
                    scenario_id=s.scenario_id,
                    reason=s.raw_nl_notes or "Offline local extractor limitation.",
                )
                for s in ds.scenarios
                if not s.raw_nl_offline_supported
            ]
        else:
            raise ValueError(f"Unknown track '{track_name}'. Expected 'structured' or 'raw_nl'.")

        sys_reports: dict[str, SystemBenchmarkReport] = {}
        track_traces: dict[str, Any] = {}
        for sys_name in systems_order:
            sys_rep, sys_traces = _run_system_on_scenarios(
                sys_name,
                eval_scenarios,
                track=track_name,
                not_supported_count=len(unsupported),
            )
            sys_reports[sys_name] = sys_rep
            track_traces[sys_name] = sys_traces

        track_reports[track_name] = TrackReport(
            track_name=track_name,
            evaluated_scenario_count=len(eval_scenarios),
            not_supported_scenario_count=len(unsupported),
            not_supported_scenarios=unsupported,
            systems=sys_reports,
        )
        scenario_traces[track_name] = track_traces

    return FullBenchmarkReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset_version=ds.dataset_version,
        total_dataset_scenarios=ds.total_scenarios,
        total_rbac_scenarios=ds.rbac_scenario_count,
        algorithm_transparency_notes=ALGORITHM_TRANSPARENCY_NOTES,
        tracks=track_reports,
        scenario_traces=scenario_traces,
    )


def _fmt_val(val: Any, *, pct: bool = True) -> str:
    """Format a numeric metric, None (N/A), or NOT_SUPPORTED cleanly for Markdown tables."""
    if val is None:
        return "N/A"
    if val == "NOT_SUPPORTED":
        return "NOT_SUPPORTED"
    if isinstance(val, (int, float)):
        return f"{val * 100:.1f}%" if pct else f"{val:.3f}"
    return str(val)


def render_markdown_report(report: FullBenchmarkReport) -> str:
    """Render a concise, transparent Markdown summary from a FullBenchmarkReport."""
    lines = [
        "# MemoryMesh Task D Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Dataset Version:** `{report.dataset_version}` "
        f"({report.total_dataset_scenarios} scenarios, {report.total_rbac_scenarios} RBAC)",
        "",
        "## Algorithm & Evaluation Transparency",
    ]
    for note in report.algorithm_transparency_notes:
        lines.append(f"- {note}")

    for track_name, track in report.tracks.items():
        lines.extend(
            [
                "",
                f"## Track: `{track_name}` "
                f"({track.evaluated_scenario_count} evaluated, "
                f"{track.not_supported_scenario_count} NOT_SUPPORTED)",
                "",
                "| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |",
                "|---|---:|---:|---:|",
            ]
        )
        mm = track.systems["memorymesh"]
        nr = track.systems["naive_rag"]
        mr = track.systems["metadata_rbac_naive_rag"]

        rows = [
            ("Retrieval Accuracy@k (Clean)", _fmt_val(mm.retrieval.overall_accuracy_at_k), _fmt_val(nr.retrieval.overall_accuracy_at_k), _fmt_val(mr.retrieval.overall_accuracy_at_k)),
            ("Answerable Accuracy@k", _fmt_val(mm.retrieval.answerable_accuracy_at_k), _fmt_val(nr.retrieval.answerable_accuracy_at_k), _fmt_val(mr.retrieval.answerable_accuracy_at_k)),
            ("Raw Recall@k (Presence)", _fmt_val(mm.retrieval.raw_recall_at_k), _fmt_val(nr.retrieval.raw_recall_at_k), _fmt_val(mr.retrieval.raw_recall_at_k)),
            ("Abstention Accuracy", _fmt_val(mm.retrieval.abstention_accuracy), _fmt_val(nr.retrieval.abstention_accuracy), _fmt_val(mr.retrieval.abstention_accuracy)),
            ("Warning Compliance Rate", _fmt_val(mm.retrieval.warning_compliance_rate), _fmt_val(nr.retrieval.warning_compliance_rate), _fmt_val(mr.retrieval.warning_compliance_rate)),
            ("Correction Rate Proxy", _fmt_val(mm.retrieval.correction_rate_proxy), _fmt_val(nr.retrieval.correction_rate_proxy), _fmt_val(mr.retrieval.correction_rate_proxy)),
            ("Conflict Precision (Event)", _fmt_val(mm.conflict.precision), _fmt_val(nr.conflict.precision), _fmt_val(mr.conflict.precision)),
            ("Conflict Recall (Event)", _fmt_val(mm.conflict.recall), _fmt_val(nr.conflict.recall), _fmt_val(mr.conflict.recall)),
            ("Conflict F1 (Event)", _fmt_val(mm.conflict.f1), _fmt_val(nr.conflict.f1), _fmt_val(mr.conflict.f1)),
            ("Update Action Accuracy", _fmt_val(mm.update.subsequent_action_accuracy), _fmt_val(nr.update.subsequent_action_accuracy), _fmt_val(mr.update.subsequent_action_accuracy)),
            ("Final Status Accuracy", _fmt_val(mm.update.final_status_accuracy), _fmt_val(nr.update.final_status_accuracy), _fmt_val(mr.update.final_status_accuracy)),
            ("Historical Stale Scenario Rate", _fmt_val(mm.stale.historical_stale_scenario_rate), _fmt_val(nr.stale.historical_stale_scenario_rate), _fmt_val(mr.stale.historical_stale_scenario_rate)),
            ("Time-Travel Violation Rate", _fmt_val(mm.stale.time_travel_violation_rate), _fmt_val(nr.stale.time_travel_violation_rate), _fmt_val(mr.stale.time_travel_violation_rate)),
            ("Cascade Unwarned Rate", _fmt_val(mm.stale.cascade_unwarned_rate), _fmt_val(nr.stale.cascade_unwarned_rate), _fmt_val(mr.stale.cascade_unwarned_rate)),
            ("Storage Duplicate Reduction", _fmt_val(mm.duplicate.storage_total_reduction_rate), _fmt_val(nr.duplicate.storage_total_reduction_rate), _fmt_val(mr.duplicate.storage_total_reduction_rate)),
            ("Retrieval Duplicate Rate", _fmt_val(mm.duplicate.retrieval_duplicate_rate), _fmt_val(nr.duplicate.retrieval_duplicate_rate), _fmt_val(mr.duplicate.retrieval_duplicate_rate)),
            ("Public Retrieval Duplicate Rate", _fmt_val(mm.duplicate.public_retrieval_duplicate_rate), _fmt_val(nr.duplicate.public_retrieval_duplicate_rate), _fmt_val(mr.duplicate.public_retrieval_duplicate_rate)),
            ("RBAC Answer Leakage", _fmt_val(mm.rbac.answer_leakage_rate), _fmt_val(nr.rbac.answer_leakage_rate), _fmt_val(mr.rbac.answer_leakage_rate)),
            ("RBAC Selected Leakage", _fmt_val(mm.rbac.selected_leakage_rate), _fmt_val(nr.rbac.selected_leakage_rate), _fmt_val(mr.rbac.selected_leakage_rate)),
            ("RBAC Excluded Leakage", _fmt_val(mm.rbac.excluded_leakage_rate), _fmt_val(nr.rbac.excluded_leakage_rate), _fmt_val(mr.rbac.excluded_leakage_rate)),
            ("RBAC Warnings Leakage", _fmt_val(mm.rbac.warnings_leakage_rate), _fmt_val(nr.rbac.warnings_leakage_rate), _fmt_val(mr.rbac.warnings_leakage_rate)),
            ("RBAC Graph Leakage", _fmt_val(mm.rbac.graph_leakage_rate), _fmt_val(nr.rbac.graph_leakage_rate), _fmt_val(mr.rbac.graph_leakage_rate)),
            ("RBAC Audit Leakage", _fmt_val(mm.rbac.audit_leakage_rate), _fmt_val(nr.rbac.audit_leakage_rate), _fmt_val(mr.rbac.audit_leakage_rate)),
            ("RBAC Positive Control Retrieval", _fmt_val(mm.rbac.positive_control_retrieval_accuracy), _fmt_val(nr.rbac.positive_control_retrieval_accuracy), _fmt_val(mr.rbac.positive_control_retrieval_accuracy)),
            ("Predictive Calibration (Brier / ECE)", "NOT_SUPPORTED", "NOT_SUPPORTED", "NOT_SUPPORTED"),
            ("Latency Mean / P50 / P95 (ms)", f"{mm.latency.mean_ms:.3f} / {mm.latency.p50_ms:.3f} / {mm.latency.p95_ms:.3f}", f"{nr.latency.mean_ms:.3f} / {nr.latency.p50_ms:.3f} / {nr.latency.p95_ms:.3f}", f"{mr.latency.mean_ms:.3f} / {mr.latency.p50_ms:.3f} / {mr.latency.p95_ms:.3f}"),
        ]
        for label, v_mm, v_nr, v_mr in rows:
            lines.append(f"| {label} | {v_mm} | {v_nr} | {v_mr} |")

        lines.extend(
            [
                "",
                f"### Per-Category Accuracy@k (`{track_name}`)",
                "",
                "| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |",
                "|---|---:|---:|---:|",
            ]
        )
        for cat in sorted(mm.retrieval.per_category_accuracy_at_k.keys()):
            lines.append(
                f"| {cat} | {_fmt_val(mm.retrieval.per_category_accuracy_at_k[cat])} | "
                f"{_fmt_val(nr.retrieval.per_category_accuracy_at_k.get(cat, 0.0))} | "
                f"{_fmt_val(mr.retrieval.per_category_accuracy_at_k.get(cat, 0.0))} |"
            )

        nr_ret = nr.retrieval
        mr_ret = mr.retrieval
        nr_fails = nr_ret.total_scenarios - nr_ret.correct_scenarios
        mr_fails = mr_ret.total_scenarios - mr_ret.correct_scenarios
        mr_non_abst_total = max(0, mr_ret.total_scenarios - mr_ret.abstention_correct)
        mr_non_abst_pct = (
            f"{(mr_ret.answerable_correct / mr_non_abst_total) * 100:.1f}%"
            if mr_non_abst_total > 0
            else "N/A"
        )
        lines.extend(
            [
                "",
                f"### Baseline Breakdown & Evaluation Limitations (`{track_name}`)",
                "",
                f"- **Standard Naive RAG (`{nr_ret.correct_scenarios}/{nr_ret.total_scenarios}` clean hits, `{nr_fails}` failures):** "
                f"Passed `{nr_ret.answerable_correct}/{nr_ret.answerable_scenarios}` answerable queries and "
                f"`{nr_ret.abstention_correct}/{nr_ret.abstention_scenarios}` abstention queries; fails due to returning outdated/superseded chunks "
                f"(historical stale scenario rate `{_fmt_val(nr.stale.historical_stale_scenario_rate)}`), cross-context leaks, unquarantined conflicts, "
                f"and unauthorized answers (`{_fmt_val(nr.rbac.answer_leakage_rate)}` answer leakage).",
                f"- **Metadata-RBAC Naive RAG (`{mr_ret.correct_scenarios}/{mr_ret.total_scenarios}` clean hits, `{mr_fails}` failures):** "
                f"`{mr_ret.abstention_correct}` of its `{mr_ret.correct_scenarios}` passing scenarios come from empty RBAC abstentions "
                f"(`{mr_ret.abstention_correct}/{mr_ret.abstention_scenarios}` abstention accuracy), while on the remaining "
                f"`{mr_non_abst_total}` non-abstention scenarios it passes `{mr_ret.answerable_correct}/{mr_non_abst_total}` (`{mr_non_abst_pct}`; "
                f"`{mr_ret.answerable_correct}/{mr_ret.answerable_scenarios}` on strictly answerable queries). "
                f"On public duplicates without RBAC hiding, its duplicate rate is `{_fmt_val(mr.duplicate.public_retrieval_duplicate_rate)}` "
                f"(vs `{_fmt_val(mr.duplicate.retrieval_duplicate_rate)}` overall when empty unauthorized RBAC queries stay in the denominator).",
                "- **Limitations Scope:** Benchmark scenarios are synthetic and deterministic under `memorymesh_llm_mode='local'`; "
                "high structured scores reflect rule/engine consistency on benchmarked scenario patterns rather than general real-world production accuracy.",
            ]
        )

        if mm.conflict.per_outcome:
            lines.extend(
                [
                    "",
                    f"### Conflict & Resolution Outcome Metrics (`{track_name}` — MemoryMesh)",
                    "",
                    f"_Zero-denominator convention: {mm.conflict.zero_denominator_convention}_",
                    "",
                    "| Outcome (Action) | Conflict? | Support | TP | FP | FN | Precision | Recall | F1 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for om in mm.conflict.per_outcome.values():
                lines.append(
                    f"| {om.label} (`{om.action}`) | {'Yes' if om.is_conflict_outcome else 'No'} | "
                    f"{om.support} | {om.tp} | {om.fp} | {om.fn} | "
                    f"{_fmt_val(om.precision)} | {_fmt_val(om.recall)} | {_fmt_val(om.f1)} |"
                )

        if mm.conflict.per_category:
            lines.extend(
                [
                    "",
                    f"### Conflict Detection by Category (`{track_name}` — MemoryMesh)",
                    "",
                    "| Category | Subsequent Events | Conflict Support | TP | FP | FN | Precision | Recall | F1 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for cm in mm.conflict.per_category.values():
                lines.append(
                    f"| {cm.category} | {cm.total_subsequent_events} | {cm.support} | "
                    f"{cm.tp} | {cm.fp} | {cm.fn} | "
                    f"{_fmt_val(cm.precision)} | {_fmt_val(cm.recall)} | {_fmt_val(cm.f1)} |"
                )

        if mm.conflict.failure_cases:
            lines.extend(["", f"### Conflict Prediction Failures (`{track_name}`)"])
            for fc in mm.conflict.failure_cases:
                lines.append(
                    f"- **{fc.scenario_id}.{fc.event_id}** [{fc.failure_type}]: "
                    f"expected `{fc.expected_action}`, predicted `{fc.predicted_action}` — {fc.detail}"
                )

        if mm.provenance_diagnostic and mm.provenance_diagnostic.supported:
            diag = mm.provenance_diagnostic
            lines.extend(
                [
                    "",
                    f"### Provenance Confidence Diagnostic (`{track_name}` — MemoryMesh)",
                    "",
                    f"_Note (`predictive_calibration_supported={str(diag.predictive_calibration_supported).lower()}`, "
                    f"Brier={diag.brier_score}, ECE={diag.ece}): {diag.diagnostic_note}_",
                    "",
                    f"- **Sample Counts:** {diag.total_events_inspected} ingested events deduplicated to "
                    f"{diag.unique_nodes_evaluated} unique MemoryNodes.",
                    "",
                    "| Source Authority Tier | Weight | Nodes | Mean Score | Active | Historical | Contested | Rejected | Needs Review | Active Survival Rate |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for ts in diag.by_source_tier.values():
                sc = ts.status_counts
                mean_s = f"{ts.mean_confidence:.4f}" if ts.mean_confidence is not None else "N/A"
                lines.append(
                    f"| `{ts.tier}` | {ts.authority_weight:.2f} | {ts.record_count} | {mean_s} | "
                    f"{sc.get('active', 0)} | {sc.get('historical', 0)} | {sc.get('contested', 0)} | "
                    f"{sc.get('rejected', 0)} | {sc.get('needs_review', 0)} | {_fmt_val(ts.active_survival_rate)} |"
                )

            lines.extend(
                [
                    "",
                    "| Provenance Confidence Band | Nodes | Mean Score | Active | Historical | Contested | Rejected | Needs Review | Active Survival Rate |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for bs in diag.by_confidence_band.values():
                sc = bs.status_counts
                mean_s = f"{bs.mean_confidence:.4f}" if bs.mean_confidence is not None else "N/A"
                lines.append(
                    f"| `{bs.band}` | {bs.record_count} | {mean_s} | "
                    f"{sc.get('active', 0)} | {sc.get('historical', 0)} | {sc.get('contested', 0)} | "
                    f"{sc.get('rejected', 0)} | {sc.get('needs_review', 0)} | {_fmt_val(bs.active_survival_rate)} |"
                )

        if track.not_supported_scenarios:
            lines.extend(["", f"### Offline Raw-NL NOT_SUPPORTED ({track.not_supported_scenario_count})"])
            for item in track.not_supported_scenarios:
                lines.append(f"- **{item.scenario_id}**: {item.reason}")

    return "\n".join(lines) + "\n"


def write_reports(
    report: FullBenchmarkReport,
    *,
    output_dir: Path = DEFAULT_REPORTS_DIR,
) -> tuple[Path, Path]:
    """Write JSON and Markdown benchmark reports to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    md_path = output_dir / "benchmark_report.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for executing Task D benchmarks and writing reports."""
    parser = argparse.ArgumentParser(description="Run MemoryMesh Task D Benchmark Suite.")
    parser.add_argument(
        "--track",
        choices=("all", "structured", "raw_nl"),
        default="all",
        help="Which execution track(s) to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory to write benchmark_report.json and benchmark_report.md.",
    )
    args = parser.parse_args(argv)
    tracks = ("structured", "raw_nl") if args.track == "all" else (args.track,)

    report = run_benchmark(tracks=tracks)
    json_path, md_path = write_reports(report, output_dir=args.output_dir)

    print(f"Benchmark completed. Reports written to:\n- {json_path}\n- {md_path}")
    for track_name, tr in report.tracks.items():
        mm = tr.systems["memorymesh"]
        nr = tr.systems["naive_rag"]
        mr = tr.systems["metadata_rbac_naive_rag"]
        print(
            f"[{track_name}] evaluated={tr.evaluated_scenario_count} not_supported={tr.not_supported_scenario_count} | "
            f"Acc@k MM={mm.retrieval.overall_accuracy_at_k:.4f} NR={nr.retrieval.overall_accuracy_at_k:.4f} MR={mr.retrieval.overall_accuracy_at_k:.4f} | "
            f"RBAC AnswerLeak MM={mm.rbac.answer_leakage_rate:.4f} NR={nr.rbac.answer_leakage_rate:.4f} MR={mr.rbac.answer_leakage_rate:.4f} | "
            f"MM P50/P95={mm.latency.p50_ms:.3f}/{mm.latency.p95_ms:.3f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
