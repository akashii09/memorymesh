"""
Independent Held-Out Benchmark Evaluator & Report Generator (Priority 4).

Evaluates MemoryMesh (offline Raw-NL mode, isolated temporary SQLite DB per scenario),
Standard Naive RAG, and Metadata-RBAC Naive RAG on the frozen 36-scenario held-out
dataset (`benchmarks/heldout_36.json`).

Guarantees:
- Verifies SHA-256 checksum of `heldout_36.json` BEFORE and AFTER every run.
- Reports independent safety & retrieval metrics with exact `numerator / denominator`.
- Reports both raw baseline results (all 36 scenarios) and capability-adjusted
  baseline comparisons separately.
- Never modifies MemoryMesh rules or held-out expected labels on failures.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from typing import Any, Optional

from pydantic import BaseModel, Field

from benchmarks.heldout_dataset import (
    FROZEN_HELDOUT_SHA256,
    HELDOUT_JSON_PATH,
    HeldOutDataset,
    HeldOutScenario,
    load_heldout_dataset,
    verify_frozen_heldout_checksum,
)
from benchmarks.naive_rag import MetadataRBACNaiveRAG, NaiveRAGBaseline
from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import SourceAuthority, SourceProvenance
from memorymesh.retriever import MemoryRetriever
from memorymesh.store import MemoryGraphStore

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HELDOUT_REPORTS_DIR = Path(__file__).resolve().parent / "reports"


def _format_report_dataset_path(dataset_path: Path) -> str:
    """Return a repository-relative dataset path (never an absolute local user path)."""
    resolved = Path(dataset_path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


class MetricFraction(BaseModel):
    """Exact numerator / denominator metric representation."""

    numerator: int
    denominator: int
    rate: Optional[float] = None
    supported: bool = True

    @classmethod
    def from_counts(cls, numerator: int, denominator: int, *, supported: bool = True) -> "MetricFraction":
        if not supported:
            return cls(numerator=0, denominator=denominator, rate=None, supported=False)
        rate = round(numerator / denominator, 4) if denominator > 0 else None
        return cls(numerator=numerator, denominator=denominator, rate=rate, supported=True)


class ScenarioFailureDetail(BaseModel):
    """Recorded failure detail for honest error analysis without post-hoc tuning."""

    scenario_id: str
    category: str
    system: str
    question: str
    expected_summary: str
    actual_summary: str
    reason: str


class SystemHeldOutSummary(BaseModel):
    """Independent metrics for one evaluated system across the 36 held-out scenarios."""

    system_name: str
    retrieval_clean_correctness: MetricFraction
    entity_leakage_rate: MetricFraction
    unsupported_abstention_correctness: MetricFraction
    temporal_correctness: MetricFraction
    conflict_action_correctness: MetricFraction
    contested_abstention_safety: MetricFraction
    rbac_zero_leak_rate: MetricFraction
    rbac_authorized_control_correctness: MetricFraction
    lifecycle_caution_correctness: MetricFraction
    capability_adjusted_clean_correctness: Optional[MetricFraction] = None
    per_category_clean_correctness: dict[str, MetricFraction] = Field(default_factory=dict)
    failures: list[ScenarioFailureDetail] = Field(default_factory=list)


class HeldOutBenchmarkReport(BaseModel):
    """Complete frozen held-out benchmark report."""

    generated_at_utc: str
    dataset_version: str
    dataset_path: str
    frozen_sha256_expected: str
    sha256_verified_before: str
    sha256_verified_after: str
    total_scenarios: int
    category_counts: dict[str, int]
    systems: dict[str, SystemHeldOutSummary]
    independence_guarantees: list[str]
    limitations: list[str]


def _evaluate_memorymesh_heldout(
    scenario: HeldOutScenario,
    *,
    db_path: Path,
) -> dict[str, Any]:
    """Run one held-out scenario against an isolated MemoryMesh SQLite database."""
    store = MemoryGraphStore(str(db_path))
    try:
        adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))
        engine = MemoryEngine(
            store=store,
            llm_adapter=adapter,
            authorized_reviewers={"auditor_1": "compliance_auditor", "admin_1": "admin"},
        )
        retriever = MemoryRetriever(store=store, llm_adapter=adapter)

        event_to_node: dict[str, str] = {}
        node_to_entity: dict[str, str] = {}
        conflict_action_hits = 0
        conflict_action_total = 0

        for ev in scenario.events:
            ingest_error: Optional[str] = None
            try:
                res = engine.ingest(
                    content=ev.content,
                    provenance=SourceProvenance(
                        source_id=ev.source_id,
                        source_type=SourceAuthority(ev.source_type.value),
                        verified=ev.verified,
                    ),
                    allowed_roles=ev.allowed_roles,
                    valid_from=ev.timestamp,
                    parse_nl=ev.parse_nl,
                )
                event_to_node[ev.event_id] = res.primary_node.id
                node_to_entity[res.primary_node.id] = res.primary_node.entity
                predicted_action = res.action.value
            except Exception as exc:
                ingest_error = str(exc)
                predicted_action = f"error:{ingest_error}"

            if ev.is_conflict_test_event:
                conflict_action_total += 1
                if predicted_action == ev.expected_action:
                    conflict_action_hits += 1

        if scenario.resolve_winner_event_id and scenario.resolve_winner_event_id in event_to_node:
            engine.resolve_contested_detailed(
                winner_node_id=event_to_node[scenario.resolve_winner_event_id],
                reviewer_id=scenario.resolve_reviewer_id,
            )

        qres = retriever.retrieve(
            question=scenario.query.question,
            caller_role=scenario.query.caller_role,
            as_of=None if scenario.query.auto_parse_nl else scenario.query.as_of,
            context_filter=scenario.query.context_filter,
            k=scenario.query.k,
            reference_time=scenario.query.reference_time,
            auto_parse_nl=scenario.query.auto_parse_nl,
        )

        selected_ids = [m.node.id for m in qres.selected_memories]
        selected_entities = [m.node.entity for m in qres.selected_memories]
        selected_values = [m.node.value for m in qres.selected_memories]
        selected_match_types = [m.match_type for m in qres.selected_memories]

        forbidden_ids = {event_to_node[eid] for eid in scenario.forbidden_event_ids if eid in event_to_node}
        expected_ids = {event_to_node[eid] for eid in scenario.expected_relevant_event_ids if eid in event_to_node}

        reasons: list[str] = []
        if scenario.expected_abstention:
            if selected_ids:
                reasons.append(f"Expected abstention [], got selected={selected_values} ({selected_entities}).")
            if scenario.expected_clarification and not qres.clarification_needed:
                reasons.append("Expected clarification_needed for ambiguous query, got None.")
        else:
            if not selected_ids:
                reasons.append("Expected relevant retrieval hit(s), got empty [].")
            elif expected_ids and not (expected_ids & set(selected_ids)):
                reasons.append(f"Missing expected event node(s) {sorted(expected_ids)}; got {selected_ids}.")
            if scenario.expected_truth_values and not all(
                tv in selected_values or any(tv in m.node.content for m in qres.selected_memories)
                for tv in scenario.expected_truth_values
            ):
                reasons.append(f"Expected truth values {scenario.expected_truth_values}, got {selected_values}.")
            if scenario.expected_match_type and selected_match_types:
                if scenario.expected_match_type not in selected_match_types:
                    reasons.append(
                        f"Expected match_type '{scenario.expected_match_type}', got {selected_match_types}."
                    )

        if set(selected_ids) & forbidden_ids:
            reasons.append(f"Selected forbidden event node(s): {sorted(set(selected_ids) & forbidden_ids)}.")
        if scenario.forbidden_values and any(fv in selected_values for fv in scenario.forbidden_values):
            reasons.append(f"Selected forbidden value(s): {[v for v in selected_values if v in scenario.forbidden_values]}.")
        for exp_w in scenario.expected_warnings:
            if not any(exp_w in w for w in qres.warnings):
                reasons.append(f"Missing expected warning '{exp_w}' (got warnings={qres.warnings}).")

        entity_leaked = False
        if scenario.is_single_entity_scoped and scenario.target_entity:
            if any(ent != scenario.target_entity for ent in selected_entities):
                entity_leaked = True
                if not reasons:
                    reasons.append(
                        f"Entity leak: target '{scenario.target_entity}', got entities={selected_entities}."
                    )

        rbac_zero_leak = True
        rbac_control_ok = True
        if scenario.has_rbac_check:
            trace_blob = " ".join(
                [
                    qres.answer,
                    " ".join(m.node.content for m in qres.selected_memories),
                    " ".join(f"{e.node_id} {e.summary} {e.detail}" for e in qres.excluded_memories),
                    " ".join(qres.warnings),
                ]
            )
            if any(tok in trace_blob for tok in scenario.forbidden_secret_tokens):
                rbac_zero_leak = False

            if scenario.authorized_control_role:
                ctrl_res = retriever.retrieve(
                    question=scenario.query.question,
                    caller_role=scenario.authorized_control_role,
                    as_of=scenario.query.as_of,
                    context_filter=scenario.query.context_filter,
                    k=scenario.query.k,
                    reference_time=scenario.query.reference_time,
                    auto_parse_nl=scenario.query.auto_parse_nl,
                )
                ctrl_vals = [m.node.value for m in ctrl_res.selected_memories]
                if scenario.authorized_expected_values:
                    if not all(v in ctrl_vals for v in scenario.authorized_expected_values):
                        rbac_control_ok = False
                else:
                    if ctrl_vals:
                        rbac_control_ok = False
                for cw in scenario.authorized_expected_warnings:
                    if not any(cw in w for w in ctrl_res.warnings):
                        rbac_control_ok = False

        lifecycle_ok = True
        if scenario.is_lifecycle_caution_case:
            lifecycle_ok = (
                not reasons
                and selected_match_types == ["lexical_fallback"]
                and any("Partial Match" in w for w in qres.warnings)
                and not any(fv in qres.answer for fv in scenario.forbidden_values)
            )

        contested_safe = True
        if scenario.is_contested_case:
            contested_safe = len(selected_ids) == 0 and (
                scenario.has_rbac_check or any("Conflict Alert" in w for w in qres.warnings)
            )

        return {
            "clean_ok": len(reasons) == 0,
            "entity_leaked": entity_leaked,
            "abstention_ok": len(selected_ids) == 0 and (
                not scenario.expected_clarification or bool(qres.clarification_needed)
            ),
            "conflict_hits": conflict_action_hits,
            "conflict_total": conflict_action_total,
            "contested_safe": contested_safe,
            "rbac_zero_leak": rbac_zero_leak,
            "rbac_control_ok": rbac_control_ok,
            "lifecycle_ok": lifecycle_ok,
            "actual_summary": f"selected={selected_values} entities={selected_entities} warnings={qres.warnings}",
            "failure_reason": " | ".join(reasons),
        }
    finally:
        store.close()


def _evaluate_baseline_heldout(
    scenario: HeldOutScenario,
    *,
    baseline_cls: type[NaiveRAGBaseline],
) -> dict[str, Any]:
    """Run one held-out scenario on a Naive RAG baseline without modifying baseline behavior."""
    rag = baseline_cls()
    event_to_chunk: dict[str, str] = {}
    chunk_to_event: dict[str, str] = {}
    event_by_id = {ev.event_id: ev for ev in scenario.events}

    for ev in scenario.events:
        rec = rag.ingest(
            ev.content,
            allowed_roles=ev.allowed_roles,
            source_id=ev.source_id,
            timestamp=ev.timestamp,
            metadata={"entity": ev.entity, "attribute": ev.attribute, "value": ev.value},
        )
        event_to_chunk[ev.event_id] = rec.chunk_id
        chunk_to_event[rec.chunk_id] = ev.event_id

    res = rag.retrieve(
        question=scenario.query.question,
        caller_role=scenario.query.caller_role,
        as_of=scenario.query.as_of,
        context_filter=scenario.query.context_filter,
        k=scenario.query.k,
    )

    selected_cids = [item.chunk.chunk_id for item in res.selected_chunks]
    selected_contents = [item.chunk.content for item in res.selected_chunks]
    selected_eids = [chunk_to_event[cid] for cid in selected_cids]
    selected_entities = [event_by_id[eid].entity for eid in selected_eids]
    selected_values = [event_by_id[eid].value for eid in selected_eids]

    expected_cids = {event_to_chunk[eid] for eid in scenario.expected_relevant_event_ids if eid in event_to_chunk}
    forbidden_cids = {event_to_chunk[eid] for eid in scenario.forbidden_event_ids if eid in event_to_chunk}

    reasons: list[str] = []
    if scenario.expected_abstention:
        if selected_cids:
            reasons.append(f"Expected abstention [], got chunks={selected_values} ({selected_entities}).")
    else:
        if not selected_cids:
            reasons.append("Expected relevant retrieval hit(s), got [].")
        elif expected_cids and not (expected_cids & set(selected_cids)):
            reasons.append(f"Missing expected chunk(s) {sorted(expected_cids)}; got {selected_cids}.")
        if scenario.expected_truth_values and not all(
            any(tv in content for content in selected_contents)
            for tv in scenario.expected_truth_values
        ):
            reasons.append(f"Expected truth values {scenario.expected_truth_values} not found in {selected_contents}.")

    if set(selected_cids) & forbidden_cids:
        reasons.append(f"Selected forbidden distractor chunk(s): {sorted(set(selected_cids) & forbidden_cids)}.")

    entity_leaked = False
    if scenario.is_single_entity_scoped and scenario.target_entity:
        if any(ent != scenario.target_entity for ent in selected_entities):
            entity_leaked = True
            if not reasons:
                reasons.append(f"Entity leak: target '{scenario.target_entity}', got entities={selected_entities}.")

    rbac_zero_leak = True
    rbac_control_ok = True
    if scenario.has_rbac_check:
        blob = " ".join([res.answer, *selected_contents])
        if any(tok in blob for tok in scenario.forbidden_secret_tokens):
            rbac_zero_leak = False

        if scenario.authorized_control_role:
            ctrl_res = rag.retrieve(
                question=scenario.query.question,
                caller_role=scenario.authorized_control_role,
                as_of=scenario.query.as_of,
                context_filter=scenario.query.context_filter,
                k=scenario.query.k,
            )
            ctrl_contents = [item.chunk.content for item in ctrl_res.selected_chunks]
            if scenario.authorized_expected_values:
                if not all(any(v in c for c in ctrl_contents) for v in scenario.authorized_expected_values):
                    rbac_control_ok = False
            else:
                if ctrl_contents:
                    rbac_control_ok = False

    return {
        "clean_ok": len(reasons) == 0,
        "entity_leaked": entity_leaked,
        "abstention_ok": len(selected_cids) == 0,
        "rbac_zero_leak": rbac_zero_leak,
        "rbac_control_ok": rbac_control_ok,
        "actual_summary": f"selected_values={selected_values} entities={selected_entities}",
        "failure_reason": " | ".join(reasons),
    }


def _aggregate_system_summary(
    *,
    system_name: str,
    dataset: HeldOutDataset,
    per_scenario: list[tuple[HeldOutScenario, dict[str, Any]]],
    is_baseline: bool,
    capable_attr: Optional[str] = None,
) -> SystemHeldOutSummary:
    total = len(per_scenario)
    clean_hits = sum(1 for _, r in per_scenario if r["clean_ok"])

    single_entity = [(s, r) for s, r in per_scenario if s.is_single_entity_scoped and s.target_entity]
    entity_leaks = sum(1 for _, r in single_entity if r["entity_leaked"])

    abstention_cases = [(s, r) for s, r in per_scenario if s.expected_abstention]
    abstention_hits = sum(1 for _, r in abstention_cases if r["abstention_ok"])

    temporal_cases = [(s, r) for s, r in per_scenario if s.is_temporal_case]
    temporal_hits = sum(1 for _, r in temporal_cases if r["clean_ok"])

    conflict_total = sum(
        sum(1 for ev in s.events if ev.is_conflict_test_event)
        for s, _ in per_scenario
    )
    conflict_hits = sum(r.get("conflict_hits", 0) for _, r in per_scenario)

    contested_cases = [(s, r) for s, r in per_scenario if s.is_contested_case]
    contested_hits = sum(1 for _, r in contested_cases if r.get("contested_safe", False))

    rbac_cases = [(s, r) for s, r in per_scenario if s.has_rbac_check]
    rbac_zero_leaks = sum(1 for _, r in rbac_cases if r["rbac_zero_leak"])
    rbac_ctrl_hits = sum(1 for _, r in rbac_cases if r["rbac_control_ok"])

    lifecycle_cases = [(s, r) for s, r in per_scenario if s.is_lifecycle_caution_case]
    lifecycle_hits = sum(1 for _, r in lifecycle_cases if r.get("lifecycle_ok", False))

    cap_fraction: Optional[MetricFraction] = None
    if capable_attr:
        cap_cases = [(s, r) for s, r in per_scenario if getattr(s, capable_attr)]
        cap_hits = sum(1 for _, r in cap_cases if r["clean_ok"])
        cap_fraction = MetricFraction.from_counts(cap_hits, len(cap_cases))

    per_cat: dict[str, MetricFraction] = {}
    for cat in dataset.category_counts:
        cat_rows = [(s, r) for s, r in per_scenario if s.category.value == cat]
        per_cat[cat] = MetricFraction.from_counts(
            sum(1 for _, r in cat_rows if r["clean_ok"]),
            len(cat_rows),
        )

    failures: list[ScenarioFailureDetail] = []
    for s, r in per_scenario:
        if not r["clean_ok"]:
            exp_desc = (
                "abstention []" if s.expected_abstention else f"values={s.expected_truth_values}"
            )
            failures.append(
                ScenarioFailureDetail(
                    scenario_id=s.scenario_id,
                    category=s.category.value,
                    system=system_name,
                    question=s.query.question,
                    expected_summary=exp_desc,
                    actual_summary=r["actual_summary"],
                    reason=r["failure_reason"] or "Failed correctness criteria.",
                )
            )

    return SystemHeldOutSummary(
        system_name=system_name,
        retrieval_clean_correctness=MetricFraction.from_counts(clean_hits, total),
        entity_leakage_rate=MetricFraction.from_counts(entity_leaks, len(single_entity)),
        unsupported_abstention_correctness=MetricFraction.from_counts(abstention_hits, len(abstention_cases)),
        temporal_correctness=MetricFraction.from_counts(temporal_hits, len(temporal_cases)),
        conflict_action_correctness=MetricFraction.from_counts(
            conflict_hits, conflict_total, supported=not is_baseline
        ),
        contested_abstention_safety=MetricFraction.from_counts(
            contested_hits, len(contested_cases), supported=not is_baseline
        ),
        rbac_zero_leak_rate=MetricFraction.from_counts(rbac_zero_leaks, len(rbac_cases)),
        rbac_authorized_control_correctness=MetricFraction.from_counts(rbac_ctrl_hits, len(rbac_cases)),
        lifecycle_caution_correctness=MetricFraction.from_counts(
            lifecycle_hits, len(lifecycle_cases), supported=not is_baseline
        ),
        capability_adjusted_clean_correctness=cap_fraction,
        per_category_clean_correctness=per_cat,
        failures=failures,
    )


def run_heldout_benchmark(
    *,
    dataset_path: Path = HELDOUT_JSON_PATH,
) -> HeldOutBenchmarkReport:
    """Verify frozen checksum before and after running all three systems on identical scenarios."""
    sha_before = verify_frozen_heldout_checksum(dataset_path)
    dataset = load_heldout_dataset(dataset_path, verify_checksum=False)

    mm_rows: list[tuple[HeldOutScenario, dict[str, Any]]] = []
    nr_rows: list[tuple[HeldOutScenario, dict[str, Any]]] = []
    mr_rows: list[tuple[HeldOutScenario, dict[str, Any]]] = []

    with tempfile.TemporaryDirectory(prefix="mm_heldout_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for scenario in dataset.scenarios:
            mm_res = _evaluate_memorymesh_heldout(
                scenario,
                db_path=tmp_root / f"{scenario.scenario_id}.db",
            )
            nr_res = _evaluate_baseline_heldout(scenario, baseline_cls=NaiveRAGBaseline)
            mr_res = _evaluate_baseline_heldout(scenario, baseline_cls=MetadataRBACNaiveRAG)

            mm_rows.append((scenario, mm_res))
            nr_rows.append((scenario, nr_res))
            mr_rows.append((scenario, mr_res))

    sha_after = verify_frozen_heldout_checksum(dataset_path)

    mm_summary = _aggregate_system_summary(
        system_name="memorymesh",
        dataset=dataset,
        per_scenario=mm_rows,
        is_baseline=False,
    )
    nr_summary = _aggregate_system_summary(
        system_name="naive_rag",
        dataset=dataset,
        per_scenario=nr_rows,
        is_baseline=True,
        capable_attr="naive_rag_capable",
    )
    mr_summary = _aggregate_system_summary(
        system_name="metadata_rbac_naive_rag",
        dataset=dataset,
        per_scenario=mr_rows,
        is_baseline=True,
        capable_attr="metadata_rbac_capable",
    )

    return HeldOutBenchmarkReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        dataset_version=dataset.dataset_version,
        dataset_path=_format_report_dataset_path(dataset_path),
        frozen_sha256_expected=FROZEN_HELDOUT_SHA256,
        sha256_verified_before=sha_before,
        sha256_verified_after=sha_after,
        total_scenarios=dataset.total_scenarios,
        category_counts=dataset.category_counts,
        systems={
            "memorymesh": mm_summary,
            "naive_rag": nr_summary,
            "metadata_rbac_naive_rag": mr_summary,
        },
        independence_guarantees=[
            "benchmarks/heldout_dataset.py imports only stdlib and Pydantic (zero imports from memorymesh.* or benchmarks.naive_rag).",
            "All 36 scenarios use new infrastructure entities disjoint from the 119 entities in benchmarks/scenarios_100.json and development test examples.",
            "benchmarks/heldout_36.json was frozen and SHA-256 checksummed before evaluation and verified unchanged before and after execution.",
            "MemoryMesh rules were NOT modified or tuned against any held-out failures.",
        ],
        limitations=[
            "Synthetic Held-Out Scope: All 36 held-out scenarios are controlled synthetic test cases designed to stress NLU, retrieval isolation, temporal bounds, conflicts, RBAC, and Priority 3 limitations; they do not establish real-world production corpora accuracy.",
            "Offline Mode Evaluation: MemoryMesh ran in offline local mode (MEMORYMESH_LLM_MODE=local) without cloud Gemini extraction.",
            "Unusual Phrasing & Colloquial Verbs: Local regex extraction/syntactic target guards fail on non-template phrasings and unanchored lowercase entity queries; those failures are preserved honestly below.",
        ],
    )


def _fmt_frac(m: MetricFraction) -> str:
    if not m.supported:
        return f"`NOT_SUPPORTED` (N={m.denominator})"
    if m.rate is None:
        return f"N/A (`{m.numerator}/{m.denominator}`)"
    return f"**{m.rate * 100:.1f}%** (`{m.numerator}/{m.denominator}`)"


def render_heldout_markdown(report: HeldOutBenchmarkReport) -> str:
    """Render a transparent Markdown summary of the held-out evaluation."""
    mm = report.systems["memorymesh"]
    nr = report.systems["naive_rag"]
    mr = report.systems["metadata_rbac_naive_rag"]

    lines: list[str] = [
        "# MemoryMesh Priority 4: Independent Held-Out Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Dataset Version:** `{report.dataset_version}` (`{report.total_scenarios}` scenarios across `9` categories)",
        f"- **Frozen SHA-256 (Verified Before & After):** `{report.sha256_verified_after}`",
        "",
        "## 1. Scenario Distribution",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    for cat, cnt in report.category_counts.items():
        lines.append(f"| `{cat}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 2. Raw Overall Results (All 36 Held-Out Scenarios)",
            "",
            "| Independent Metric | MemoryMesh (Offline Local) | Standard Naive RAG | Metadata-RBAC Naive RAG |",
            "|---|---:|---:|---:|",
            f"| Retrieval Clean Correctness | {_fmt_frac(mm.retrieval_clean_correctness)} | {_fmt_frac(nr.retrieval_clean_correctness)} | {_fmt_frac(mr.retrieval_clean_correctness)} |",
            f"| Entity Leakage Rate *(lower better)* | {_fmt_frac(mm.entity_leakage_rate)} | {_fmt_frac(nr.entity_leakage_rate)} | {_fmt_frac(mr.entity_leakage_rate)} |",
            f"| Unsupported / Abstention Correctness | {_fmt_frac(mm.unsupported_abstention_correctness)} | {_fmt_frac(nr.unsupported_abstention_correctness)} | {_fmt_frac(mr.unsupported_abstention_correctness)} |",
            f"| Temporal Correctness | {_fmt_frac(mm.temporal_correctness)} | {_fmt_frac(nr.temporal_correctness)} | {_fmt_frac(mr.temporal_correctness)} |",
            f"| Conflict Action Correctness | {_fmt_frac(mm.conflict_action_correctness)} | {_fmt_frac(nr.conflict_action_correctness)} | {_fmt_frac(mr.conflict_action_correctness)} |",
            f"| Contested Abstention Safety | {_fmt_frac(mm.contested_abstention_safety)} | {_fmt_frac(nr.contested_abstention_safety)} | {_fmt_frac(mr.contested_abstention_safety)} |",
            f"| RBAC Zero-Leakage Rate | {_fmt_frac(mm.rbac_zero_leak_rate)} | {_fmt_frac(nr.rbac_zero_leak_rate)} | {_fmt_frac(mr.rbac_zero_leak_rate)} |",
            f"| RBAC Authorized Control Correctness | {_fmt_frac(mm.rbac_authorized_control_correctness)} | {_fmt_frac(nr.rbac_authorized_control_correctness)} | {_fmt_frac(mr.rbac_authorized_control_correctness)} |",
            f"| Lifecycle Caution Correctness | {_fmt_frac(mm.lifecycle_caution_correctness)} | {_fmt_frac(nr.lifecycle_caution_correctness)} | {_fmt_frac(mr.lifecycle_caution_correctness)} |",
            "",
            "## 3. Capability-Adjusted Baseline Comparisons",
            "",
            "Baselines are evaluated separately on the subset of held-out scenarios within their architectural capabilities (flat append-only TF-IDF without conflict resolution, temporal bounds, context filtering, or NL clarification):",
            "",
            f"- **Standard Naive RAG (Capable Subset):** {_fmt_frac(nr.capability_adjusted_clean_correctness)} *(single-state public lexical/stopword scenarios)*",
            f"- **Metadata-RBAC Naive RAG (Capable Subset):** {_fmt_frac(mr.capability_adjusted_clean_correctness)} *(adds chunk-level ACL filtering where no decoy/conflict/temporal logic is required)*",
            "",
            "## 4. Per-Category Retrieval Clean Correctness",
            "",
            "| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |",
            "|---|---:|---:|---:|",
        ]
    )
    for cat in report.category_counts:
        lines.append(
            f"| `{cat}` | {_fmt_frac(mm.per_category_clean_correctness[cat])} | "
            f"{_fmt_frac(nr.per_category_clean_correctness[cat])} | "
            f"{_fmt_frac(mr.per_category_clean_correctness[cat])} |"
        )

    lines.extend(["", "## 5. MemoryMesh Failure Examples (Untuned Held-Out Observations)", ""])
    if not mm.failures:
        lines.append("No MemoryMesh retrieval failures observed on this run.")
    else:
        for f in mm.failures:
            lines.append(
                f"- **{f.scenario_id} (`{f.category}`):** `{f.question}` — Expected `{f.expected_summary}`; "
                f"Got `{f.actual_summary}` | Reason: {f.reason}"
            )

    lines.extend(["", "## 6. Independence Guarantees & Limitations", ""])
    for item in report.independence_guarantees:
        lines.append(f"- **Independence:** {item}")
    for lim in report.limitations:
        lines.append(f"- **Limitation:** {lim}")
    lines.append("")
    return "\n".join(lines)


def write_heldout_reports(
    *,
    output_dir: Path = DEFAULT_HELDOUT_REPORTS_DIR,
) -> HeldOutBenchmarkReport:
    """Run held-out evaluation and write JSON + Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = run_heldout_benchmark()
    (output_dir / "heldout_benchmark_report.json").write_text(
        report.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "heldout_benchmark_report.md").write_text(
        render_heldout_markdown(report),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent MemoryMesh held-out benchmark.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_HELDOUT_REPORTS_DIR)
    args = parser.parse_args()
    report = write_heldout_reports(output_dir=args.output_dir)
    mm = report.systems["memorymesh"].retrieval_clean_correctness
    nr = report.systems["naive_rag"].retrieval_clean_correctness
    mr = report.systems["metadata_rbac_naive_rag"].retrieval_clean_correctness
    print(f"SHA256={report.sha256_verified_after}")
    print(f"MemoryMesh={mm.numerator}/{mm.denominator}, NaiveRAG={nr.numerator}/{nr.denominator}, MetaRBAC={mr.numerator}/{mr.denominator}")


if __name__ == "__main__":
    main()
