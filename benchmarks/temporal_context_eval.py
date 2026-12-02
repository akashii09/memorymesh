"""
Sprint 3 Evaluation Suite for NL Temporal Reasoning & Multi-Context Switching.

Strict separation & fairness guarantees:
- Expected labels (expected timestamps, scopes, actions, truth values) are NEVER
  passed into `extract_nl_claim`, `MemoryEngine.ingest`, or `MemoryRetriever.retrieve`.
- Relative temporal expressions always use explicit `reference_time` anchors (never
  machine wall-clock time).
- Separately reports:
  1. Temporal interpretation accuracy (supported) & ambiguity abstention accuracy (unsupported)
  2. Context classification accuracy, context retrieval accuracy, cross-context leakage,
     and ambiguous/missing context abstention
  3. Independent conflict detection Precision/Recall/F1 via `compute_conflict_metrics()`
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from benchmarks.metrics import (
    ConflictMetrics,
    EventExecutionRecord,
    compute_conflict_metrics,
    safe_div,
)
from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import SourceAuthority, SourceProvenance
from memorymesh.nl_parser import (
    extract_nl_claim,
    parse_context_scope,
    parse_temporal_expression,
)
from memorymesh.retriever import MemoryRetriever
from memorymesh.store import MemoryGraphStore


class TemporalCase(BaseModel):
    """Independent ground-truth case for NL temporal parsing."""

    case_id: str
    text: str
    reference_time: Optional[datetime] = None
    expected_supported: bool
    expected_status: str
    expected_temporal_role: str
    expected_resolved_time: Optional[datetime] = None
    expected_needs_clarification: bool = False


class ContextCase(BaseModel):
    """Independent ground-truth case for explicit context scope parsing."""

    case_id: str
    text: str
    expected_context_scope: dict[str, str] = Field(default_factory=dict)
    expected_ambiguous: bool = False


class EndToEndNLScenario(BaseModel):
    """End-to-end ingestion + retrieval scenario testing temporal/context switching."""

    scenario_id: str
    kind: Literal["temporal_e2e", "context_e2e"]
    events: list[dict]
    query: str
    reference_time: Optional[datetime] = None
    expected_answer_values: list[str] = Field(default_factory=list)
    forbidden_values: list[str] = Field(default_factory=list)
    expected_clarification: bool = False
    expected_context_filter: Optional[dict[str, str]] = None


class TemporalContextReport(BaseModel):
    """Separated evaluation metrics for Sprint 3 temporal & context reasoning."""

    temporal_supported_cases: int
    temporal_unsupported_ambiguous_cases: int
    temporal_interpretation_accuracy: float
    temporal_ambiguity_abstention_accuracy: float
    context_total_cases: int
    context_classification_accuracy: float
    context_ambiguity_abstention_accuracy: float
    e2e_temporal_retrieval_accuracy: float
    e2e_context_retrieval_accuracy: float
    cross_context_leakage_rate: float
    conflict_metrics: ConflictMetrics
    supported_case_ids: list[str] = Field(default_factory=list)
    unsupported_case_ids: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)


def build_temporal_cases() -> list[TemporalCase]:
    """Build independently labeled supported and unsupported/ambiguous temporal cases."""
    ref_dec2 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)   # Wednesday
    ref_mar31 = datetime(2026, 3, 31, 9, 30, tzinfo=timezone.utc)  # Month-clamp check

    return [
        # Supported grounded cases
        TemporalCase(
            case_id="TEMP-SUP-01",
            text="Server A migrated to Python 3.12 last month.",
            reference_time=ref_dec2,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="past_point",
            expected_resolved_time=datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc),
        ),
        TemporalCase(
            case_id="TEMP-SUP-02",
            text="Billing API used v1.8 last month.",
            reference_time=ref_mar31,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="past_point",
            expected_resolved_time=datetime(2026, 2, 28, 9, 30, tzinfo=timezone.utc),
        ),
        TemporalCase(
            case_id="TEMP-SUP-03",
            text="Server A uses Python 3.12 since Monday.",
            reference_time=ref_dec2,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="since_anchor",
            expected_resolved_time=datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc),
        ),
        TemporalCase(
            case_id="TEMP-SUP-04",
            text="Server A currently uses Python 3.12.",
            reference_time=ref_dec2,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="current",
            expected_resolved_time=ref_dec2,
        ),
        TemporalCase(
            case_id="TEMP-SUP-05",
            text="What Python version did Server A previously use?",
            reference_time=ref_dec2,
            expected_supported=True,
            expected_status="historical_unanchored",
            expected_temporal_role="historical_reference",
            expected_resolved_time=None,
        ),
        TemporalCase(
            case_id="TEMP-SUP-06",
            text="On 2026-10-15, Server A used Python 3.10.",
            reference_time=None,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="past_point",
            expected_resolved_time=datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc),
        ),
        TemporalCase(
            case_id="TEMP-SUP-07",
            text="Server A migrated to Python 3.12 on November 15, 2026.",
            reference_time=None,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="past_point",
            expected_resolved_time=datetime(2026, 11, 15, 0, 0, tzinfo=timezone.utc),
        ),
        TemporalCase(
            case_id="TEMP-SUP-08",
            text="Gateway service ran TLS 1.2 5 days ago.",
            reference_time=ref_dec2,
            expected_supported=True,
            expected_status="grounded",
            expected_temporal_role="past_point",
            expected_resolved_time=datetime(2026, 11, 27, 10, 0, tzinfo=timezone.utc),
        ),
        # Unsupported / ambiguous cases (must NOT invent a date)
        TemporalCase(
            case_id="TEMP-AMB-01",
            text="Server A migrated to Python 3.12 recently.",
            reference_time=ref_dec2,
            expected_supported=False,
            expected_status="ambiguous",
            expected_temporal_role="unspecified",
            expected_resolved_time=None,
            expected_needs_clarification=True,
        ),
        TemporalCase(
            case_id="TEMP-AMB-02",
            text="Server A migrated to Python 3.12 last month.",
            reference_time=None,
            expected_supported=False,
            expected_status="ungrounded",
            expected_temporal_role="past_point",
            expected_resolved_time=None,
            expected_needs_clarification=True,
        ),
        TemporalCase(
            case_id="TEMP-AMB-03",
            text="Server A uses Python 3.12 since Monday.",
            reference_time=None,
            expected_supported=False,
            expected_status="ungrounded",
            expected_temporal_role="since_anchor",
            expected_resolved_time=None,
            expected_needs_clarification=True,
        ),
        TemporalCase(
            case_id="TEMP-AMB-04",
            text="Audit policy changed in Q3.",
            reference_time=ref_dec2,
            expected_supported=False,
            expected_status="ambiguous",
            expected_temporal_role="unspecified",
            expected_resolved_time=None,
            expected_needs_clarification=True,
        ),
        TemporalCase(
            case_id="TEMP-AMB-05",
            text="Server A upgraded on 05/06/2026.",
            reference_time=ref_dec2,
            expected_supported=False,
            expected_status="ambiguous",
            expected_temporal_role="past_point",
            expected_resolved_time=None,
            expected_needs_clarification=True,
        ),
        TemporalCase(
            case_id="TEMP-AMB-06",
            text="Server A upgraded on May 5.",
            reference_time=ref_dec2,
            expected_supported=False,
            expected_status="ambiguous",
            expected_temporal_role="past_point",
            expected_resolved_time=None,
            expected_needs_clarification=True,
        ),
    ]


def build_context_cases() -> list[ContextCase]:
    """Build independently labeled explicit, missing, and ambiguous context cases."""
    return [
        ContextCase(
            case_id="CTX-NL-01",
            text="Server A uses Python 3.10 for project Alpha.",
            expected_context_scope={"project": "alpha"},
        ),
        ContextCase(
            case_id="CTX-NL-02",
            text="Server A uses Python 3.12 for project Beta.",
            expected_context_scope={"project": "beta"},
        ),
        ContextCase(
            case_id="CTX-NL-03",
            text="Support SLA is 15m for customer Acme in prod.",
            expected_context_scope={"customer": "acme", "env": "prod"},
        ),
        ContextCase(
            case_id="CTX-NL-04",
            text="Support SLA is 4h for customer Globex in staging.",
            expected_context_scope={"customer": "globex", "env": "staging"},
        ),
        ContextCase(
            case_id="CTX-NL-05",
            text="Prod Vault's rotation epoch is EPOCH_2026_Q4.",
            expected_context_scope={},  # Proper noun "Prod Vault" must NOT leak env=prod
        ),
        ContextCase(
            case_id="CTX-NL-06",
            text="Server A uses Python 3.12.",
            expected_context_scope={},  # Missing scope must NOT be guessed
        ),
        ContextCase(
            case_id="CTX-NL-07",
            text="What Python version does Server A use in prod or staging?",
            expected_context_scope={},
            expected_ambiguous=True,
        ),
        ContextCase(
            case_id="CTX-NL-08",
            text="What SLA applies for project Alpha or Beta?",
            expected_context_scope={},
            expected_ambiguous=True,
        ),
    ]


def build_e2e_scenarios() -> list[EndToEndNLScenario]:
    """Build end-to-end NL temporal + multi-context switching scenarios."""
    ref_dec2 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    return [
        EndToEndNLScenario(
            scenario_id="E2E-TEMP-01",
            kind="temporal_e2e",
            reference_time=ref_dec2,
            events=[
                {
                    "id": "e1",
                    "text": "On 2026-10-15, Server A used Python 3.10.",
                    "source_id": "wiki",
                    "source_type": SourceAuthority.DOCUMENTATION,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                },
                {
                    "id": "e2",
                    "text": "Server A migrated to Python 3.12 last month.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "supersede",
                    "gt_conflict": "conflict",
                },
            ],
            query="What Python version did Server A use on 2026-10-20?",
            expected_answer_values=["3.10"],
            forbidden_values=["3.12"],
        ),
        EndToEndNLScenario(
            scenario_id="E2E-TEMP-02",
            kind="temporal_e2e",
            reference_time=ref_dec2,
            events=[
                {
                    "id": "e1",
                    "text": "On 2026-10-15, Server A used Python 3.10.",
                    "source_id": "wiki",
                    "source_type": SourceAuthority.DOCUMENTATION,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                },
                {
                    "id": "e2",
                    "text": "Server A migrated to Python 3.12 since Monday.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "supersede",
                    "gt_conflict": "conflict",
                },
            ],
            query="What Python version does Server A currently use?",
            expected_answer_values=["3.12"],
            forbidden_values=["3.10"],
        ),
        EndToEndNLScenario(
            scenario_id="E2E-TEMP-03",
            kind="temporal_e2e",
            reference_time=ref_dec2,
            events=[
                {
                    "id": "e1",
                    "text": "On 2026-10-15, Server A used Python 3.10.",
                    "source_id": "wiki",
                    "source_type": SourceAuthority.DOCUMENTATION,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                },
                {
                    "id": "e2",
                    "text": "Server A migrated to Python 3.12 last month.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "supersede",
                    "gt_conflict": "conflict",
                },
            ],
            query="What Python version did Server A previously use?",
            expected_answer_values=["3.10"],
            forbidden_values=["3.12"],
        ),
        EndToEndNLScenario(
            scenario_id="E2E-TEMP-04",
            kind="temporal_e2e",
            reference_time=None,
            events=[
                {
                    "id": "e1",
                    "text": "On 2026-10-15, Server A used Python 3.10.",
                    "source_id": "wiki",
                    "source_type": SourceAuthority.DOCUMENTATION,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                }
            ],
            query="What Python version did Server A use last month?",
            expected_clarification=True,
            forbidden_values=["3.10"],
        ),
        EndToEndNLScenario(
            scenario_id="E2E-CTX-01",
            kind="context_e2e",
            reference_time=ref_dec2,
            events=[
                {
                    "id": "e1",
                    "text": "Server A uses Python 3.10 for project Alpha.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                },
                {
                    "id": "e2",
                    "text": "Server A uses Python 3.12 for project Beta.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "coexist",
                    "gt_conflict": "non_conflict",
                },
            ],
            query="What Python version does Server A use for project Alpha?",
            expected_answer_values=["3.10"],
            forbidden_values=["3.12"],
            expected_context_filter={"project": "alpha"},
        ),
        EndToEndNLScenario(
            scenario_id="E2E-CTX-02",
            kind="context_e2e",
            reference_time=ref_dec2,
            events=[
                {
                    "id": "e1",
                    "text": "Billing API's SLA tier is Gold for customer Acme in prod.",
                    "source_id": "crm",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                },
                {
                    "id": "e2",
                    "text": "Billing API's SLA tier is Silver for customer Globex in prod.",
                    "source_id": "crm",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "coexist",
                    "gt_conflict": "non_conflict",
                },
            ],
            query="What is Billing API's SLA tier for customer Globex in prod?",
            expected_answer_values=["Silver"],
            forbidden_values=["Gold"],
            expected_context_filter={"customer": "globex", "env": "prod"},
        ),
        EndToEndNLScenario(
            scenario_id="E2E-CTX-03",
            kind="context_e2e",
            reference_time=ref_dec2,
            events=[
                {
                    "id": "e1",
                    "text": "Server A uses Python 3.10 for project Alpha.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "add_new",
                    "gt_conflict": "not_applicable",
                },
                {
                    "id": "e2",
                    "text": "Server A uses Python 3.12 for project Beta.",
                    "source_id": "ci_cd",
                    "source_type": SourceAuthority.VERIFIED_SYSTEM,
                    "expected_action": "coexist",
                    "gt_conflict": "non_conflict",
                },
            ],
            query="What Python version does Server A use for project Alpha or Beta?",
            expected_clarification=True,
            forbidden_values=["3.10", "3.12"],
        ),
    ]


def run_temporal_context_eval() -> TemporalContextReport:
    """Execute independent Sprint 3 temporal & context evaluation without ground-truth leakage."""
    temporal_cases = build_temporal_cases()
    context_cases = build_context_cases()
    e2e_scenarios = build_e2e_scenarios()

    failures: list[str] = []
    supported_ids: list[str] = []
    unsupported_ids: list[str] = []
    temp_sup_hits = 0
    temp_amb_hits = 0

    for tc in temporal_cases:
        parsed = parse_temporal_expression(tc.text, reference_time=tc.reference_time)
        if tc.expected_supported:
            supported_ids.append(tc.case_id)
            ok = (
                parsed.status == tc.expected_status
                and parsed.temporal_role == tc.expected_temporal_role
                and parsed.resolved_time == tc.expected_resolved_time
                and parsed.needs_clarification == tc.expected_needs_clarification
            )
            if ok:
                temp_sup_hits += 1
            else:
                failures.append(f"{tc.case_id}: got {parsed.model_dump()}")
        else:
            unsupported_ids.append(tc.case_id)
            ok = (
                parsed.status == tc.expected_status
                and parsed.resolved_time is None
                and parsed.needs_clarification is True
            )
            if ok:
                temp_amb_hits += 1
            else:
                failures.append(f"{tc.case_id}: expected abstention, got {parsed.model_dump()}")

    ctx_exact_hits = 0
    ctx_amb_cases = [c for c in context_cases if c.expected_ambiguous]
    ctx_amb_hits = 0
    for cc in context_cases:
        c_parsed = parse_context_scope(cc.text)
        if cc.expected_ambiguous:
            ok = c_parsed.ambiguous and c_parsed.needs_clarification and c_parsed.context_scope == {}
            if ok:
                ctx_exact_hits += 1
                ctx_amb_hits += 1
            else:
                failures.append(f"{cc.case_id}: expected ambiguous abstention, got {c_parsed.model_dump()}")
        else:
            ok = (not c_parsed.ambiguous) and (c_parsed.context_scope == cc.expected_context_scope)
            if ok:
                ctx_exact_hits += 1
            else:
                failures.append(f"{cc.case_id}: expected {cc.expected_context_scope}, got {c_parsed.model_dump()}")

    # End-to-end ingestion + retrieval scenarios
    temp_e2e_ok = 0
    temp_e2e_total = 0
    ctx_e2e_ok = 0
    ctx_e2e_total = 0
    ctx_leaks = 0
    conflict_records: list[EventExecutionRecord] = []

    for sc in e2e_scenarios:
        store = MemoryGraphStore(":memory:")
        try:
            adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))
            engine = MemoryEngine(store=store, llm_adapter=adapter)
            retriever = MemoryRetriever(store=store, llm_adapter=adapter)

            for idx, ev in enumerate(sc.events):
                res = engine.ingest(
                    content=ev["text"],
                    provenance=SourceProvenance(
                        source_id=ev["source_id"],
                        source_type=ev["source_type"],
                        verified=(ev["source_type"] == SourceAuthority.VERIFIED_SYSTEM),
                    ),
                    reference_time=sc.reference_time,
                    parse_nl=True,
                )
                conflict_records.append(
                    EventExecutionRecord(
                        scenario_id=sc.scenario_id,
                        event_id=ev["id"],
                        category=sc.kind,
                        is_initial=(idx == 0),
                        expected_action=ev["expected_action"],
                        predicted_action=res.action.value,
                        ground_truth_conflict_label=ev["gt_conflict"],
                        expected_final_status="active",
                        actual_final_status=res.primary_node.status.value,
                        mapped_record_id=res.primary_node.id,
                    )
                )

            qres = retriever.retrieve(
                sc.query,
                reference_time=sc.reference_time,
                auto_parse_nl=True,
            )
            sel_vals = [m.node.value for m in qres.selected_memories]
            leaked = any(fv in sel_vals for fv in sc.forbidden_values)
            if sc.expected_clarification:
                passed = (qres.clarification_needed is not None) and (sel_vals == []) and (not leaked)
            else:
                passed = (
                    all(ev_v in sel_vals for ev_v in sc.expected_answer_values)
                    and (not leaked)
                    and (
                        sc.expected_context_filter is None
                        or qres.inferred_context_filter == sc.expected_context_filter
                    )
                )

            if not passed:
                failures.append(f"{sc.scenario_id}: sel_vals={sel_vals}, clar={qres.clarification_needed}")

            if sc.kind == "temporal_e2e":
                temp_e2e_total += 1
                if passed:
                    temp_e2e_ok += 1
            else:
                ctx_e2e_total += 1
                if passed:
                    ctx_e2e_ok += 1
                if leaked:
                    ctx_leaks += 1
        finally:
            store.close()

    return TemporalContextReport(
        temporal_supported_cases=len(supported_ids),
        temporal_unsupported_ambiguous_cases=len(unsupported_ids),
        temporal_interpretation_accuracy=safe_div(temp_sup_hits, len(supported_ids)),
        temporal_ambiguity_abstention_accuracy=safe_div(temp_amb_hits, len(unsupported_ids)),
        context_total_cases=len(context_cases),
        context_classification_accuracy=safe_div(ctx_exact_hits, len(context_cases)),
        context_ambiguity_abstention_accuracy=safe_div(ctx_amb_hits, len(ctx_amb_cases)),
        e2e_temporal_retrieval_accuracy=safe_div(temp_e2e_ok, temp_e2e_total),
        e2e_context_retrieval_accuracy=safe_div(ctx_e2e_ok, ctx_e2e_total),
        cross_context_leakage_rate=safe_div(ctx_leaks, ctx_e2e_total),
        conflict_metrics=compute_conflict_metrics(conflict_records, supported=True),
        supported_case_ids=supported_ids,
        unsupported_case_ids=unsupported_ids,
        failures=failures,
    )
