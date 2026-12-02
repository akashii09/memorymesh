"""
Sprint 3 Tests for NL Temporal Reasoning, Context Switching, and Separated Evaluation.

Verifies:
- Grounded relative & explicit dates ('last month', 'since Monday', 'currently',
  'previously', ISO & written dates) using explicit reference_time only
- Refusal to guess ungrounded or ambiguous temporal expressions ('recently', 'Q3',
  slash dates, missing reference_time)
- Explicit project/customer/environment extraction without guessing missing or
  ambiguous scopes
- Multi-context coexistence and zero cross-context leakage during switching
- Full preservation of RBAC & historical as_of lookup
- Independent Sprint 3 evaluation report passes with 0 failures
"""

from datetime import datetime, timezone

import pytest

from benchmarks.temporal_context_eval import run_temporal_context_eval
from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import MemoryStatus, ResolutionAction, SourceAuthority, SourceProvenance
from memorymesh.nl_parser import (
    extract_nl_claim,
    parse_context_scope,
    parse_temporal_expression,
)
from memorymesh.retriever import ExclusionReason, MemoryRetriever
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def nl_env():
    store = MemoryGraphStore(":memory:")
    adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=adapter)
    retriever = MemoryRetriever(store=store, llm_adapter=adapter)
    yield store, engine, retriever
    store.close()


def test_grounded_relative_and_explicit_dates():
    """Relative expressions ground accurately with reference_time and refuse without it."""
    ref_wed = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)

    last_mo = parse_temporal_expression("Migrated last month", reference_time=ref_wed)
    assert last_mo.status == "grounded"
    assert last_mo.resolved_time == datetime(2026, 11, 2, 14, 0, tzinfo=timezone.utc)

    # Month-end clamping (March 31 -> Feb 28)
    mar31 = datetime(2026, 3, 31, 9, 0, tzinfo=timezone.utc)
    feb = parse_temporal_expression("Updated last month", reference_time=mar31)
    assert feb.resolved_time == datetime(2026, 2, 28, 9, 0, tzinfo=timezone.utc)

    since_mon = parse_temporal_expression("Active since Monday", reference_time=ref_wed)
    assert since_mon.status == "grounded"
    assert since_mon.temporal_role == "since_anchor"
    assert since_mon.resolved_time == datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc)

    # Without reference_time, relative expressions MUST NOT invent a machine date
    ungrounded = parse_temporal_expression("Migrated last month", reference_time=None)
    assert ungrounded.status == "ungrounded"
    assert ungrounded.resolved_time is None
    assert ungrounded.needs_clarification is True


def test_ambiguous_dates_are_never_guessed():
    """Vague or incomplete dates mark ambiguous and request clarification."""
    ref = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)
    for text in (
        "Changed recently",
        "Updated in Q3",
        "Effective 05/06/2026",
        "Deployed on May 5",
        "Migrated last quarter",
        "Scheduled next month",
        "Planned next week",
        "Started this week",
        "Updated a few days ago",
    ):
        res = parse_temporal_expression(text, reference_time=ref)
        assert res.status == "ambiguous"
        assert res.resolved_time is None
        assert res.needs_clarification is True


def test_ambiguous_scopes_and_vague_times_never_silently_ingest(nl_env):
    """Slash-separated scopes and vague temporal phrases raise ValueError and write 0 nodes."""
    store, engine, _ = nl_env
    ref = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)

    for bad_scope_text in (
        "Server A uses Python 3.12 for project Alpha/Beta.",
        "SLA tier is Gold for customer Acme/Globex.",
        "Server A uses Python 3.12 in prod/staging.",
    ):
        parsed_ctx = parse_context_scope(bad_scope_text)
        assert parsed_ctx.ambiguous is True
        assert parsed_ctx.needs_clarification is True
        assert parsed_ctx.context_scope == {}
        with pytest.raises(ValueError):
            engine.ingest(
                bad_scope_text,
                provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.VERIFIED_SYSTEM),
                reference_time=ref,
                parse_nl=True,
            )

    for bad_time_text in (
        "Server A migrated to Python 3.12 last quarter.",
        "Server A will use Python 3.13 next month.",
        "Server A runs Python 3.12 next week.",
        "Server A switched to Python 3.12 this week.",
        "Server A migrated to Python 3.12 a few days ago.",
    ):
        with pytest.raises(ValueError):
            engine.ingest(
                bad_time_text,
                provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.VERIFIED_SYSTEM),
                reference_time=ref,
                parse_nl=True,
            )

    assert store.get_all_nodes() == []


def test_nl_ingestion_and_as_of_time_travel_preserves_history(nl_env):
    """Historical facts are preserved on supersede and recoverable via as_of and 'previously'."""
    store, engine, retriever = nl_env
    ref_dec2 = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)

    r1 = engine.ingest(
        "On 2026-10-15, Server A used Python 3.10.",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
        reference_time=ref_dec2,
        parse_nl=True,
    )
    r2 = engine.ingest(
        "Server A migrated to Python 3.12 last month.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        reference_time=ref_dec2,
        parse_nl=True,
    )
    assert r2.action == ResolutionAction.SUPERSEDE
    assert store.get_node(r1.primary_node.id).status == MemoryStatus.HISTORICAL

    # Ambiguous ingestion refuses to invent valid_from
    with pytest.raises(ValueError, match="Vague"):
        engine.ingest(
            "Server A migrated to Python 3.13 recently.",
            provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
            reference_time=ref_dec2,
            parse_nl=True,
        )

    # Explicit historical as_of query via NL date recovers 3.10, NOT latest 3.12
    past = retriever.retrieve(
        "What Python version did Server A use on 2026-10-20?",
        reference_time=ref_dec2,
        auto_parse_nl=True,
    )
    assert [m.node.value for m in past.selected_memories] == ["3.10"]

    # Current query returns 3.12
    curr = retriever.retrieve(
        "What Python version does Server A currently use?",
        reference_time=ref_dec2,
        auto_parse_nl=True,
    )
    assert [m.node.value for m in curr.selected_memories] == ["3.12"]

    # "previously" query recovers historical 3.10 instead of current 3.12
    prev = retriever.retrieve(
        "What Python version did Server A previously use?",
        reference_time=ref_dec2,
        auto_parse_nl=True,
    )
    assert [m.node.value for m in prev.selected_memories] == ["3.10"]

    # Ungrounded relative query asks clarification rather than guessing machine clock
    clar = retriever.retrieve(
        "What Python version did Server A use last month?",
        reference_time=None,
        auto_parse_nl=True,
    )
    assert clar.selected_memories == []
    assert clar.clarification_needed is not None


def test_context_switching_and_cross_context_leakage_prevention(nl_env):
    """Project, customer, and environment scopes coexist without overwriting or leaking."""
    _, engine, retriever = nl_env
    ref = datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc)

    r_alpha = engine.ingest(
        "Server A uses Python 3.10 for project Alpha in staging.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        reference_time=ref,
        parse_nl=True,
    )
    r_beta = engine.ingest(
        "Server A uses Python 3.12 for project Beta in prod.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        reference_time=ref,
        parse_nl=True,
    )
    r_acme = engine.ingest(
        "Support Desk's SLA tier is Gold for customer Acme.",
        provenance=SourceProvenance(source_id="crm", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        reference_time=ref,
        parse_nl=True,
    )
    r_globex = engine.ingest(
        "Support Desk's SLA tier is Silver for customer Globex.",
        provenance=SourceProvenance(source_id="crm", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        reference_time=ref,
        parse_nl=True,
    )

    assert r_alpha.primary_node.context_scope == {"project": "alpha", "env": "staging"}
    assert r_beta.action == ResolutionAction.COEXIST
    assert r_beta.primary_node.context_scope == {"project": "beta", "env": "prod"}
    assert r_acme.primary_node.context_scope == {"customer": "acme"}
    assert r_globex.action == ResolutionAction.COEXIST

    # Switch between project Alpha and project Beta with zero cross-context leakage
    res_alpha = retriever.retrieve("What Python version does Server A use for project Alpha?", auto_parse_nl=True)
    assert [m.node.value for m in res_alpha.selected_memories] == ["3.10"]
    assert any(e.reason == ExclusionReason.CONTEXT_MISMATCH for e in res_alpha.excluded_memories)

    res_beta = retriever.retrieve("What Python version does Server A use for project Beta?", auto_parse_nl=True)
    assert [m.node.value for m in res_beta.selected_memories] == ["3.12"]

    # Switch between customer Acme and customer Globex
    res_acme = retriever.retrieve("What is Support Desk SLA tier for customer Acme?", auto_parse_nl=True)
    assert [m.node.value for m in res_acme.selected_memories] == ["Gold"]

    res_globex = retriever.retrieve("What is Support Desk SLA tier for customer Globex?", auto_parse_nl=True)
    assert [m.node.value for m in res_globex.selected_memories] == ["Silver"]

    # Ambiguous context refuses to guess
    amb = retriever.retrieve(
        "What Python version does Server A use for project Alpha or Beta?",
        auto_parse_nl=True,
    )
    assert amb.selected_memories == []
    assert amb.clarification_needed is not None


def test_missing_or_proper_noun_context_is_not_guessed():
    """Proper nouns like 'Prod Vault' and unscoped claims must not invent context_scope."""
    assert parse_context_scope("Prod Vault's rotation epoch is EPOCH_2026_Q4.").context_scope == {}
    assert parse_context_scope("Server A uses Python 3.12.").context_scope == {}
    extracted = extract_nl_claim("Customer Acme's SLA tier is Gold for customer Acme in prod.")
    assert extracted.context_scope == {"customer": "acme", "env": "prod"}


def test_sprint3_temporal_context_evaluation_suite():
    """Run independent Sprint 3 evaluation and verify separated metrics & zero failures."""
    rep = run_temporal_context_eval()
    assert rep.failures == []
    assert rep.temporal_supported_cases == 8
    assert rep.temporal_unsupported_ambiguous_cases == 6
    assert rep.temporal_interpretation_accuracy == 1.0
    assert rep.temporal_ambiguity_abstention_accuracy == 1.0
    assert rep.context_total_cases == 8
    assert rep.context_classification_accuracy == 1.0
    assert rep.context_ambiguity_abstention_accuracy == 1.0
    assert rep.e2e_temporal_retrieval_accuracy == 1.0
    assert rep.e2e_context_retrieval_accuracy == 1.0
    assert rep.cross_context_leakage_rate == 0.0
    assert rep.conflict_metrics.precision == 1.0
    assert rep.conflict_metrics.recall == 1.0
    assert rep.conflict_metrics.f1 == 1.0


def test_multiple_historical_versions_validity_windows_and_rbac(nl_env):
    """
    Phase 2: 3.10 -> 3.11 -> 3.12 chain under historical_mode ('previously') must:
    - Never label HISTORICAL records as active
    - Show validity windows
    - Disclose multiple historical versions and k truncation
    - Disclose Current Active Exists ONLY when accessible to caller_role
    - Never leak restricted counts, existence, or values under RBAC
    """
    _, engine, retriever = nl_env

    # 3.10 public -> 3.11 restricted -> 3.12 restricted
    engine.ingest(
        "On 2026-09-01, Server A used Python 3.10.",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
        allowed_roles=["all"],
        parse_nl=True,
    )
    engine.ingest(
        "On 2026-10-15, Server A migrated to Python 3.11.",
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.AUTHENTICATED_USER),
        allowed_roles=["compliance_auditor"],
        parse_nl=True,
    )
    engine.ingest(
        "On 2026-11-20, Server A migrated to Python 3.12.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        allowed_roles=["compliance_auditor"],
        parse_nl=True,
    )

    # 1. Authorized compliance_auditor sees both 3.10 and 3.11, validity windows, count, and active notice
    aud_all = retriever.retrieve(
        "What Python version did Server A previously use?",
        caller_role="compliance_auditor",
        k=5,
        auto_parse_nl=True,
    )
    assert {m.node.value for m in aud_all.selected_memories} == {"3.10", "3.11"}
    assert "active memory record" not in aud_all.answer.lower()
    assert "HISTORICAL memory record(s)" in aud_all.answer
    assert "[HISTORICAL 2026-09-01T00:00:00+00:00 -> 2026-10-15T00:00:00+00:00]" in aud_all.answer
    assert "[HISTORICAL 2026-10-15T00:00:00+00:00 -> 2026-11-20T00:00:00+00:00]" in aud_all.answer
    assert any("Multiple Historical Versions: 2" in w for w in aud_all.warnings)
    assert any("Current Active Exists" in w for w in aud_all.warnings)

    # 2. Truncation with k=1 discloses total historical count (2) and truncation
    aud_trunc = retriever.retrieve(
        "What Python version did Server A previously use?",
        caller_role="compliance_auditor",
        k=1,
        auto_parse_nl=True,
    )
    assert len(aud_trunc.selected_memories) == 1
    assert any("Historical Truncation: 2 historical version(s) matched, showing top 1 (k=1)" in w for w in aud_trunc.warnings)

    # 3. Unauthorized support_agent sees ONLY public 3.10 and learns NOTHING about restricted 3.11 or 3.12
    agent_res = retriever.retrieve(
        "What Python version did Server A previously use?",
        caller_role="support_agent",
        k=5,
        auto_parse_nl=True,
    )
    assert [m.node.value for m in agent_res.selected_memories] == ["3.10"]
    assert "3.11" not in agent_res.answer
    assert "3.12" not in agent_res.answer
    assert "Multiple Historical Versions" not in " ".join(agent_res.warnings)
    assert "Current Active Exists" not in " ".join(agent_res.warnings)
    assert sum(1 for e in agent_res.excluded_memories if e.reason == ExclusionReason.ACCESS_DENIED) == 2
    assert all(e.node_id == "[REDACTED]" for e in agent_res.excluded_memories if e.reason == ExclusionReason.ACCESS_DENIED)
