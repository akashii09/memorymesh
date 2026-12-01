"""
Tests for Task 1.3A (Audit Finding B1):
- CONTESTED same-value confirmation by higher authority resolves conflict cleanly
- CONTESTED same-value confirmation by equal/lower authority never silently MERGEs or hides disputes
- ACTIVE same-value confirmation by higher authority upgrades provenance & verification without downgrade
- Preserves RBAC restrictions, historical records, dependency cascades, and atomic rollback
"""

from datetime import datetime, timezone

import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    MemoryStatus,
    ResolutionAction,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.retriever import ExclusionReason, MemoryRetriever
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def env(tmp_path):
    """Create isolated local-mode (store, engine, retriever) for B1 tests."""
    store = MemoryGraphStore(db_path=str(tmp_path / "b1_test.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=llm)
    retriever = MemoryRetriever(store=store, llm_adapter=llm)
    yield store, engine, retriever
    store.close()


def test_higher_authority_confirms_contested_value_resolves_conflict(env):
    """Higher-authority confirmation of one disputed value resolves CONTESTED and cascades to loser dependents."""
    store, engine, retriever = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 3, tzinfo=timezone.utc)

    r_gold = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        valid_from=t1,
        provenance=SourceProvenance(source_id="agent_alice", source_type=SourceAuthority.CHAT_CLAIM),
    )
    r_silver = engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        valid_from=t2,
        provenance=SourceProvenance(source_id="agent_bob", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert r_silver.action == ResolutionAction.CONTEST

    silver_dep = engine.ingest(
        content="Apply silver tier fee schedule for Customer 101.",
        entity="customer_101",
        attribute="fee_schedule",
        value="silver_fee",
        valid_from=t2,
        depends_on_ids=[r_silver.primary_node.id],
        provenance=SourceProvenance(source_id="billing_svc", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    gold_dep = engine.ingest(
        content="Apply gold tier lounge access for Customer 101.",
        entity="customer_101",
        attribute="lounge_access",
        value="gold_lounge",
        valid_from=t2,
        depends_on_ids=[r_gold.primary_node.id],
        provenance=SourceProvenance(source_id="perk_svc", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    resolved = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        valid_from=t3,
        provenance=SourceProvenance(
            source_id="crm_core",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            channel="crm_sync",
            verified=True,
        ),
    )

    assert resolved.action == ResolutionAction.SUPERSEDE
    assert resolved.primary_node.status == MemoryStatus.ACTIVE
    assert resolved.primary_node.value == "gold"
    assert resolved.primary_node.provenance.source_type == SourceAuthority.VERIFIED_SYSTEM
    assert resolved.primary_node.provenance.source_id == "crm_core"
    assert resolved.primary_node.provenance.verified is True
    assert resolved.primary_node.confidence == pytest.approx(0.99)
    assert resolved.primary_node.corroboration_count == 2

    # Both previously contested nodes are now closed HISTORICAL records
    old_gold = store.get_node(r_gold.primary_node.id)
    old_silver = store.get_node(r_silver.primary_node.id)
    assert old_gold is not None and old_gold.status == MemoryStatus.HISTORICAL
    assert old_gold.valid_to == t3
    assert old_gold.provenance.source_id == "agent_alice"
    assert old_silver is not None and old_silver.status == MemoryStatus.HISTORICAL
    assert old_silver.valid_to == t3

    edge_types = {(e.target_node_id, e.edge_type) for e in resolved.edges_created}
    assert (old_gold.id, EdgeType.CORROBORATES) in edge_types
    assert (old_silver.id, EdgeType.SUPERSEDES) in edge_types

    # Dependent of losing 'silver' is flagged NEEDS_REVIEW; dependent of confirmed 'gold' stays ACTIVE
    assert store.get_node(silver_dep.id).status == MemoryStatus.NEEDS_REVIEW
    assert store.get_node(gold_dep.id).status == MemoryStatus.ACTIVE
    assert len(resolved.cascade_alerts) == 1

    # Audit trail captures the authority resolution
    audits = [a for a in store.get_audit_log() if a["action"] == "RESOLVE_CONTESTED_BY_AUTHORITY"]
    assert len(audits) == 1
    assert old_silver.id in audits[0]["detail"]

    # Active retrieval ranks authoritative 'gold' first, excludes old contested nodes, and has zero conflict warnings
    retrieval = retriever.retrieve("What is Customer 101 tier?")
    selected_ids = [m.node.id for m in retrieval.selected_memories]
    assert selected_ids[0] == resolved.primary_node.id
    assert old_gold.id not in selected_ids
    assert old_silver.id not in selected_ids
    historical_ids = {
        e.node_id for e in retrieval.excluded_memories if e.reason == ExclusionReason.HISTORICAL_OUTDATED
    }
    assert {old_gold.id, old_silver.id}.issubset(historical_ids)
    assert not any("Conflict Alert" in w for w in retrieval.warnings)


def test_equal_authority_same_value_does_not_resolve_or_inflate_contested(env):
    """Equal-authority repetitions of a CONTESTED value must never silently MERGE or hide the dispute."""
    store, engine, retriever = env

    r1 = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="agent_alice", source_type=SourceAuthority.CHAT_CLAIM),
    )
    r2 = engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        provenance=SourceProvenance(source_id="agent_bob", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert r2.action == ResolutionAction.CONTEST

    gold_before = store.get_node(r1.primary_node.id)
    silver_before = store.get_node(r2.primary_node.id)
    assert gold_before is not None and silver_before is not None

    # Same source repeating 'gold'
    rep_same = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="agent_alice", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert rep_same.action == ResolutionAction.CONTEST

    # Distinct equal-authority source repeating 'gold'
    rep_distinct = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="agent_charlie", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert rep_distinct.action == ResolutionAction.CONTEST
    assert rep_distinct.primary_node.status == MemoryStatus.CONTESTED

    gold_after = store.get_node(r1.primary_node.id)
    silver_after = store.get_node(r2.primary_node.id)
    assert gold_after.status == MemoryStatus.CONTESTED
    assert gold_after.confidence == pytest.approx(gold_before.confidence)
    assert gold_after.decision_reason == gold_before.decision_reason
    assert silver_after.status == MemoryStatus.CONTESTED
    assert silver_after.decision_reason == silver_before.decision_reason

    assert store.query_nodes() == []
    res = retriever.retrieve("What is Customer 101 tier?")
    assert res.selected_memories == []
    assert any("Conflict Alert" in w for w in res.warnings)


def test_lower_authority_same_value_rejected_against_contested(env):
    """Lower-authority source repeating a disputed value is REJECTED without disturbing CONTESTED nodes."""
    store, engine, _ = env

    n1 = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="doc_1", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    n2 = engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        provenance=SourceProvenance(source_id="doc_2", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    n1_before = store.get_node(n1.id)
    rejected = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="rumor_bot", source_type=SourceAuthority.UNVERIFIED_EXTERNAL),
    )
    assert rejected.action == ResolutionAction.REJECT
    assert rejected.primary_node.status == MemoryStatus.REJECTED

    n1_after = store.get_node(n1.id)
    n2_after = store.get_node(n2.id)
    assert n1_after.status == MemoryStatus.CONTESTED
    assert n1_after.confidence == pytest.approx(n1_before.confidence)
    assert n1_after.decision_reason == n1_before.decision_reason
    assert n2_after.status == MemoryStatus.CONTESTED


def test_higher_authority_confirms_active_value_upgrades_provenance_without_downgrade(env):
    """Higher-authority confirmation of an ACTIVE claim promotes authoritative provenance & never downgrades."""
    store, engine, retriever = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 5, tzinfo=timezone.utc)

    low = engine.ingest(
        content="Server A uses Python 3.12.",
        valid_from=t1,
        provenance=SourceProvenance(
            source_id="chat_user_1",
            source_type=SourceAuthority.CHAT_CLAIM,
            verified=False,
        ),
    ).primary_node
    assert low.confidence == pytest.approx(0.50)

    dep = engine.ingest(
        content="Auth service targets Server A Python 3.12.",
        entity="auth_service",
        attribute="runtime",
        value="3.12",
        valid_from=t1,
        depends_on_ids=[low.id],
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    confirmed = engine.ingest(
        content="Server A uses Python 3.12.",
        valid_from=t2,
        provenance=SourceProvenance(
            source_id="ci_cd",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            channel="ci_cd_webhook",
            verified=True,
        ),
    )

    assert confirmed.action == ResolutionAction.MERGE
    assert confirmed.primary_node.status == MemoryStatus.ACTIVE
    assert confirmed.primary_node.provenance.source_type == SourceAuthority.VERIFIED_SYSTEM
    assert confirmed.primary_node.provenance.source_id == "ci_cd"
    assert confirmed.primary_node.provenance.verified is True
    assert confirmed.primary_node.confidence == pytest.approx(0.99)
    assert confirmed.primary_node.corroboration_count == 2
    assert set(confirmed.primary_node.provenance.corroborating_sources) == {"chat_user_1", "ci_cd"}

    # Prior low-authority node is preserved as HISTORICAL with its original provenance
    old_reloaded = store.get_node(low.id)
    assert old_reloaded is not None and old_reloaded.status == MemoryStatus.HISTORICAL
    assert old_reloaded.valid_to == t2
    assert old_reloaded.provenance.verified is False
    assert old_reloaded.confidence == pytest.approx(0.50)
    assert confirmed.edges_created[0].edge_type == EdgeType.CORROBORATES

    # Confirming the exact same value must NOT mark dependents NEEDS_REVIEW
    assert store.get_node(dep.id).status == MemoryStatus.ACTIVE

    # Confidence never downgrades even when existing boosted confidence exceeds incoming authority weight
    high_conf_chat = engine.ingest(
        content="Customer 555 plan is starter.",
        entity="customer_555",
        attribute="plan",
        value="starter",
        valid_from=t1,
        provenance=SourceProvenance(source_id="c1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    high_conf_chat.confidence = 0.85
    store.update_node(high_conf_chat)

    doc_confirm = engine.ingest(
        content="Customer 555 plan is starter.",
        entity="customer_555",
        attribute="plan",
        value="starter",
        valid_from=t2,
        provenance=SourceProvenance(source_id="doc_policy", source_type=SourceAuthority.DOCUMENTATION),
    )
    assert doc_confirm.primary_node.provenance.source_type == SourceAuthority.DOCUMENTATION
    assert doc_confirm.primary_node.confidence >= 0.85

    # Active query ranks upgraded node first and excludes the old low-authority node as HISTORICAL_OUTDATED
    res = retriever.retrieve("What Python version does Server A use?")
    selected_ids = [m.node.id for m in res.selected_memories]
    assert selected_ids[0] == confirmed.primary_node.id
    assert low.id not in selected_ids
    assert any(
        e.node_id == low.id and e.reason == ExclusionReason.HISTORICAL_OUTDATED
        for e in res.excluded_memories
    )


def test_b1_preserves_restricted_rbac_roles_and_regression_behaviors(env):
    """Restricted RBAC roles stay protected on authority confirmation; conflicting values still CONTEST/SUPERSEDE."""
    _, engine, retriever = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 3, tzinfo=timezone.utc)

    engine.ingest(
        content="VIP 101 limit is 50000.",
        entity="vip_101",
        attribute="limit",
        value="50000",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="VIP 101 limit is 75000.",
        entity="vip_101",
        attribute="limit",
        value="75000",
        allowed_roles=["compliance_auditor"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    resolved = engine.ingest(
        content="VIP 101 limit is 50000.",
        entity="vip_101",
        attribute="limit",
        value="50000",
        allowed_roles=None,
        valid_from=t3,
        provenance=SourceProvenance(source_id="core_bank", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    assert resolved.primary_node.allowed_roles == ["compliance_auditor"]
    bot_res = retriever.retrieve("What is VIP 101 limit?", caller_role="unverified_bot")
    assert bot_res.selected_memories == []
    assert "50000" not in bot_res.answer


def test_b1_contested_confirmation_rolls_back_atomically_on_midway_failure(env, monkeypatch):
    """If higher-authority contested confirmation fails midway, all nodes, edges, and audit log roll back."""
    store, engine, _ = env

    n_gold = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="agent_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    n_silver = engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        provenance=SourceProvenance(source_id="agent_2", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    nodes_before = len(store.get_all_nodes())
    edges_before = len(store.get_all_edges())
    audits_before = len(store.get_audit_log())

    def failing_add_edge(_edge):
        raise RuntimeError("Simulated DB error during contested confirmation")

    monkeypatch.setattr(store, "add_edge", failing_add_edge)

    with pytest.raises(RuntimeError, match="Simulated DB error"):
        engine.ingest(
            content="Customer 101's tier is gold.",
            entity="customer_101",
            attribute="tier",
            value="gold",
            provenance=SourceProvenance(source_id="crm", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        )

    assert len(store.get_all_nodes()) == nodes_before
    assert len(store.get_all_edges()) == edges_before
    assert len(store.get_audit_log()) == audits_before
    assert store.get_node(n_gold.id).status == MemoryStatus.CONTESTED
    assert store.get_node(n_silver.id).status == MemoryStatus.CONTESTED
    assert store.get_node(n_gold.id).valid_to is None
    assert store.get_node(n_silver.id).valid_to is None
