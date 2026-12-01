"""
Unit tests for MemoryMesh MODIFY support (Task 1.2).

Verifies:
- Conservative automatic refinement detection (3.12 -> 3.12.4, 123 Main St -> 123 Main St, Apt 4B)
- Ambiguous extensions (Gold -> Gold Plus) require explicit is_modification=True
- Boundary and negation guards prevent false positives (3.1 -> 3.10, deprecated clauses)
- RBAC restriction preservation when allowed_roles=None
- CONTESTED memories are never silently modified
- Lower-authority sources cannot modify higher-authority memories
- Out-of-order timestamp rejection (ValueError) & timezone-safe UTC normalization
- Dependency edge preservation + NEEDS_REVIEW cascade alerts
- Time-travel retrieval across chained modifications
- Atomic transaction rollback on midway failure
"""

from datetime import datetime, timedelta, timezone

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
    """Create isolated local-mode (store, engine, retriever) for MODIFY tests."""
    store = MemoryGraphStore(db_path=str(tmp_path / "modify_test.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=llm)
    retriever = MemoryRetriever(store=store, llm_adapter=llm)
    yield store, engine, retriever
    store.close()


def test_auto_modify_version_refinement_and_history_preservation(env):
    """Dotted version refinement (3.12 -> 3.12.4) triggers MODIFY and preserves original node/provenance."""
    store, engine, _ = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 15, tzinfo=timezone.utc)

    r1 = engine.ingest(
        content="Server A uses Python 3.12.",
        valid_from=t1,
        provenance=SourceProvenance(
            source_id="ci_cd_1",
            source_type=SourceAuthority.DOCUMENTATION,
            verified=False,
        ),
    )
    r2 = engine.ingest(
        content="Server A uses Python 3.12.4.",
        valid_from=t2,
        provenance=SourceProvenance(
            source_id="ci_cd_2",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    assert r2.action == ResolutionAction.MODIFY
    assert r2.primary_node.status == MemoryStatus.ACTIVE
    assert r2.primary_node.value == "3.12.4"
    assert r2.primary_node.provenance.source_id == "ci_cd_2"
    assert r2.primary_node.provenance.verified is True

    assert len(r2.edges_created) == 1
    edge = r2.edges_created[0]
    assert edge.edge_type == EdgeType.MODIFIES
    assert edge.source_node_id == r2.primary_node.id
    assert edge.target_node_id == r1.primary_node.id

    old_reloaded = store.get_node(r1.primary_node.id)
    assert old_reloaded is not None
    assert old_reloaded.status == MemoryStatus.HISTORICAL
    assert old_reloaded.valid_from == t1
    assert old_reloaded.valid_to == t2
    assert old_reloaded.value == "3.12"
    assert old_reloaded.provenance.source_id == "ci_cd_1"
    assert old_reloaded.provenance.verified is False
    assert old_reloaded.confidence == pytest.approx(0.75)


def test_auto_modify_address_clause_refinement(env):
    """Punctuation-delimited address refinement (123 Main St -> 123 Main St, Apt 4B) triggers MODIFY."""
    _, engine, _ = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 10, tzinfo=timezone.utc)

    r1 = engine.ingest(
        content="Customer 101's address is 123 Main St.",
        entity="customer_101",
        attribute="address",
        value="123 Main St",
        valid_from=t1,
        provenance=SourceProvenance(source_id="kyc_1", source_type=SourceAuthority.AUTHENTICATED_USER),
    )
    r2 = engine.ingest(
        content="Customer 101's address is 123 Main St, Apt 4B.",
        entity="customer_101",
        attribute="address",
        value="123 Main St, Apt 4B",
        valid_from=t2,
        provenance=SourceProvenance(source_id="kyc_2", source_type=SourceAuthority.AUTHENTICATED_USER),
    )

    assert r2.action == ResolutionAction.MODIFY
    assert r2.edges_created[0].edge_type == EdgeType.MODIFIES
    assert r2.edges_created[0].target_node_id == r1.primary_node.id


def test_ambiguous_extension_requires_explicit_is_modification(env):
    """Ambiguous extension (Gold -> Gold Plus) must NOT auto-MODIFY without is_modification=True."""
    store, engine, _ = env

    # Without is_modification=True at equal authority -> CONTEST (conservative guard)
    engine.ingest(
        content="Customer 101 tier is Gold.",
        entity="customer_101",
        attribute="tier",
        value="Gold",
        provenance=SourceProvenance(source_id="agent_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    ambiguous = engine.ingest(
        content="Customer 101 tier is Gold Plus.",
        entity="customer_101",
        attribute="tier",
        value="Gold Plus",
        provenance=SourceProvenance(source_id="agent_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert ambiguous.action == ResolutionAction.CONTEST

    # Clean entity with explicit is_modification=True -> MODIFY
    base = engine.ingest(
        content="Customer 202 tier is Gold.",
        entity="customer_202",
        attribute="tier",
        value="Gold",
        provenance=SourceProvenance(source_id="crm_1", source_type=SourceAuthority.AUTHENTICATED_USER),
    )
    explicit = engine.ingest(
        content="Customer 202 tier is Gold Plus.",
        entity="customer_202",
        attribute="tier",
        value="Gold Plus",
        is_modification=True,
        provenance=SourceProvenance(source_id="crm_2", source_type=SourceAuthority.AUTHENTICATED_USER),
    )
    assert explicit.action == ResolutionAction.MODIFY
    assert explicit.edges_created[0].edge_type == EdgeType.MODIFIES
    assert store.get_node(base.primary_node.id).status == MemoryStatus.HISTORICAL


def test_boundary_and_negation_guards_prevent_false_modify(env):
    """3.1 -> 3.10 and negated suffixes must NOT trigger automatic MODIFY."""
    _, engine, _ = env

    engine.ingest(
        content="Tool A uses v3.1.",
        entity="tool_a",
        attribute="version",
        value="3.1",
        provenance=SourceProvenance(source_id="doc_1", source_type=SourceAuthority.DOCUMENTATION),
    )
    r_310 = engine.ingest(
        content="Tool A uses v3.10.",
        entity="tool_a",
        attribute="version",
        value="3.10",
        provenance=SourceProvenance(source_id="doc_2", source_type=SourceAuthority.DOCUMENTATION),
    )
    assert r_310.action == ResolutionAction.CONTEST

    engine.ingest(
        content="Customer 303 address is 123 Main St.",
        entity="customer_303",
        attribute="address",
        value="123 Main St",
        provenance=SourceProvenance(source_id="crm_1", source_type=SourceAuthority.DOCUMENTATION),
    )
    r_neg = engine.ingest(
        content="Customer 303 address is 123 Main St (no longer valid).",
        entity="customer_303",
        attribute="address",
        value="123 Main St (no longer valid)",
        provenance=SourceProvenance(source_id="crm_2", source_type=SourceAuthority.DOCUMENTATION),
    )
    assert r_neg.action == ResolutionAction.CONTEST


def test_modify_preserves_restricted_rbac_when_allowed_roles_none(env):
    """Modifying a restricted memory with allowed_roles=None must preserve its RBAC roles."""
    _, engine, retriever = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)

    engine.ingest(
        content="Customer 101's address is 123 Main St.",
        entity="customer_101",
        attribute="address",
        value="123 Main St",
        allowed_roles=["support_agent", "compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="kyc_1", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    modified = engine.ingest(
        content="Customer 101's address is 123 Main St, Apt 4B.",
        entity="customer_101",
        attribute="address",
        value="123 Main St, Apt 4B",
        allowed_roles=None,
        valid_from=t2,
        provenance=SourceProvenance(source_id="kyc_2", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    assert modified.action == ResolutionAction.MODIFY
    assert modified.primary_node.allowed_roles == ["support_agent", "compliance_auditor"]

    bot_res = retriever.retrieve("What is Customer 101 address?", caller_role="unverified_bot")
    assert bot_res.selected_memories == []
    assert "Apt 4B" not in bot_res.answer
    assert all(e.reason == ExclusionReason.ACCESS_DENIED for e in bot_res.excluded_memories)

    agent_res = retriever.retrieve("What is Customer 101 address?", caller_role="support_agent")
    assert [m.node.value for m in agent_res.selected_memories] == ["123 Main St, Apt 4B"]


def test_modify_never_silently_modifies_contested_memories(env):
    """CONTESTED memories cannot be silently modified automatically or with is_modification=True."""
    store, engine, _ = env

    n1 = engine.ingest(
        content="Customer 101's address is 123 Main St.",
        entity="customer_101",
        attribute="address",
        value="123 Main St",
        provenance=SourceProvenance(source_id="agent_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    n2 = engine.ingest(
        content="Customer 101's address is 999 Oak Ave.",
        entity="customer_101",
        attribute="address",
        value="999 Oak Ave",
        provenance=SourceProvenance(source_id="agent_2", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    # Auto refinement pattern at equal authority must NOT turn CONTESTED into MODIFY
    auto_res = engine.ingest(
        content="Customer 101's address is 123 Main St, Apt 4B.",
        entity="customer_101",
        attribute="address",
        value="123 Main St, Apt 4B",
        provenance=SourceProvenance(source_id="agent_3", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert auto_res.action == ResolutionAction.CONTEST
    assert store.get_node(n1.id).status == MemoryStatus.CONTESTED
    assert store.get_node(n2.id).status == MemoryStatus.CONTESTED

    # Explicit is_modification=True against CONTESTED nodes raises ValueError
    with pytest.raises(ValueError, match="Cannot modify contested memories"):
        engine.ingest(
            content="Customer 101's address is 123 Main St, Suite 2.",
            entity="customer_101",
            attribute="address",
            value="123 Main St, Suite 2",
            is_modification=True,
            provenance=SourceProvenance(source_id="agent_4", source_type=SourceAuthority.CHAT_CLAIM),
        )


def test_lower_authority_cannot_modify_higher_authority(env):
    """Lower-authority source attempting modification (auto or explicit) is REJECTED."""
    store, engine, _ = env

    kyc = engine.ingest(
        content="Customer 101's address is 123 Main St.",
        entity="customer_101",
        attribute="address",
        value="123 Main St",
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    rumor_auto = engine.ingest(
        content="Customer 101's address is 123 Main St, Apt 99.",
        entity="customer_101",
        attribute="address",
        value="123 Main St, Apt 99",
        provenance=SourceProvenance(source_id="chat_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert rumor_auto.action == ResolutionAction.REJECT

    rumor_explicit = engine.ingest(
        content="Customer 101's address is 123 Main St, Floor 5.",
        entity="customer_101",
        attribute="address",
        value="123 Main St, Floor 5",
        is_modification=True,
        provenance=SourceProvenance(source_id="chat_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    assert rumor_explicit.action == ResolutionAction.REJECT
    assert store.get_node(kyc.id).status == MemoryStatus.ACTIVE


def test_out_of_order_modification_timestamp_rejected_and_timezone_safe(env):
    """Out-of-order valid_from raises ValueError; mixed naive/offset datetimes compare safely in UTC."""
    store, engine, _ = env
    t1_utc = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)

    base = engine.ingest(
        content="Server A uses Python 3.12.",
        valid_from=t1_utc,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    # Naive datetime earlier than t1_utc -> ValueError, nothing modified
    naive_earlier = datetime(2026, 11, 10, 11, 0)
    with pytest.raises(ValueError, match="precedes existing memory"):
        engine.ingest(
            content="Server A uses Python 3.12.4.",
            valid_from=naive_earlier,
            provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        )
    assert store.get_node(base.id).status == MemoryStatus.ACTIVE

    # Offset (+05:30) datetime that is 18:00+05:30 (= 12:30 UTC > 12:00 UTC) -> succeeds and normalizes to UTC
    ist = timezone(timedelta(hours=5, minutes=30))
    later_ist = datetime(2026, 11, 10, 18, 0, tzinfo=ist)
    ok = engine.ingest(
        content="Server A uses Python 3.12.4.",
        valid_from=later_ist,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert ok.action == ResolutionAction.MODIFY
    assert ok.primary_node.valid_from == datetime(2026, 11, 10, 12, 30, tzinfo=timezone.utc)
    assert store.get_node(base.id).valid_to == datetime(2026, 11, 10, 12, 30, tzinfo=timezone.utc)


def test_modify_cascades_needs_review_and_preserves_dependency_edges(env):
    """MODIFY preserves original DEPENDS_ON edges and marks downstream dependents NEEDS_REVIEW."""
    store, engine, _ = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 5, tzinfo=timezone.utc)

    addr = engine.ingest(
        content="Customer 101's address is 123 Main St.",
        entity="customer_101",
        attribute="address",
        value="123 Main St",
        valid_from=t1,
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node
    card_dispatch = engine.ingest(
        content="Dispatch replacement debit card to Customer 101 address.",
        entity="card_dispatch_101",
        attribute="shipping_label",
        value="123 Main St",
        valid_from=t1,
        depends_on_ids=[addr.id],
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    mod = engine.ingest(
        content="Customer 101's address is 123 Main St, Apt 4B.",
        entity="customer_101",
        attribute="address",
        value="123 Main St, Apt 4B",
        valid_from=t2,
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    assert mod.action == ResolutionAction.MODIFY
    assert len(mod.cascade_alerts) == 1
    assert "NEEDS_REVIEW" in mod.cascade_alerts[0]

    dep_reloaded = store.get_node(card_dispatch.id)
    assert dep_reloaded is not None
    assert dep_reloaded.status == MemoryStatus.NEEDS_REVIEW
    assert "modified" in (dep_reloaded.decision_reason or "").lower()

    # Original DEPENDS_ON edge to `addr.id` remains intact alongside the new MODIFIES edge
    dep_edges = [e for e in store.get_edges_for_node(addr.id) if e.edge_type == EdgeType.DEPENDS_ON]
    mod_edges = [e for e in store.get_edges_for_node(addr.id) if e.edge_type == EdgeType.MODIFIES]
    assert len(dep_edges) == 1 and dep_edges[0].source_node_id == card_dispatch.id
    assert len(mod_edges) == 1 and mod_edges[0].source_node_id == mod.primary_node.id


def test_modify_time_travel_chain_via_retriever(env):
    """Chained modifications (v1 -> v2 -> v3) can be queried accurately at any past point in time."""
    _, engine, retriever = env
    t1 = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 15, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 1, tzinfo=timezone.utc)

    engine.ingest(
        content="Server A uses Python 3.",
        entity="server_a",
        attribute="python_version",
        value="3",
        valid_from=t1,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    engine.ingest(
        content="Server A uses Python 3.12.",
        entity="server_a",
        attribute="python_version",
        value="3.12",
        valid_from=t2,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    engine.ingest(
        content="Server A uses Python 3.12.4.",
        entity="server_a",
        attribute="python_version",
        value="3.12.4",
        valid_from=t3,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    at_t1 = retriever.retrieve("What Python version does Server A use?", as_of=datetime(2026, 10, 10, tzinfo=timezone.utc))
    assert [m.node.value for m in at_t1.selected_memories] == ["3"]

    at_t2 = retriever.retrieve("What Python version does Server A use?", as_of=datetime(2026, 10, 20, tzinfo=timezone.utc))
    assert [m.node.value for m in at_t2.selected_memories] == ["3.12"]

    at_now = retriever.retrieve("What Python version does Server A use?", as_of=datetime(2026, 11, 15, tzinfo=timezone.utc))
    assert [m.node.value for m in at_now.selected_memories] == ["3.12.4"]
    historical = [e for e in at_now.excluded_memories if e.reason == ExclusionReason.HISTORICAL_OUTDATED]
    assert len(historical) == 2


def test_modify_rolls_back_atomically_on_midway_failure(env, monkeypatch):
    """If MODIFY fails when adding the MODIFIES edge, all writes roll back atomically."""
    store, engine, _ = env

    base = engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node
    dep = engine.ingest(
        content="Auth service targets Server A Python 3.12.",
        entity="auth_service",
        attribute="deploy_target",
        value="python_3_12",
        depends_on_ids=[base.id],
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    audit_count_before = len(store.get_audit_log())

    def failing_add_edge(_edge):
        raise RuntimeError("Simulated DB error while adding MODIFIES edge")

    monkeypatch.setattr(store, "add_edge", failing_add_edge)

    with pytest.raises(RuntimeError, match="Simulated DB error"):
        engine.ingest(
            content="Server A uses Python 3.12.4.",
            provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
        )

    assert len(store.get_all_nodes()) == 2
    reloaded_base = store.get_node(base.id)
    reloaded_dep = store.get_node(dep.id)
    assert reloaded_base is not None and reloaded_base.status == MemoryStatus.ACTIVE
    assert reloaded_base.valid_to is None
    assert reloaded_dep is not None and reloaded_dep.status == MemoryStatus.ACTIVE
    assert [e for e in store.get_all_edges() if e.edge_type == EdgeType.MODIFIES] == []
    assert len(store.get_audit_log()) == audit_count_before
