"""
Day 2 Unit Tests for MemoryMesh Conflict Resolution & Confidence Engine.

Verifies:
1. Equal-Authority Conflict Policy (Decision 1A): Both memories quarantined as CONTESTED,
   CONTRADICTS edge created, neither superseded, and both hidden from active retrieval.
2. Higher-Authority Resolution: A verified system can later supersede CONTESTED claims.
3. Diminishing-Returns Confidence + Distinct Source Tracking (Decision 2A):
   - Same source repeating a claim does NOT increase confidence or corroboration_count.
   - Distinct sources boost confidence via `old + 0.08 * (1 - old)`, capped at 0.99.
4. Supersede + Temporal Closing + Dependency Cascade (Python 3.10 -> 3.12).
5. Lower-Authority Rejection (unverified chat cannot overwrite verified KYC data).
6. Context Coexistence (staging vs. prod remain simultaneously ACTIVE).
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
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def engine(tmp_path):
    """Create a fresh MemoryEngine backed by an isolated temporary SQLite DB."""
    store = MemoryGraphStore(db_path=str(tmp_path / "day2_test.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    eng = MemoryEngine(store=store, llm_adapter=llm)
    yield eng
    store.close()


def test_equal_authority_conflict_quarantines_both_as_contested(engine: MemoryEngine):
    """Decision 1A: Equal-authority contradictions quarantine BOTH nodes as CONTESTED."""
    r1 = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(
            source_id="agent_alice",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    )
    assert r1.action == ResolutionAction.ADD_NEW
    assert r1.primary_node.status == MemoryStatus.ACTIVE

    r2 = engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        provenance=SourceProvenance(
            source_id="agent_bob",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    )
    assert r2.action == ResolutionAction.CONTEST
    assert r2.primary_node.status == MemoryStatus.CONTESTED
    assert len(r2.edges_created) == 1
    assert r2.edges_created[0].edge_type == EdgeType.CONTRADICTS

    # Verify original node was ALSO quarantined (not superseded!)
    original = engine.store.get_node(r1.primary_node.id)
    assert original is not None
    assert original.status == MemoryStatus.CONTESTED
    assert original.valid_to is None

    # Neither contested claim should be returned as an active truth
    assert engine.store.query_nodes() == []

    # A higher-authority verified system can later resolve the contested claims
    r3 = engine.ingest(
        content="Customer 101's tier is platinum.",
        entity="customer_101",
        attribute="tier",
        value="platinum",
        provenance=SourceProvenance(
            source_id="crm_core",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    assert r3.action == ResolutionAction.SUPERSEDE
    active = engine.store.query_nodes()
    assert [n.value for n in active] == ["platinum"]


def test_diminishing_returns_confidence_and_duplicate_source_guard(engine: MemoryEngine):
    """Decision 2A: Boost confidence ONLY for distinct sources, capped at 0.99."""
    r1 = engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(
            source_id="agent_1",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    )
    assert r1.primary_node.confidence == pytest.approx(0.50)
    assert r1.primary_node.corroboration_count == 1

    # Same source repeats the claim -> confidence MUST NOT increase
    r_same = engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(
            source_id="agent_1",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    )
    assert r_same.action == ResolutionAction.MERGE
    assert r_same.primary_node.confidence == pytest.approx(0.50)
    assert r_same.primary_node.corroboration_count == 1

    # Distinct second source corroborates -> 0.50 + 0.08 * (1 - 0.50) = 0.54
    r_distinct = engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(
            source_id="agent_2",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    )
    assert r_distinct.action == ResolutionAction.MERGE
    assert r_distinct.primary_node.confidence == pytest.approx(0.54)
    assert r_distinct.primary_node.corroboration_count == 2

    # Repeating from agent_2 again must also be idempotent
    r_distinct_repeat = engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(
            source_id="agent_2",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    )
    assert r_distinct_repeat.primary_node.confidence == pytest.approx(0.54)
    assert r_distinct_repeat.primary_node.corroboration_count == 2

    # Confidence never exceeds 0.99 even after many distinct sources
    conf = 0.985
    for _ in range(10):
        conf = MemoryEngine.boost_confidence(conf)
    assert conf <= 0.99


def test_supersede_closes_history_and_triggers_dependency_cascade(engine: MemoryEngine):
    """Higher authority supersedes old memory, closes valid_to, and flags dependents."""
    t1 = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 15, tzinfo=timezone.utc)

    old_py = engine.ingest(
        content="Server A uses Python 3.10.",
        valid_from=t1,
        provenance=SourceProvenance(
            source_id="wiki_doc",
            source_type=SourceAuthority.DOCUMENTATION,
        ),
    )
    runbook = engine.ingest(
        content="Auth service Dockerfile targets Server A Python runtime.",
        entity="auth_service",
        attribute="deploy_target",
        value="python_3_10",
        valid_from=t1,
        depends_on_ids=[old_py.primary_node.id],
        provenance=SourceProvenance(
            source_id="wiki_doc",
            source_type=SourceAuthority.DOCUMENTATION,
        ),
    )

    upgrade = engine.ingest(
        content="Server A migrated to Python 3.12.",
        valid_from=t2,
        provenance=SourceProvenance(
            source_id="ci_cd_pipeline",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    assert upgrade.action == ResolutionAction.SUPERSEDE
    assert len(upgrade.cascade_alerts) == 1

    old_refreshed = engine.store.get_node(old_py.primary_node.id)
    dep_refreshed = engine.store.get_node(runbook.primary_node.id)
    assert old_refreshed is not None and old_refreshed.status == MemoryStatus.HISTORICAL
    assert old_refreshed.valid_to == t2
    assert dep_refreshed is not None and dep_refreshed.status == MemoryStatus.NEEDS_REVIEW

    # Time-travel check: Oct 15 sees 3.10; Dec 1 sees 3.12
    oct_memories = engine.store.query_nodes(as_of=datetime(2026, 10, 15, tzinfo=timezone.utc))
    assert any(m.value == "3.10" for m in oct_memories)
    assert not any(m.value == "3.12" for m in oct_memories)


def test_lower_authority_claim_is_rejected(engine: MemoryEngine):
    """Unverified chat claim cannot overwrite a verified KYC record."""
    kyc = engine.ingest(
        content="Customer 101's phone number is +1-555-0100.",
        provenance=SourceProvenance(
            source_id="kyc_system",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    rumor = engine.ingest(
        content="Customer 101's phone number changed to +1-555-9999.",
        provenance=SourceProvenance(
            source_id="anon_chat",
            source_type=SourceAuthority.CHAT_CLAIM,
            verified=False,
        ),
    )

    assert rumor.action == ResolutionAction.REJECT
    assert rumor.primary_node.status == MemoryStatus.REJECTED
    assert rumor.edges_created[0].edge_type == EdgeType.CONTRADICTS

    active = engine.store.query_nodes()
    assert len(active) == 1
    assert active[0].id == kyc.primary_node.id
    assert active[0].value == "+1-555-0100"


def test_distinct_context_scopes_coexist(engine: MemoryEngine):
    """Same entity & attribute in staging vs. prod must coexist cleanly."""
    staging = engine.ingest(
        content="Server A uses Python 3.10 in staging.",
        provenance=SourceProvenance(
            source_id="ci_cd",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    prod = engine.ingest(
        content="Server A migrated to Python 3.12 in prod.",
        provenance=SourceProvenance(
            source_id="ci_cd",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    assert staging.action == ResolutionAction.ADD_NEW
    assert prod.action == ResolutionAction.COEXIST
    assert prod.edges_created[0].edge_type == EdgeType.COEXISTS_WITH

    prod_only = engine.store.query_nodes(context_filter={"env": "prod"})
    staging_only = engine.store.query_nodes(context_filter={"env": "staging"})
    assert [n.value for n in prod_only] == ["3.12"]
    assert [n.value for n in staging_only] == ["3.10"]


def test_out_of_order_supersede_rejected_and_rolled_back(engine: MemoryEngine):
    """Out-of-order higher-authority SUPERSEDE raises ValueError and leaves store unchanged."""
    t_existing_utc = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)
    t_earlier_utc = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)
    t_earlier_naive = datetime(2026, 11, 15, 11, 0)
    t_later_naive = datetime(2026, 11, 16, 9, 0)

    base = engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        valid_from=t_existing_utc,
        provenance=SourceProvenance(
            source_id="support_chat",
            source_type=SourceAuthority.CHAT_CLAIM,
        ),
    ).primary_node

    nodes_before = len(engine.store.get_all_nodes())
    edges_before = len(engine.store.get_all_edges(caller_role="admin"))
    audits_before = len(engine.store.get_audit_log(limit=100, caller_role="admin"))

    for bad_time in (t_earlier_utc, t_earlier_naive):
        with pytest.raises(ValueError, match=r"Supersession timestamp .* precedes existing memory"):
            engine.ingest(
                content="Customer 101's tier is gold.",
                entity="customer_101",
                attribute="tier",
                value="gold",
                valid_from=bad_time,
                provenance=SourceProvenance(
                    source_id="kyc_system",
                    source_type=SourceAuthority.VERIFIED_SYSTEM,
                    verified=True,
                ),
            )

        refreshed = engine.store.get_node(base.id)
        assert refreshed is not None
        assert refreshed.status == MemoryStatus.ACTIVE
        assert refreshed.valid_to is None
        assert len(engine.store.get_all_nodes()) == nodes_before
        assert len(engine.store.get_all_edges(caller_role="admin")) == edges_before
        assert len(engine.store.get_audit_log(limit=100, caller_role="admin")) == audits_before

    # Chronologically valid naive timestamp (>= existing UTC valid_from) succeeds and normalizes to UTC
    ok = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        valid_from=t_later_naive,
        provenance=SourceProvenance(
            source_id="kyc_system",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    assert ok.action == ResolutionAction.SUPERSEDE
    assert ok.primary_node.valid_from == datetime(2026, 11, 16, 9, 0, tzinfo=timezone.utc)
    closed = engine.store.get_node(base.id)
    assert closed is not None
    assert closed.status == MemoryStatus.HISTORICAL
    assert closed.valid_to == datetime(2026, 11, 16, 9, 0, tzinfo=timezone.utc)


def test_fully_structured_ingest_skips_extract_claim(engine: MemoryEngine, monkeypatch):
    """Fully structured claims with explicit context_scope must bypass llm.extract_claim."""
    def fail_if_called(_content: str):
        raise AssertionError("extract_claim should not be called for fully structured claims")

    monkeypatch.setattr(engine.llm, "extract_claim", fail_if_called)

    prov = SourceProvenance(
        source_id="kyc_api",
        source_type=SourceAuthority.VERIFIED_SYSTEM,
        verified=True,
    )
    r_empty_scope = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        context_scope={},
        provenance=prov,
    )
    assert r_empty_scope.primary_node.entity == "customer_101"
    assert r_empty_scope.primary_node.attribute == "tier"
    assert r_empty_scope.primary_node.value == "gold"
    assert r_empty_scope.primary_node.context_scope == {}

    r_scoped = engine.ingest(
        content="Server A uses Python 3.12 in prod.",
        entity="server_a",
        attribute="python_version",
        value="3.12",
        context_scope={"env": "prod"},
        provenance=prov,
    )
    assert r_scoped.primary_node.context_scope == {"env": "prod"}


def test_ingest_missing_context_scope_still_invokes_extract_claim(engine: MemoryEngine, monkeypatch):
    """When context_scope is None, extract_claim is still invoked to infer context scope."""
    calls: list[str] = []
    original_extract = engine.llm.extract_claim

    def spy_extract(text: str):
        calls.append(text)
        return original_extract(text)

    monkeypatch.setattr(engine.llm, "extract_claim", spy_extract)

    res = engine.ingest(
        content="Server B migrated to Python 3.12 in prod.",
        entity="server_b",
        attribute="python_version",
        value="3.12",
        context_scope=None,
        provenance=SourceProvenance(
            source_id="ci_cd",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    assert len(calls) == 1
    assert res.primary_node.entity == "server_b"
    assert res.primary_node.attribute == "python_version"
    assert res.primary_node.value == "3.12"
    assert res.primary_node.context_scope == {"env": "prod"}


def test_ingest_missing_or_empty_structured_field_still_invokes_extract_claim(
    engine: MemoryEngine, monkeypatch
):
    """If any of entity/attribute/value is missing or empty, extract_claim fills the gap."""
    calls: list[str] = []
    original_extract = engine.llm.extract_claim

    def spy_extract(text: str):
        calls.append(text)
        return original_extract(text)

    monkeypatch.setattr(engine.llm, "extract_claim", spy_extract)
    prov = SourceProvenance(
        source_id="ci_cd",
        source_type=SourceAuthority.VERIFIED_SYSTEM,
        verified=True,
    )

    # Missing value (None) with explicit context_scope -> still extracts value, preserves scope
    r_missing = engine.ingest(
        content="Server C uses Python 3.11 in prod.",
        entity="server_c",
        attribute="python_version",
        value=None,
        context_scope={"env": "staging"},
        provenance=prov,
    )
    assert len(calls) == 1
    assert r_missing.primary_node.value == "3.11"
    assert r_missing.primary_node.context_scope == {"env": "staging"}

    # Empty string value ("") -> preserves fallback semantics via extract_claim
    r_empty = engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="",
        context_scope={},
        provenance=prov,
    )
    assert len(calls) == 2
    assert r_empty.primary_node.value == "gold"
    assert r_empty.primary_node.context_scope == {}
