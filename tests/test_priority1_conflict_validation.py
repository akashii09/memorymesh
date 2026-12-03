"""Priority 1 regression and validation tests for conflict resolution, timelines, duplicates, and RBAC."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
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
    store = MemoryGraphStore(db_path=str(tmp_path / "priority1.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    reviewers = {
        "admin_1": "admin",
        "auditor_1": "compliance_auditor",
        "reviewer_1": "reviewer",
        "support_1": "support_agent",
    }
    engine = MemoryEngine(store=store, llm_adapter=llm, authorized_reviewers=reviewers)
    retriever = MemoryRetriever(store=store, llm_adapter=llm)
    yield store, engine, retriever
    store.close()


def test_newer_authoritative_supersedes_and_historical_query_returns_previous_value(env):
    """(1 & 5) Newer strictly higher-authority claim supersedes older; historical as_of recovers older value."""
    store, engine, retriever = env
    t1 = datetime(2026, 9, 1, 9, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t_hist = datetime(2026, 9, 15, 9, 0, tzinfo=timezone.utc)

    old_res = engine.ingest(
        content="Checkout Service uses Python 3.10.",
        entity="checkout_service",
        attribute="python_version",
        value="3.10",
        valid_from=t1,
        provenance=SourceProvenance(
            source_id="ops_runbook",
            source_type=SourceAuthority.DOCUMENTATION,
        ),
    )
    assert old_res.action == ResolutionAction.ADD_NEW

    new_res = engine.ingest(
        content="Checkout Service upgraded to Python 3.12.",
        entity="checkout_service",
        attribute="python_version",
        value="3.12",
        valid_from=t2,
        provenance=SourceProvenance(
            source_id="deploy_pipeline",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    assert new_res.action == ResolutionAction.SUPERSEDE
    assert new_res.primary_node.status == MemoryStatus.ACTIVE

    old_db = store.get_node(old_res.primary_node.id)
    assert old_db is not None
    assert old_db.status == MemoryStatus.HISTORICAL
    assert old_db.valid_to == t2

    # Current query returns 3.12
    current_q = retriever.retrieve("What Python version does Checkout Service use?", caller_role="all")
    assert [m.node.value for m in current_q.selected_memories] == ["3.12"]

    # Historical query recovers 3.10
    hist_q = retriever.retrieve(
        "What Python version does Checkout Service use?",
        caller_role="all",
        as_of=t_hist,
    )
    assert [m.node.value for m in hist_q.selected_memories] == ["3.10"]


def test_lower_authority_claim_rejected_and_excluded(env):
    """(2) Lower-authority contradiction is REJECTED with CONTRADICTS and never overwrites active truth."""
    _, engine, retriever = env

    auth_res = engine.ingest(
        content="Customer 505's KYC status is VERIFIED.",
        entity="customer_505",
        attribute="kyc_status",
        value="VERIFIED",
        provenance=SourceProvenance(
            source_id="kyc_gateway",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    rumor = engine.ingest(
        content="Customer 505's KYC status is REVOKED.",
        entity="customer_505",
        attribute="kyc_status",
        value="REVOKED",
        provenance=SourceProvenance(
            source_id="external_blog",
            source_type=SourceAuthority.UNVERIFIED_EXTERNAL,
            verified=False,
        ),
    )

    assert rumor.action == ResolutionAction.REJECT
    assert rumor.primary_node.status == MemoryStatus.REJECTED
    assert rumor.edges_created[0].edge_type == EdgeType.CONTRADICTS

    q = retriever.retrieve("What is Customer 505's KYC status?", caller_role="all")
    assert [m.node.id for m in q.selected_memories] == [auth_res.primary_node.id]
    assert q.selected_memories[0].node.value == "VERIFIED"
    assert any(
        e.node_id == rumor.primary_node.id and e.reason == ExclusionReason.REJECTED_LOW_AUTHORITY
        for e in q.excluded_memories
    )


def test_same_source_whitespace_variant_duplicate_is_deduplicated(env):
    """(3) Same source repeating with internal whitespace/case differences deduplicates without new nodes."""
    store, engine, _ = env

    first = engine.ingest(
        content="Billing Service uses Python 3.12.",
        entity="billing_service",
        attribute="python_version",
        value="Python 3.12",
        provenance=SourceProvenance(
            source_id="ci_bot",
            source_type=SourceAuthority.DOCUMENTATION,
        ),
    )
    dup = engine.ingest(
        content="Billing Service uses Python  3.12.",
        entity="billing_service",
        attribute="python_version",
        value="  python   3.12 ",
        provenance=SourceProvenance(
            source_id="ci_bot",
            source_type=SourceAuthority.DOCUMENTATION,
        ),
    )

    assert dup.action == ResolutionAction.MERGE
    assert dup.primary_node.id == first.primary_node.id
    assert dup.primary_node.corroboration_count == 1
    assert dup.primary_node.confidence == pytest.approx(0.75)
    assert len(store.get_all_nodes()) == 1
    assert any(a["action"] == "DEDUP_SAME_SOURCE" for a in store.get_audit_log())


def test_equal_authority_equal_confidence_marked_contested_requests_human_review(env):
    """(4) Equal-authority & equal-confidence conflict quarantines BOTH claims and requests human review."""
    store, engine, retriever = env
    t1 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)

    c1 = engine.ingest(
        content="Region EU failover mode is ACTIVE_PASSIVE.",
        entity="region_eu",
        attribute="failover_mode",
        value="ACTIVE_PASSIVE",
        valid_from=t1,
        provenance=SourceProvenance(
            source_id="sre_alice",
            source_type=SourceAuthority.AUTHENTICATED_USER,
        ),
    )
    c2 = engine.ingest(
        content="Region EU failover mode is ACTIVE_ACTIVE.",
        entity="region_eu",
        attribute="failover_mode",
        value="ACTIVE_ACTIVE",
        valid_from=t2,
        provenance=SourceProvenance(
            source_id="sre_bob",
            source_type=SourceAuthority.AUTHENTICATED_USER,
        ),
    )

    assert c1.primary_node.confidence == pytest.approx(c2.primary_node.confidence)
    assert c2.action == ResolutionAction.CONTEST
    assert "human review required" in c2.explanation.lower()

    n1 = store.get_node(c1.primary_node.id)
    n2 = store.get_node(c2.primary_node.id)
    assert n1 is not None and n1.status == MemoryStatus.CONTESTED and n1.valid_to is None
    assert n2 is not None and n2.status == MemoryStatus.CONTESTED and n2.valid_to is None
    assert "human review required" in (n1.decision_reason or "").lower()
    assert "human review required" in (n2.decision_reason or "").lower()

    # Neither claim is returned as active truth; Conflict Alert requests reviewer action
    q = retriever.retrieve("What is Region EU failover mode?", caller_role="all")
    assert q.selected_memories == []
    assert any("Conflict Alert" in w for w in q.warnings)
    assert len(store.get_contested_groups(caller_role="all")) == 1


def test_human_resolution_preserves_timeline_both_when_newer_and_older_wins(tmp_path):
    """(5 & 7) Time-travel stays accurate after human resolution whether older or newer claim wins."""
    t1 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 15, 9, 0, tzinfo=timezone.utc)
    t_before_t2 = datetime(2026, 10, 10, 9, 0, tzinfo=timezone.utc)
    t_between_t2_and_now = datetime(2026, 10, 20, 9, 0, tzinfo=timezone.utc)

    # Case A: Newer claim wins
    store_a = MemoryGraphStore(db_path=str(tmp_path / "case_newer.db"))
    eng_a = MemoryEngine(
        store=store_a,
        llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")),
        authorized_reviewers={"auditor_1": "compliance_auditor"},
    )
    ret_a = MemoryRetriever(store=store_a, llm_adapter=eng_a.llm)
    old_a = eng_a.ingest(
        content="Rate limit is 100 rpm.",
        entity="api_gw",
        attribute="rate_limit",
        value="100 rpm",
        valid_from=t1,
        provenance=SourceProvenance(source_id="ops_1", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    new_a = eng_a.ingest(
        content="Rate limit is 250 rpm.",
        entity="api_gw",
        attribute="rate_limit",
        value="250 rpm",
        valid_from=t2,
        provenance=SourceProvenance(source_id="ops_2", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    summary_a = eng_a.resolve_contested_detailed(new_a.id, reviewer_id="auditor_1")
    assert summary_a.loser_nodes[0].valid_to == t2
    assert [m.node.value for m in ret_a.retrieve("What is API GW rate limit?", as_of=t_before_t2).selected_memories] == ["100 rpm"]
    assert [m.node.value for m in ret_a.retrieve("What is API GW rate limit?", as_of=t_between_t2_and_now).selected_memories] == ["250 rpm"]
    store_a.close()

    # Case B: Older claim wins (newer claim was wrong -> zero active interval, never leaks at t_between_t2_and_now)
    store_b = MemoryGraphStore(db_path=str(tmp_path / "case_older.db"))
    eng_b = MemoryEngine(
        store=store_b,
        llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")),
        authorized_reviewers={"auditor_1": "compliance_auditor"},
    )
    ret_b = MemoryRetriever(store=store_b, llm_adapter=eng_b.llm)
    old_b = eng_b.ingest(
        content="Rate limit is 100 rpm.",
        entity="api_gw",
        attribute="rate_limit",
        value="100 rpm",
        valid_from=t1,
        provenance=SourceProvenance(source_id="ops_1", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    new_b = eng_b.ingest(
        content="Rate limit is 999 rpm.",
        entity="api_gw",
        attribute="rate_limit",
        value="999 rpm",
        valid_from=t2,
        provenance=SourceProvenance(source_id="ops_2", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    summary_b = eng_b.resolve_contested_detailed(old_b.id, reviewer_id="auditor_1")
    loser_b = store_b.get_node(new_b.id)
    assert loser_b is not None
    assert loser_b.status == MemoryStatus.HISTORICAL
    assert loser_b.valid_to == t2
    assert summary_b.winner_node.id == old_b.id
    assert [m.node.value for m in ret_b.retrieve("What is API GW rate limit?", as_of=t_before_t2).selected_memories] == ["100 rpm"]
    assert [m.node.value for m in ret_b.retrieve("What is API GW rate limit?", as_of=t_between_t2_and_now).selected_memories] == ["100 rpm"]
    store_b.close()


def test_three_way_conflict_resolution_treats_agreeing_claim_as_corroboration(env):
    """3-way conflict marks agreeing sibling HISTORICAL via CORROBORATES without falsely flagging its dependents."""
    store, engine, _ = env
    t1 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 2, 9, 0, tzinfo=timezone.utc)
    t3 = datetime(2026, 10, 3, 9, 0, tzinfo=timezone.utc)

    gold = engine.ingest(
        content="Ledger mode is MANUAL.",
        entity="ledger_svc",
        attribute="mode",
        value="MANUAL",
        valid_from=t1,
        provenance=SourceProvenance(source_id="alice", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    silver_1 = engine.ingest(
        content="Ledger mode is AUTO.",
        entity="ledger_svc",
        attribute="mode",
        value="AUTO",
        valid_from=t2,
        provenance=SourceProvenance(source_id="bob", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    silver_2 = engine.ingest(
        content="Ledger mode is AUTO.",
        entity="ledger_svc",
        attribute="mode",
        value="AUTO",
        valid_from=t3,
        provenance=SourceProvenance(source_id="carol", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    dep_on_gold = engine.ingest(
        content="Manual ledger audit job depends on MANUAL mode.",
        entity="audit_job",
        attribute="trigger",
        value="manual_trigger",
        valid_from=t3,
        depends_on_ids=[gold.id],
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    dep_on_silver2 = engine.ingest(
        content="Auto ledger sync job depends on AUTO mode.",
        entity="sync_job",
        attribute="trigger",
        value="auto_trigger",
        valid_from=t3,
        depends_on_ids=[silver_2.id],
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    summary = engine.resolve_contested_detailed(silver_1.id, reviewer_id="auditor_1")
    assert summary.winner_node.id == silver_1.id
    assert summary.winner_node.status == MemoryStatus.ACTIVE
    assert summary.winner_node.corroboration_count == 2
    assert set(summary.winner_node.provenance.corroborating_sources) == {"bob", "carol"}

    edges_by_target = {(e.target_node_id, e.edge_type) for e in summary.edges_created}
    assert (gold.id, EdgeType.SUPERSEDES) in edges_by_target
    assert (silver_2.id, EdgeType.CORROBORATES) in edges_by_target

    assert store.get_node(gold.id).status == MemoryStatus.HISTORICAL
    assert store.get_node(silver_2.id).status == MemoryStatus.HISTORICAL
    # Only the contradicting loser's dependent gets flagged NEEDS_REVIEW
    assert store.get_node(dep_on_gold.id).status == MemoryStatus.NEEDS_REVIEW
    assert store.get_node(dep_on_silver2.id).status == MemoryStatus.ACTIVE


def test_engine_direct_depends_on_rbac_and_api_restricted_isolation(tmp_path):
    """(6) Unauthorized callers cannot link restricted dependencies in engine or see restricted conflicts in API."""
    db_file = tmp_path / "p1_rbac.db"
    store = MemoryGraphStore(db_path=str(db_file))
    engine = MemoryEngine(
        store=store,
        llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")),
        authorized_reviewers={"admin_1": "admin", "auditor_1": "compliance_auditor"},
    )
    restricted = engine.ingest(
        content="Vault rotation window is 02:00 UTC.",
        entity="vault",
        attribute="rotation_window",
        value="02:00 UTC",
        allowed_roles=["security_admin"],
        provenance=SourceProvenance(
            source_id="sec_ops",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
        caller_role="admin",
    ).primary_node

    with pytest.raises(PermissionError, match="restricted dependency"):
        engine.ingest(
            content="Worker schedule depends on vault rotation.",
            entity="worker",
            attribute="schedule",
            value="02:15 UTC",
            depends_on_ids=[restricted.id],
            provenance=SourceProvenance(
                source_id="support_chat",
                source_type=SourceAuthority.CHAT_CLAIM,
            ),
            caller_role="support_agent",
        )

    with pytest.raises(ValueError, match="Unknown dependency node_id"):
        engine.ingest(
            content="Worker schedule orphan test.",
            entity="worker",
            attribute="schedule",
            value="03:00 UTC",
            depends_on_ids=["mem_missing"],
            provenance=SourceProvenance(
                source_id="ops_admin",
                source_type=SourceAuthority.VERIFIED_SYSTEM,
                verified=True,
            ),
            caller_role="admin",
        )
    store.close()

    # Verify restricted conflict stays completely invisible to unauthorized caller via API
    client = TestClient(create_app(db_path=str(db_file)))
    r_conflict = client.post(
        "/ingest",
        json={
            "content": "Vault rotation window is 03:00 UTC.",
            "entity": "vault",
            "attribute": "rotation_window",
            "value": "03:00 UTC",
            "source_id": "sec_ops_2",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    )
    assert r_conflict.status_code == 200
    assert r_conflict.json()["action"] == "contest"

    q_support = client.post(
        "/query",
        json={"question": "What is the Vault rotation window?", "caller_role": "support_agent"},
    ).json()
    assert q_support["selected_memories"] == []
    assert not any("02:00" in w or "03:00" in w for w in q_support["warnings"])
    assert client.get("/conflicts", params={"caller_role": "support_agent"}).json()["count"] == 0
