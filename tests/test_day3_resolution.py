"""
Day 3 Unit Tests for Human-in-the-Loop Conflict Resolution (`resolve_contested`).

Verifies all 10 required behaviors:
1. Successful resolution by an authorized reviewer (without faking provenance.verified).
2. Unknown reviewer rejection + persistent audit entry.
3. Unauthorized role rejection + persistent audit entry.
4. Non-existent winner rejection.
5. Winner not in CONTESTED status rejection.
6. No competing contested memory rejection.
7. Different context scopes remain completely untouched.
8. Correct SUPERSEDES edge direction (winner -> loser).
9. Dependency cascade marks dependents of historical losers as NEEDS_REVIEW.
10. Atomic transaction rollback when an error happens midway.
"""

import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    MemoryNode,
    MemoryStatus,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def auth_engine(tmp_path):
    """Create a MemoryEngine with server-side authorized and unauthorized reviewer roles."""
    store = MemoryGraphStore(db_path=str(tmp_path / "day3_resolution.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    reviewers = {
        "reviewer_001": "admin",
        "reviewer_002": "compliance_auditor",
        "reviewer_003": "reviewer",
        "support_001": "support_agent",  # Known user, but NOT allowed to resolve conflicts
    }
    eng = MemoryEngine(store=store, llm_adapter=llm, authorized_reviewers=reviewers)
    yield eng
    store.close()


def _create_contested_pair(
    engine: MemoryEngine,
    entity: str = "customer_101",
    attribute: str = "tier",
    val_a: str = "gold",
    val_b: str = "silver",
    context_scope: dict[str, str] | None = None,
):
    """Helper to ingest two equal-authority conflicting memories so both are CONTESTED."""
    r1 = engine.ingest(
        content=f"{entity} {attribute} is {val_a}.",
        entity=entity,
        attribute=attribute,
        value=val_a,
        context_scope=context_scope or {},
        provenance=SourceProvenance(
            source_id="agent_alice",
            source_type=SourceAuthority.CHAT_CLAIM,
            verified=False,
        ),
    )
    r2 = engine.ingest(
        content=f"{entity} {attribute} is {val_b}.",
        entity=entity,
        attribute=attribute,
        value=val_b,
        context_scope=context_scope or {},
        provenance=SourceProvenance(
            source_id="agent_bob",
            source_type=SourceAuthority.CHAT_CLAIM,
            verified=False,
        ),
    )
    return r1.primary_node, r2.primary_node


def test_successful_resolution_by_authorized_reviewer(auth_engine: MemoryEngine):
    """Authorized reviewer promotes winner to ACTIVE, marks loser HISTORICAL, and logs audit."""
    node_a, node_b = _create_contested_pair(auth_engine)

    resolved = auth_engine.resolve_contested(node_b.id, reviewer_id="reviewer_002")

    assert resolved.id == node_b.id
    assert resolved.status == MemoryStatus.ACTIVE
    # Must NOT flip provenance.verified=True just because a reviewer picked it
    assert resolved.provenance.verified is False

    winner_db = auth_engine.store.get_node(node_b.id)
    loser_db = auth_engine.store.get_node(node_a.id)
    assert winner_db is not None and winner_db.status == MemoryStatus.ACTIVE
    assert winner_db.provenance.verified is False
    assert loser_db is not None and loser_db.status == MemoryStatus.HISTORICAL
    assert loser_db.valid_to is not None

    # Active query now returns only the chosen winner
    active = auth_engine.store.query_nodes()
    assert [n.id for n in active] == [node_b.id]

    # Audit log captures reviewer, winner, and loser IDs
    resolve_audits = [a for a in auth_engine.store.get_audit_log() if a["action"] == "RESOLVE_CONTESTED"]
    assert len(resolve_audits) == 1
    assert "reviewer_002" in resolve_audits[0]["detail"]
    assert node_b.id in resolve_audits[0]["detail"]
    assert node_a.id in resolve_audits[0]["detail"]


def test_unknown_reviewer_rejected_and_audited(auth_engine: MemoryEngine):
    """Unknown reviewer_id raises PermissionError and preserves failed audit record."""
    node_a, node_b = _create_contested_pair(auth_engine)

    with pytest.raises(PermissionError, match="Unknown reviewer"):
        auth_engine.resolve_contested(node_a.id, reviewer_id="stranger_999")

    # Both nodes must remain CONTESTED
    assert auth_engine.store.get_node(node_a.id).status == MemoryStatus.CONTESTED
    assert auth_engine.store.get_node(node_b.id).status == MemoryStatus.CONTESTED

    # Failed authorization audit entry must persist outside any rolled-back transaction
    audits = [a for a in auth_engine.store.get_audit_log() if a["action"] == "UNAUTHORIZED_RESOLVE"]
    assert len(audits) == 1
    assert "stranger_999" in audits[0]["detail"]


def test_unauthorized_role_rejected_and_audited(auth_engine: MemoryEngine):
    """Known user with disallowed role (support_agent) raises PermissionError and logs audit."""
    node_a, _ = _create_contested_pair(auth_engine)

    with pytest.raises(PermissionError, match="not authorized"):
        auth_engine.resolve_contested(node_a.id, reviewer_id="support_001")

    assert auth_engine.store.get_node(node_a.id).status == MemoryStatus.CONTESTED
    audits = [a for a in auth_engine.store.get_audit_log() if a["action"] == "FORBIDDEN_RESOLVE"]
    assert len(audits) == 1
    assert "support_001" in audits[0]["detail"]


def test_nonexistent_winner_rejected(auth_engine: MemoryEngine):
    """Supplying a non-existent winner_node_id raises ValueError."""
    with pytest.raises(ValueError, match="does not exist"):
        auth_engine.resolve_contested("mem_missing", reviewer_id="reviewer_001")


def test_winner_not_contested_rejected(auth_engine: MemoryEngine):
    """Attempting to resolve an already ACTIVE memory raises ValueError."""
    res = auth_engine.ingest(
        content="Customer 101 tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="crm", source_type=SourceAuthority.VERIFIED_SYSTEM),
    )

    with pytest.raises(ValueError, match="must be 'contested'"):
        auth_engine.resolve_contested(res.primary_node.id, reviewer_id="reviewer_001")


def test_no_competing_contested_memory_rejected(auth_engine: MemoryEngine):
    """A lone CONTESTED node with no competing CONTESTED sibling cannot be resolved."""
    lone_contested = MemoryNode(
        content="Customer 101 tier is bronze.",
        entity="customer_101",
        attribute="tier",
        value="bronze",
        status=MemoryStatus.CONTESTED,
        provenance=SourceProvenance(source_id="agent_x", source_type=SourceAuthority.CHAT_CLAIM),
    )
    auth_engine.store.add_node(lone_contested)

    with pytest.raises(ValueError, match="No competing contested memories"):
        auth_engine.resolve_contested(lone_contested.id, reviewer_id="reviewer_003")

    assert auth_engine.store.get_node(lone_contested.id).status == MemoryStatus.CONTESTED


def test_different_context_scopes_remain_untouched(auth_engine: MemoryEngine):
    """Resolving CONTESTED nodes in 'prod' must NOT touch CONTESTED nodes in 'staging'."""
    prod_a, prod_b = _create_contested_pair(
        auth_engine,
        entity="server_a",
        attribute="python_version",
        val_a="3.11",
        val_b="3.12",
        context_scope={"env": "prod"},
    )
    stg_a, stg_b = _create_contested_pair(
        auth_engine,
        entity="server_a",
        attribute="python_version",
        val_a="3.9",
        val_b="3.10",
        context_scope={"env": "staging"},
    )

    auth_engine.resolve_contested(prod_b.id, reviewer_id="reviewer_001")

    assert auth_engine.store.get_node(prod_b.id).status == MemoryStatus.ACTIVE
    assert auth_engine.store.get_node(prod_a.id).status == MemoryStatus.HISTORICAL
    # Staging nodes must remain untouched as CONTESTED
    assert auth_engine.store.get_node(stg_a.id).status == MemoryStatus.CONTESTED
    assert auth_engine.store.get_node(stg_b.id).status == MemoryStatus.CONTESTED


def test_supersedes_edge_direction_winner_to_loser(auth_engine: MemoryEngine):
    """SUPERSEDES edge must point from winner (source_node_id) -> loser (target_node_id)."""
    node_a, node_b = _create_contested_pair(auth_engine)

    auth_engine.resolve_contested(node_a.id, reviewer_id="reviewer_003")

    edges = [
        e for e in auth_engine.store.get_edges_for_node(node_a.id)
        if e.edge_type == EdgeType.SUPERSEDES
    ]
    assert len(edges) == 1
    assert edges[0].source_node_id == node_a.id
    assert edges[0].target_node_id == node_b.id


def test_dependency_cascade_marks_loser_dependents_needs_review(auth_engine: MemoryEngine):
    """Dependents of historical losing contested memories are flagged NEEDS_REVIEW."""
    node_a, node_b = _create_contested_pair(
        auth_engine,
        entity="server_a",
        attribute="python_version",
        val_a="3.10",
        val_b="3.12",
    )
    dependent_runbook = auth_engine.ingest(
        content="Legacy service relies on Server A Python 3.10.",
        entity="legacy_service",
        attribute="runtime_dependency",
        value="3.10",
        depends_on_ids=[node_a.id],
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    auth_engine.resolve_contested(node_b.id, reviewer_id="reviewer_001")

    refreshed_dep = auth_engine.store.get_node(dependent_runbook.id)
    assert refreshed_dep is not None
    assert refreshed_dep.status == MemoryStatus.NEEDS_REVIEW
    assert node_a.id in (refreshed_dep.decision_reason or "")
    assert node_b.id in (refreshed_dep.decision_reason or "")


def test_transaction_rollback_on_midway_failure(auth_engine: MemoryEngine, monkeypatch):
    """If an error occurs after updating nodes, the entire resolution rolls back atomically."""
    node_a, node_b = _create_contested_pair(auth_engine)

    # Simulate failure right when creating the SUPERSEDES edge (after winner & loser updates)
    def failing_add_edge(_edge):
        raise RuntimeError("Simulated DB error while saving SUPERSEDES edge")

    monkeypatch.setattr(auth_engine.store, "add_edge", failing_add_edge)

    with pytest.raises(RuntimeError, match="Simulated DB error"):
        auth_engine.resolve_contested(node_b.id, reviewer_id="reviewer_001")

    # Both nodes must have rolled back to CONTESTED with no valid_to set
    reloaded_a = auth_engine.store.get_node(node_a.id)
    reloaded_b = auth_engine.store.get_node(node_b.id)
    assert reloaded_a is not None and reloaded_a.status == MemoryStatus.CONTESTED
    assert reloaded_a.valid_to is None
    assert reloaded_b is not None and reloaded_b.status == MemoryStatus.CONTESTED

    # Neither SUPERSEDES edge nor RESOLVE_CONTESTED audit log should exist
    supersedes_edges = [
        e for e in auth_engine.store.get_all_edges() if e.edge_type == EdgeType.SUPERSEDES
    ]
    assert supersedes_edges == []
    resolve_audits = [
        a for a in auth_engine.store.get_audit_log() if a["action"] == "RESOLVE_CONTESTED"
    ]
    assert resolve_audits == []
