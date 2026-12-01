import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import EdgeType, MemoryStatus, SourceAuthority, SourceProvenance
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def temp_engine(tmp_path):
    """Create an isolated MemoryEngine in local mode for transaction rollback tests."""
    store = MemoryGraphStore(db_path=str(tmp_path / "tx_engine.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=llm)
    yield engine
    store.close()


def test_transaction_rolls_back_on_error():
    store = MemoryGraphStore(":memory:")

    try:
        with pytest.raises(RuntimeError):
            with store.transaction():
                store._conn.execute(
                    """
                    INSERT INTO audit_log
                    (timestamp, action, node_id, detail)
                    VALUES (?, ?, ?, ?)
                    """,
                    ("2026-12-01T00:00:00+00:00", "TEST", None, "Rollback test"),
                )

                raise RuntimeError("Simulated failure")

        records = store.get_audit_log()

        assert records == []

    finally:
        store.close()


def test_ingest_supersede_rolls_back_atomically_on_midway_failure(temp_engine: MemoryEngine, monkeypatch):
    """If SUPERSEDE fails after inserting the new node and closing old history, everything rolls back."""
    old_py = temp_engine.ingest(
        content="Server A uses Python 3.10.",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    dep = temp_engine.ingest(
        content="Auth service Dockerfile targets Server A Python 3.10.",
        entity="auth_service",
        attribute="deploy_target",
        value="python_3_10",
        depends_on_ids=[old_py.id],
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    audit_count_before = len(temp_engine.store.get_audit_log())

    def failing_add_edge(_edge):
        raise RuntimeError("Simulated DB failure while creating SUPERSEDES edge")

    monkeypatch.setattr(temp_engine.store, "add_edge", failing_add_edge)

    with pytest.raises(RuntimeError, match="Simulated DB failure"):
        temp_engine.ingest(
            content="Server A migrated to Python 3.12.",
            provenance=SourceProvenance(
                source_id="ci_cd",
                source_type=SourceAuthority.VERIFIED_SYSTEM,
                verified=True,
            ),
        )

    assert len(temp_engine.store.get_all_nodes()) == 2
    reloaded_old = temp_engine.store.get_node(old_py.id)
    reloaded_dep = temp_engine.store.get_node(dep.id)
    assert reloaded_old is not None and reloaded_old.status == MemoryStatus.ACTIVE
    assert reloaded_old.valid_to is None
    assert reloaded_dep is not None and reloaded_dep.status == MemoryStatus.ACTIVE
    assert [e for e in temp_engine.store.get_all_edges() if e.edge_type == EdgeType.SUPERSEDES] == []
    assert len(temp_engine.store.get_audit_log()) == audit_count_before


def test_ingest_contest_rolls_back_atomically_on_midway_failure(temp_engine: MemoryEngine, monkeypatch):
    """If CONTEST fails midway, neither node becomes CONTESTED and no CONTRADICTS edge persists."""
    first = temp_engine.ingest(
        content="Customer 101 tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="agent_alice", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    audit_count_before = len(temp_engine.store.get_audit_log())

    def failing_add_edge(_edge):
        raise RuntimeError("Simulated DB failure while creating CONTRADICTS edge")

    monkeypatch.setattr(temp_engine.store, "add_edge", failing_add_edge)

    with pytest.raises(RuntimeError, match="Simulated DB failure"):
        temp_engine.ingest(
            content="Customer 101 tier is silver.",
            entity="customer_101",
            attribute="tier",
            value="silver",
            provenance=SourceProvenance(source_id="agent_bob", source_type=SourceAuthority.CHAT_CLAIM),
        )

    assert len(temp_engine.store.get_all_nodes()) == 1
    reloaded_first = temp_engine.store.get_node(first.id)
    assert reloaded_first is not None and reloaded_first.status == MemoryStatus.ACTIVE
    assert [e for e in temp_engine.store.get_all_edges() if e.edge_type == EdgeType.CONTRADICTS] == []
    assert len(temp_engine.store.get_audit_log()) == audit_count_before


def test_ingest_dependency_link_failure_rolls_back_new_node(temp_engine: MemoryEngine, monkeypatch):
    """If adding a DEPENDS_ON edge fails, the newly created node is also rolled back."""
    parent = temp_engine.ingest(
        content="Server A uses Python 3.10.",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    audit_count_before = len(temp_engine.store.get_audit_log())

    def failing_add_edge(_edge):
        raise RuntimeError("Simulated dependency edge failure")

    monkeypatch.setattr(temp_engine.store, "add_edge", failing_add_edge)

    with pytest.raises(RuntimeError, match="Simulated dependency edge failure"):
        temp_engine.ingest(
            content="Auth service relies on Server A Python.",
            entity="auth_service",
            attribute="runtime",
            value="python_3_10",
            depends_on_ids=[parent.id],
            provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
        )

    assert [n.id for n in temp_engine.store.get_all_nodes()] == [parent.id]
    assert temp_engine.store.get_all_edges() == []
    assert len(temp_engine.store.get_audit_log()) == audit_count_before


def test_ingest_participates_in_outer_transaction_and_rolls_back_together(temp_engine: MemoryEngine):
    """Calling ingest() inside an outer store.transaction() does not fail as nested and rolls back cleanly."""
    with pytest.raises(RuntimeError, match="Batch abort"):
        with temp_engine.store.transaction():
            temp_engine.ingest(
                content="Server A uses Python 3.10.",
                provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
            )
            temp_engine.ingest(
                content="Server B uses Python 3.12.",
                provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
            )
            raise RuntimeError("Batch abort")

    assert temp_engine.store.get_all_nodes() == []
    assert temp_engine.store.get_audit_log() == []
