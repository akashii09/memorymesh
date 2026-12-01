import pytest

from memorymesh.store import MemoryGraphStore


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
