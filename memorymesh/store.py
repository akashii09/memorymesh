"""
Persistent SQLite + Graph Store for MemoryMesh.

Why SQLite + an in-memory graph view?
- SQLite is built into Python, requires zero external DB setup, and persists everything safely.
- Graph traversal (like finding downstream dependencies or conflict chains) is fast and simple
  to explain during technical evaluations.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
import sqlite3
from contextlib import contextmanager
from typing import Optional

from memorymesh.models import (
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryStatus,
    SourceProvenance,
    utc_now,
)


def _to_iso(dt: Optional[datetime]) -> Optional[str]:
    """Serialize a datetime to an ISO-8601 UTC string."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _from_iso(value: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 string back into a timezone-aware UTC datetime."""
    if value is None:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class MemoryGraphStore:
    """
    Stores MemoryNodes, MemoryEdges, and an immutable Audit Log in SQLite.
    Supports temporal ("time-travel") queries, RBAC permission filtering,
    context matching, and dependency cascade traversal.
    """

    def __init__(self, db_path: str = "memorymesh.db") -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._in_transaction = False
        self._init_tables()

    def _init_tables(self) -> None:
        """Create SQLite tables if they do not exist yet."""
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_nodes (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                entity TEXT NOT NULL,
                attribute TEXT NOT NULL,
                value TEXT NOT NULL,
                context_scope TEXT NOT NULL,
                allowed_roles TEXT NOT NULL,
                valid_from TEXT NOT NULL,
                valid_to TEXT,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                corroboration_count INTEGER NOT NULL,
                provenance TEXT NOT NULL,
                decision_reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_entity_attr
                ON memory_nodes (entity, attribute);

            CREATE INDEX IF NOT EXISTS idx_status
                ON memory_nodes (status);

            CREATE TABLE IF NOT EXISTS memory_edges (
                id TEXT PRIMARY KEY,
                source_node_id TEXT NOT NULL,
                target_node_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_edge_target
                ON memory_edges (target_node_id, edge_type);

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                node_id TEXT,
                detail TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def _commit_if_needed(self) -> None:
        """Commit only when no larger transaction is in progress."""
        if not self._in_transaction:
            self._conn.commit()

    @contextmanager
    def transaction(self):
        """Group multiple store operations into one atomic transaction."""
        if self._in_transaction:
            raise RuntimeError("Nested transactions are not supported.")

        self._conn.execute("BEGIN IMMEDIATE")
        self._in_transaction = True

        try:
            yield
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        finally:
            self._in_transaction = False

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def clear(self) -> None:
        """Delete all nodes, edges, and audit records (useful for tests & demo resets)."""
        cur = self._conn.cursor()
        cur.executescript(
            """
            DELETE FROM memory_edges;
            DELETE FROM memory_nodes;
            DELETE FROM audit_log;
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Node CRUD
    # ------------------------------------------------------------------
    def _row_to_node(self, row: sqlite3.Row) -> MemoryNode:
        """Convert a SQLite row back into a validated MemoryNode."""
        return MemoryNode(
            id=row["id"],
            content=row["content"],
            entity=row["entity"],
            attribute=row["attribute"],
            value=row["value"],
            context_scope=json.loads(row["context_scope"]),
            allowed_roles=json.loads(row["allowed_roles"]),
            valid_from=_from_iso(row["valid_from"]),  # type: ignore[arg-type]
            valid_to=_from_iso(row["valid_to"]),
            status=MemoryStatus(row["status"]),
            confidence=row["confidence"],
            corroboration_count=row["corroboration_count"],
            provenance=SourceProvenance.model_validate_json(row["provenance"]),
            decision_reason=row["decision_reason"],
            created_at=_from_iso(row["created_at"]),  # type: ignore[arg-type]
            updated_at=_from_iso(row["updated_at"]),  # type: ignore[arg-type]
        )

    def add_node(self, node: MemoryNode) -> MemoryNode:
        """Insert a new MemoryNode into the graph store."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO memory_nodes (
                id, content, entity, attribute, value,
                context_scope, allowed_roles, valid_from, valid_to,
                status, confidence, corroboration_count, provenance,
                decision_reason, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node.id,
                node.content,
                node.entity,
                node.attribute,
                node.value,
                json.dumps(node.context_scope, sort_keys=True),
                json.dumps(node.allowed_roles),
                _to_iso(node.valid_from),
                _to_iso(node.valid_to),
                node.status.value,
                node.confidence,
                node.corroboration_count,
                node.provenance.model_dump_json(),
                node.decision_reason,
                _to_iso(node.created_at),
                _to_iso(node.updated_at),
            ),
        )
        self._commit_if_needed()
        self.log_audit("ADD_NODE", node.id, f"Added {node.entity}.{node.attribute}={node.value} ({node.status.value})")
        return node

    def update_node(self, node: MemoryNode) -> MemoryNode:
        """Persist updates to an existing MemoryNode (status, valid_to, confidence, etc.)."""
        node.updated_at = utc_now()
        cur = self._conn.cursor()
        cur.execute(
            """
            UPDATE memory_nodes SET
                content = ?,
                entity = ?,
                attribute = ?,
                value = ?,
                context_scope = ?,
                allowed_roles = ?,
                valid_from = ?,
                valid_to = ?,
                status = ?,
                confidence = ?,
                corroboration_count = ?,
                provenance = ?,
                decision_reason = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                node.content,
                node.entity,
                node.attribute,
                node.value,
                json.dumps(node.context_scope, sort_keys=True),
                json.dumps(node.allowed_roles),
                _to_iso(node.valid_from),
                _to_iso(node.valid_to),
                node.status.value,
                node.confidence,
                node.corroboration_count,
                node.provenance.model_dump_json(),
                node.decision_reason,
                _to_iso(node.updated_at),
                node.id,
            ),
        )
        self._commit_if_needed()
        self.log_audit("UPDATE_NODE", node.id, f"Updated status={node.status.value}, valid_to={_to_iso(node.valid_to)}")
        return node

    def get_node(self, node_id: str) -> Optional[MemoryNode]:
        """Fetch a single MemoryNode by ID."""
        row = self._conn.execute(
            "SELECT * FROM memory_nodes WHERE id = ?", (node_id,)
        ).fetchone()
        return self._row_to_node(row) if row else None

    def get_all_nodes(self) -> list[MemoryNode]:
        """Return every node in the store ordered chronologically."""
        rows = self._conn.execute(
            "SELECT * FROM memory_nodes ORDER BY valid_from ASC, created_at ASC"
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def find_by_entity_attribute(self, entity: str, attribute: str) -> list[MemoryNode]:
        """Find all nodes matching a normalized (entity, attribute) pair."""
        rows = self._conn.execute(
            """
            SELECT * FROM memory_nodes
            WHERE lower(entity) = lower(?) AND lower(attribute) = lower(?)
            ORDER BY valid_from DESC
            """,
            (entity, attribute),
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    # ------------------------------------------------------------------
    # Edge CRUD & Graph Traversal
    # ------------------------------------------------------------------
    def _row_to_edge(self, row: sqlite3.Row) -> MemoryEdge:
        """Convert a SQLite row into a MemoryEdge."""
        return MemoryEdge(
            id=row["id"],
            source_node_id=row["source_node_id"],
            target_node_id=row["target_node_id"],
            edge_type=EdgeType(row["edge_type"]),
            reason=row["reason"],
            created_at=_from_iso(row["created_at"]),  # type: ignore[arg-type]
        )

    def add_edge(self, edge: MemoryEdge) -> MemoryEdge:
        """Create a directed typed edge between two nodes."""
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO memory_edges (id, source_node_id, target_node_id, edge_type, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                edge.id,
                edge.source_node_id,
                edge.target_node_id,
                edge.edge_type.value,
                edge.reason,
                _to_iso(edge.created_at),
            ),
        )
        self._commit_if_needed()
        self.log_audit(
            "ADD_EDGE",
            edge.source_node_id,
            f"{edge.source_node_id} -[{edge.edge_type.value}]-> {edge.target_node_id}: {edge.reason}",
        )
        return edge

    def get_all_edges(self) -> list[MemoryEdge]:
        """Return every edge in the memory graph."""
        rows = self._conn.execute(
            "SELECT * FROM memory_edges ORDER BY created_at ASC"
        ).fetchall()
        return [self._row_to_edge(r) for r in rows]

    def get_edges_for_node(self, node_id: str) -> list[MemoryEdge]:
        """Return all incoming and outgoing edges connected to `node_id`."""
        rows = self._conn.execute(
            """
            SELECT * FROM memory_edges
            WHERE source_node_id = ? OR target_node_id = ?
            ORDER BY created_at ASC
            """,
            (node_id, node_id),
        ).fetchall()
        return [self._row_to_edge(r) for r in rows]

    def get_dependents(self, upstream_node_id: str) -> list[MemoryNode]:
        """
        Traverse DEPENDS_ON edges using Breadth-First Search (BFS).

        Edge direction convention:
            child_node --[DEPENDS_ON]--> parent_node
        So if `parent_node` changes, we find every `child_node` (and grandchild!)
        pointing to it so we can flag downstream cascade alerts.
        """
        visited: set[str] = {upstream_node_id}
        queue: deque[str] = deque([upstream_node_id])
        dependents: list[MemoryNode] = []

        while queue:
            current_id = queue.popleft()
            rows = self._conn.execute(
                """
                SELECT source_node_id FROM memory_edges
                WHERE target_node_id = ? AND edge_type = ?
                """,
                (current_id, EdgeType.DEPENDS_ON.value),
            ).fetchall()

            for row in rows:
                child_id = row["source_node_id"]
                if child_id not in visited:
                    visited.add(child_id)
                    child_node = self.get_node(child_id)
                    if child_node is not None:
                        dependents.append(child_node)
                    queue.append(child_id)

        return dependents

    def to_networkx(self):
        """
        Export the current graph as a NetworkX DiGraph (if networkx is installed).
        Helpful for graph analytics and visualization exports.
        """
        import networkx as nx  # Local import so core store works even without networkx

        graph = nx.DiGraph()
        for node in self.get_all_nodes():
            graph.add_node(
                node.id,
                label=f"{node.entity}.{node.attribute}={node.value}",
                status=node.status.value,
                confidence=node.confidence,
            )
        for edge in self.get_all_edges():
            graph.add_edge(
                edge.source_node_id,
                edge.target_node_id,
                edge_type=edge.edge_type.value,
                reason=edge.reason,
            )
        return graph

    # ------------------------------------------------------------------
    # Temporal, Context & Permission-Aware Queries
    # ------------------------------------------------------------------
    def query_nodes(
        self,
        as_of: Optional[datetime] = None,
        caller_role: str = "all",
        context_filter: Optional[dict[str, str]] = None,
        include_inactive: bool = False,
    ) -> list[MemoryNode]:
        """
        Query nodes with three built-in safety filters:
        1. Access Control (RBAC): Only return nodes visible to `caller_role`.
        2. Temporal Validity: Check whether the node was valid at `as_of` (defaults to now).
        3. Context Matching: If `context_filter` is given, match scope tags cleanly.
        """
        target_time = as_of or utc_now()
        results: list[MemoryNode] = []

        for node in self.get_all_nodes():
            # 1. Permission gate
            if not node.is_accessible_to(caller_role):
                continue

            # 2. Temporal / status gate
            if not include_inactive:
                # When doing historical time-travel (`as_of` in the past), a node that is
                # currently `historical` WAS active during [valid_from, valid_to)!
                if node.status in (MemoryStatus.REJECTED, MemoryStatus.CONTESTED):
                    continue
                if target_time < node.valid_from:
                    continue
                if node.valid_to is not None and target_time >= node.valid_to:
                    continue

            # 3. Context scope gate (if node specifies a scope key, it must match filter)
            if context_filter is not None and node.context_scope:
                mismatch = any(
                    key in context_filter and context_filter[key] != val
                    for key, val in node.context_scope.items()
                )
                if mismatch:
                    continue

            results.append(node)

        return results

    # ------------------------------------------------------------------
    # Audit Log & Graph Stats
    # ------------------------------------------------------------------
    def log_audit(self, action: str, node_id: Optional[str], detail: str) -> None:
        """Record an immutable audit entry for compliance and explainability."""
        self._conn.execute(
            "INSERT INTO audit_log (timestamp, action, node_id, detail) VALUES (?, ?, ?, ?)",
            (_to_iso(utc_now()), action, node_id, detail),
        )
        self._commit_if_needed()

    def get_audit_log(self, limit: int = 100) -> list[dict]:
        """Fetch recent audit entries newest-first."""
        rows = self._conn.execute(
            "SELECT timestamp, action, node_id, detail FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        """Return a summary of node statuses and edge counts."""
        nodes = self.get_all_nodes()
        edges = self.get_all_edges()
        by_status: dict[str, int] = {status.value: 0 for status in MemoryStatus}
        for node in nodes:
            by_status[node.status.value] = by_status.get(node.status.value, 0) + 1

        return {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "by_status": by_status,
        }
