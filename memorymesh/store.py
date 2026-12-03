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
import re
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


_EDGE_AUDIT_RE = re.compile(r"^(\S+) -\[[^\]]+\]-> (\S+):")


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
        if "all" in node.allowed_roles:
            audit_detail = f"Added {node.entity}.{node.attribute}={node.value} ({node.status.value})"
        else:
            audit_detail = f"Added [REDACTED] restricted node ({node.status.value})"
        self.log_audit("ADD_NODE", node.id, audit_detail)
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
        if "all" in node.allowed_roles:
            audit_detail = f"Updated status={node.status.value}, valid_to={_to_iso(node.valid_to)}"
        else:
            audit_detail = f"Updated [REDACTED] restricted node (status={node.status.value})"
        self.log_audit("UPDATE_NODE", node.id, audit_detail)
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
        src = self.get_node(edge.source_node_id)
        tgt = self.get_node(edge.target_node_id)
        is_public_edge = (
            src is not None
            and tgt is not None
            and "all" in src.allowed_roles
            and "all" in tgt.allowed_roles
        )
        if is_public_edge:
            audit_detail = f"{edge.source_node_id} -[{edge.edge_type.value}]-> {edge.target_node_id}: {edge.reason}"
        else:
            audit_detail = f"[REDACTED] -[{edge.edge_type.value}]-> [REDACTED]: [REDACTED - restricted edge]"
        self.log_audit("ADD_EDGE", edge.source_node_id, audit_detail)
        return edge

    def _edge_is_accessible(self, edge: MemoryEdge, caller_role: str) -> bool:
        """Return True iff `caller_role` is allowed to access both endpoints of `edge`."""
        if caller_role == "admin":
            return True
        src = self.get_node(edge.source_node_id)
        tgt = self.get_node(edge.target_node_id)
        return (
            src is not None
            and tgt is not None
            and src.is_accessible_to(caller_role)
            and tgt.is_accessible_to(caller_role)
        )

    def get_all_edges(self, caller_role: str = "all") -> list[MemoryEdge]:
        """Return edges in the memory graph whose endpoints are accessible to `caller_role`."""
        rows = self._conn.execute(
            "SELECT * FROM memory_edges ORDER BY created_at ASC"
        ).fetchall()
        edges = [self._row_to_edge(r) for r in rows]
        if caller_role == "admin":
            return edges
        return [e for e in edges if self._edge_is_accessible(e, caller_role)]

    def get_edges_for_node(self, node_id: str, caller_role: str = "all") -> list[MemoryEdge]:
        """Return incoming/outgoing edges for `node_id` if both endpoints are accessible."""
        if caller_role != "admin":
            target_node = self.get_node(node_id)
            if target_node is None or not target_node.is_accessible_to(caller_role):
                return []

        rows = self._conn.execute(
            """
            SELECT * FROM memory_edges
            WHERE source_node_id = ? OR target_node_id = ?
            ORDER BY created_at ASC
            """,
            (node_id, node_id),
        ).fetchall()
        edges = [self._row_to_edge(r) for r in rows]
        if caller_role == "admin":
            return edges
        return [e for e in edges if self._edge_is_accessible(e, caller_role)]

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

    def to_networkx(self, caller_role: str = "all"):
        """
        Export the RBAC-filtered graph as a NetworkX DiGraph (if networkx is installed).
        Only nodes accessible to `caller_role` and edges whose BOTH endpoints are
        present and accessible are included.
        """
        import networkx as nx  # Local import so core store works even without networkx

        graph = nx.DiGraph()
        accessible_nodes = [
            node for node in self.get_all_nodes() if node.is_accessible_to(caller_role)
        ]
        accessible_ids = {node.id for node in accessible_nodes}

        for node in accessible_nodes:
            graph.add_node(
                node.id,
                label=f"{node.entity}.{node.attribute}={node.value}",
                status=node.status.value,
                confidence=node.confidence,
            )
        for edge in self.get_all_edges(caller_role=caller_role):
            if edge.source_node_id in accessible_ids and edge.target_node_id in accessible_ids:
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

    def _audit_row_is_accessible(self, row: sqlite3.Row, caller_role: str) -> bool:
        """Check whether `caller_role` is authorized to view an audit_log entry."""
        if caller_role == "admin":
            return True

        action = row["action"]
        node_id = row["node_id"]
        detail = row["detail"]

        if action == "ADD_EDGE":
            # Cross-node / restricted edge entries are hidden from non-admin users
            # unless both endpoints can be safely verified as accessible.
            if "[REDACTED]" in detail:
                return False
            match = _EDGE_AUDIT_RE.match(detail)
            if not match:
                return False
            src = self.get_node(match.group(1))
            tgt = self.get_node(match.group(2))
            return (
                src is not None
                and tgt is not None
                and src.is_accessible_to(caller_role)
                and tgt.is_accessible_to(caller_role)
            )

        if node_id is None:
            return "[REDACTED]" not in detail

        node = self.get_node(node_id)
        return node is not None and node.is_accessible_to(caller_role)

    def get_audit_log(self, limit: int = 100, caller_role: str = "all") -> list[dict]:
        """
        Fetch recent audit entries newest-first, enforcing RBAC BEFORE applying `limit`.
        Admins see all entries; non-admin callers only see accessible entries.
        """
        if limit <= 0:
            return []

        if caller_role == "admin":
            rows = self._conn.execute(
                "SELECT timestamp, action, node_id, detail FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

        cursor = self._conn.execute(
            "SELECT timestamp, action, node_id, detail FROM audit_log ORDER BY id DESC"
        )
        results: list[dict] = []
        for row in cursor:
            if self._audit_row_is_accessible(row, caller_role):
                results.append(dict(row))
                if len(results) >= limit:
                    break
        return results

    def get_contested_groups(self, caller_role: str = "all") -> list[dict]:
        """
        Return grouped competing CONTESTED memory nodes and their connecting edges,
        strictly filtered so every node in a returned group is accessible to `caller_role`.
        """
        grouped: dict[tuple[str, str, str], list[MemoryNode]] = {}
        for node in self.get_all_nodes():
            if node.status != MemoryStatus.CONTESTED:
                continue
            scope_key = json.dumps(node.context_scope, sort_keys=True)
            key = (node.entity.lower(), node.attribute.lower(), scope_key)
            grouped.setdefault(key, []).append(node)

        accessible_edges = self.get_all_edges(caller_role=caller_role)
        groups: list[dict] = []
        for nodes in grouped.values():
            if len(nodes) < 2:
                continue
            if not all(n.is_accessible_to(caller_role) for n in nodes):
                continue
            node_ids = {n.id for n in nodes}
            group_edges = [
                e
                for e in accessible_edges
                if e.source_node_id in node_ids and e.target_node_id in node_ids
            ]
            groups.append(
                {
                    "entity": nodes[0].entity,
                    "attribute": nodes[0].attribute,
                    "context_scope": nodes[0].context_scope,
                    "nodes": nodes,
                    "edges": group_edges,
                }
            )
        return groups

    def get_health_stats(self, caller_role: str = "all") -> dict:
        """
        Compute RBAC-filtered real-time Memory Health statistics directly from SQLite.

        Duplicate elimination counts distinct in-place merge/dedup audit events
        (`DEDUP_SAME_SOURCE`, `CONTEST_DUPLICATE_IGNORED`, `CORROBORATE_MERGE`)
        whose target `node_id` is accessible to `caller_role`, avoiding double counting
        against `UPDATE_NODE` or `corroboration_count`.
        """
        accessible_nodes = [
            node for node in self.get_all_nodes() if node.is_accessible_to(caller_role)
        ]
        accessible_ids = {node.id for node in accessible_nodes}

        by_status: dict[str, int] = {status.value: 0 for status in MemoryStatus}
        active_confidences: list[float] = []
        all_confidences: list[float] = []
        unverified_provenance = 0

        for node in accessible_nodes:
            by_status[node.status.value] = by_status.get(node.status.value, 0) + 1
            all_confidences.append(node.confidence)
            if node.status == MemoryStatus.ACTIVE:
                active_confidences.append(node.confidence)
            if not node.provenance.verified:
                unverified_provenance += 1

        total_memories = len(accessible_nodes)
        avg_confidence = (
            round(sum(all_confidences) / total_memories, 4) if total_memories > 0 else 0.0
        )
        avg_active_confidence = (
            round(sum(active_confidences) / len(active_confidences), 4)
            if active_confidences
            else 0.0
        )

        rows = self._conn.execute(
            """
            SELECT action, node_id FROM audit_log
            WHERE action IN ('DEDUP_SAME_SOURCE', 'CONTEST_DUPLICATE_IGNORED', 'CORROBORATE_MERGE')
            """
        ).fetchall()
        same_source_dedups = 0
        contest_duplicates_ignored = 0
        corroboration_merges = 0
        for row in rows:
            nid = row["node_id"]
            if nid is None or nid not in accessible_ids:
                continue
            action = row["action"]
            if action == "DEDUP_SAME_SOURCE":
                same_source_dedups += 1
            elif action == "CONTEST_DUPLICATE_IGNORED":
                contest_duplicates_ignored += 1
            elif action == "CORROBORATE_MERGE":
                corroboration_merges += 1

        duplicates_eliminated = (
            same_source_dedups + contest_duplicates_ignored + corroboration_merges
        )
        accessible_edges = self.get_all_edges(caller_role=caller_role)
        contested_groups = len(self.get_contested_groups(caller_role=caller_role))

        return {
            "caller_role": caller_role,
            "total_memories": total_memories,
            "active_memories": by_status[MemoryStatus.ACTIVE.value],
            "historical_memories": by_status[MemoryStatus.HISTORICAL.value],
            "contested_memories": by_status[MemoryStatus.CONTESTED.value],
            "rejected_memories": by_status[MemoryStatus.REJECTED.value],
            "needs_review_memories": by_status[MemoryStatus.NEEDS_REVIEW.value],
            "unverified_provenance_memories": unverified_provenance,
            "contested_groups": contested_groups,
            "average_confidence": avg_confidence,
            "average_active_confidence": avg_active_confidence,
            "duplicates_eliminated": duplicates_eliminated,
            "duplicate_breakdown": {
                "same_source_dedups": same_source_dedups,
                "contest_duplicates_ignored": contest_duplicates_ignored,
                "corroboration_merges": corroboration_merges,
            },
            "total_edges": len(accessible_edges),
            "by_status": by_status,
        }

    def stats(self) -> dict:
        """Return a summary of node statuses and edge counts."""
        nodes = self.get_all_nodes()
        edges = self.get_all_edges(caller_role="admin")
        by_status: dict[str, int] = {status.value: 0 for status in MemoryStatus}
        for node in nodes:
            by_status[node.status.value] = by_status.get(node.status.value, 0) + 1

        return {
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "by_status": by_status,
        }
