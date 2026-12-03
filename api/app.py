"""
FastAPI backend for MemoryMesh (Task E).

Exposes the core MemoryMesh engine, explainable retriever, RBAC-filtered graph
and audit surfaces, human-in-the-loop conflict resolution, and read-only Task D
benchmark report alongside a lightweight single-page dashboard.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import threading
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from memorymesh.config import Settings, get_settings
from memorymesh.engine import ALLOWED_RESOLVER_ROLES, MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryStatus,
    ResolutionAction,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.retriever import MemoryRetriever, RetrievalResult
from memorymesh.store import MemoryGraphStore

DEFAULT_DEMO_DB_PATH = "memorymesh_demo.db"
DEFAULT_REPORT_PATH = (
    Path(__file__).resolve().parent.parent / "benchmarks" / "reports" / "benchmark_report.json"
)
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"

DEFAULT_REVIEWERS: dict[str, str] = {
    "admin_1": "admin",
    "auditor_1": "compliance_auditor",
    "reviewer_1": "reviewer",
}


class IngestRequest(BaseModel):
    """Request payload for POST /ingest."""

    content: str = Field(..., min_length=1)
    source_id: str = Field(default="api_user", min_length=1)
    source_type: SourceAuthority = Field(default=SourceAuthority.AUTHENTICATED_USER)
    channel: str = Field(default="api", min_length=1)
    verified: bool = False
    entity: Optional[str] = None
    attribute: Optional[str] = None
    value: Optional[str] = None
    context_scope: Optional[dict[str, str]] = None
    allowed_roles: Optional[list[str]] = None
    valid_from: Optional[datetime] = None
    depends_on_ids: list[str] = Field(default_factory=list)
    is_modification: bool = False
    caller_role: str = Field(default="all", min_length=1)
    parse_nl: bool = False
    reference_time: Optional[datetime] = None

    @field_validator("content", "source_id", "channel", "caller_role")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class IngestResponse(BaseModel):
    """RBAC-filtered response returned by POST /ingest."""

    action: ResolutionAction
    primary_node: dict[str, Any]
    affected_nodes: list[MemoryNode] = Field(default_factory=list)
    edges_created: list[MemoryEdge] = Field(default_factory=list)
    cascade_alerts: list[str] = Field(default_factory=list)
    explanation: str


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(..., min_length=1)
    caller_role: str = Field(default="all", min_length=1)
    as_of: Optional[datetime] = None
    context_filter: Optional[dict[str, str]] = None
    k: int = Field(default=5, ge=1, le=20)
    auto_parse_nl: bool = False
    reference_time: Optional[datetime] = None

    @field_validator("question", "caller_role")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ResolveRequest(BaseModel):
    """Request payload for POST /resolve."""

    winner_node_id: str = Field(..., min_length=1)
    reviewer_id: str = Field(..., min_length=1)

    @field_validator("winner_node_id", "reviewer_id")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class ResolveResponse(BaseModel):
    """Response returned by POST /resolve."""

    status: str = "resolved"
    winner_node: MemoryNode
    loser_nodes: list[MemoryNode] = Field(default_factory=list)
    edges_created: list[MemoryEdge] = Field(default_factory=list)
    cascade_alerts: list[str] = Field(default_factory=list)
    explanation: str = ""


class ConflictClaimItem(BaseModel):
    """Single competing CONTESTED claim exposed within an authorized conflict group."""

    node_id: str
    content: str
    value: str
    status: str
    source_id: str
    source_type: str
    authority_weight: float
    verified: bool
    confidence: float
    valid_from: datetime
    allowed_roles: list[str]
    decision_reason: Optional[str] = None


class ConflictGroupResponse(BaseModel):
    """Grouped competing CONTESTED memories sharing (entity, attribute, context_scope)."""

    conflict_key: str
    entity: str
    attribute: str
    context_scope: dict[str, str] = Field(default_factory=dict)
    claim_count: int
    resolvable_by_role: bool
    claims: list[ConflictClaimItem]
    edges: list[MemoryEdge] = Field(default_factory=list)


class ConflictsResponse(BaseModel):
    """RBAC-filtered active conflict groups returned by GET /conflicts."""

    caller_role: str
    count: int
    conflicts: list[ConflictGroupResponse] = Field(default_factory=list)


class DuplicateBreakdown(BaseModel):
    """Breakdown of duplicate eliminations counted from audit_log events."""

    same_source_dedups: int = 0
    contest_duplicates_ignored: int = 0
    corroboration_merges: int = 0


class HealthStatsResponse(BaseModel):
    """Dynamic RBAC-filtered Memory Health metrics computed from SQLite."""

    caller_role: str
    total_memories: int = 0
    active_memories: int = 0
    historical_memories: int = 0
    contested_memories: int = 0
    rejected_memories: int = 0
    needs_review_memories: int = 0
    unverified_provenance_memories: int = 0
    contested_groups: int = 0
    average_confidence: float = 0.0
    average_active_confidence: float = 0.0
    duplicates_eliminated: int = 0
    duplicate_breakdown: DuplicateBreakdown = Field(default_factory=DuplicateBreakdown)
    total_edges: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)


class VerifyNodeRequest(BaseModel):
    """Request payload for POST /nodes/{node_id}/verify."""

    reviewer_id: str = Field(..., min_length=1)

    @field_validator("reviewer_id")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class VerifyNodeResponse(BaseModel):
    """Response returned by POST /nodes/{node_id}/verify."""

    status: str = "verified"
    node: MemoryNode


def _redact_node_summary(node: MemoryNode) -> dict[str, Any]:
    """Return a strictly redacted placeholder for unauthorized ingest callers."""
    return {
        "id": "[REDACTED]",
        "content": "[REDACTED - insufficient permissions]",
        "entity": "[REDACTED]",
        "attribute": "[REDACTED]",
        "value": "[REDACTED]",
        "context_scope": {},
        "allowed_roles": ["[REDACTED]"],
        "status": "restricted",
        "confidence": None,
        "decision_reason": "Restricted memory created; caller lacks read access.",
    }


def create_app(
    *,
    db_path: Optional[str] = None,
    report_path: Optional[Path] = None,
    llm_mode: Optional[str] = None,
    authorized_reviewers: Optional[dict[str, str]] = None,
) -> FastAPI:
    """Create and configure a MemoryMesh FastAPI application."""
    base_settings = get_settings()
    effective_mode = llm_mode or base_settings.memorymesh_llm_mode
    settings = Settings(
        memorymesh_llm_mode=effective_mode,  # type: ignore[arg-type]
        gemini_api_key=base_settings.gemini_api_key,
        gemini_model=base_settings.gemini_model,
        openai_api_key=base_settings.openai_api_key,
        openai_model=base_settings.openai_model,
        memorymesh_db_path=db_path or os.environ.get("MEMORYMESH_DEMO_DB", DEFAULT_DEMO_DB_PATH),
    )

    store = MemoryGraphStore(settings.memorymesh_db_path)
    adapter = LLMAdapter(settings)
    reviewers = dict(DEFAULT_REVIEWERS if authorized_reviewers is None else authorized_reviewers)
    engine = MemoryEngine(store=store, llm_adapter=adapter, authorized_reviewers=reviewers)
    retriever = MemoryRetriever(store=store, llm_adapter=adapter)
    resolved_report_path = report_path or DEFAULT_REPORT_PATH
    db_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="MemoryMesh API",
        version="0.1.0",
        description="Conflict-aware, temporal, provenance-aware, RBAC-enforced AI memory system.",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI file not found.")
        return FileResponse(STATIC_INDEX_PATH)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_provider": adapter.provider,
            "db_name": Path(settings.memorymesh_db_path).name,
            "benchmark_report_available": resolved_report_path.exists(),
        }

    @app.get("/stats", response_model=HealthStatsResponse)
    def get_stats(
        caller_role: str = Query(default="all", min_length=1),
    ) -> HealthStatsResponse:
        role = caller_role.strip()
        if not role:
            raise HTTPException(status_code=422, detail="caller_role must not be blank.")
        with db_lock:
            stats_data = store.get_health_stats(caller_role=role)
            return HealthStatsResponse(**stats_data)

    @app.post("/nodes/{node_id}/verify", response_model=VerifyNodeResponse)
    def verify_node(node_id: str, payload: VerifyNodeRequest) -> VerifyNodeResponse:
        with db_lock:
            try:
                node = engine.verify_node(node_id=node_id, reviewer_id=payload.reviewer_id)
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                msg = str(exc)
                status_code = 404 if "does not exist" in msg else 400
                raise HTTPException(status_code=status_code, detail=msg) from exc
            return VerifyNodeResponse(node=node)

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> IngestResponse:
        with db_lock:
            for dep_id in payload.depends_on_ids:
                dep_node = store.get_node(dep_id)
                if dep_node is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unknown dependency node_id '{dep_id}'.",
                    )
                if not dep_node.is_accessible_to(payload.caller_role):
                    raise HTTPException(
                        status_code=403,
                        detail=f"Caller role '{payload.caller_role}' cannot link to restricted dependency.",
                    )

            provenance = SourceProvenance(
                source_id=payload.source_id,
                source_type=payload.source_type,
                channel=payload.channel,
                verified=payload.verified,
            )
            try:
                res = engine.ingest(
                    content=payload.content,
                    provenance=provenance,
                    entity=payload.entity or None,
                    attribute=payload.attribute or None,
                    value=payload.value or None,
                    context_scope=payload.context_scope,
                    allowed_roles=payload.allowed_roles,
                    valid_from=payload.valid_from,
                    depends_on_ids=payload.depends_on_ids,
                    is_modification=payload.is_modification,
                    reference_time=payload.reference_time,
                    parse_nl=payload.parse_nl,
                    caller_role=payload.caller_role,
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            role = payload.caller_role
            if res.primary_node.is_accessible_to(role):
                primary_payload = res.primary_node.model_dump(mode="json")
                explanation = res.explanation
            else:
                primary_payload = _redact_node_summary(res.primary_node)
                explanation = "Memory processed; details restricted for current caller role."

            accessible_affected = [
                n for n in res.affected_nodes if n.is_accessible_to(role)
            ]
            accessible_edges = []
            for edge in res.edges_created:
                src = store.get_node(edge.source_node_id)
                tgt = store.get_node(edge.target_node_id)
                if src and tgt and src.is_accessible_to(role) and tgt.is_accessible_to(role):
                    accessible_edges.append(edge)

            restricted_affected_ids = {
                n.id for n in res.affected_nodes if not n.is_accessible_to(role)
            }
            safe_alerts = [
                alert
                for alert in res.cascade_alerts
                if not any(rid in alert for rid in restricted_affected_ids)
            ]

            return IngestResponse(
                action=res.action,
                primary_node=primary_payload,
                affected_nodes=accessible_affected,
                edges_created=accessible_edges,
                cascade_alerts=safe_alerts,
                explanation=explanation,
            )

    @app.post("/query", response_model=RetrievalResult)
    def query_memories(payload: QueryRequest) -> RetrievalResult:
        with db_lock:
            return retriever.retrieve(
                question=payload.question,
                caller_role=payload.caller_role,
                as_of=payload.as_of,
                context_filter=payload.context_filter,
                k=payload.k,
                reference_time=payload.reference_time,
                auto_parse_nl=payload.auto_parse_nl,
            )

    @app.get("/graph")
    def get_graph(
        caller_role: str = Query(default="all", min_length=1),
        status: Optional[str] = Query(default=None),
        edge_type: Optional[str] = Query(default=None),
        search: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        role = caller_role.strip()
        if not role:
            raise HTTPException(status_code=422, detail="caller_role must not be blank.")

        status_filter: Optional[set[str]] = None
        if status is not None and status.strip():
            raw_statuses = {s.strip().lower() for s in status.split(",") if s.strip()}
            valid_statuses = {st.value for st in MemoryStatus}
            invalid = raw_statuses - valid_statuses
            if invalid:
                raise HTTPException(status_code=422, detail=f"Invalid status filter: {sorted(invalid)}")
            status_filter = raw_statuses

        edge_filter: Optional[set[str]] = None
        if edge_type is not None and edge_type.strip():
            raw_edges = {e.strip().upper() for e in edge_type.split(",") if e.strip()}
            valid_edges = {et.value for et in EdgeType}
            invalid = raw_edges - valid_edges
            if invalid:
                raise HTTPException(status_code=422, detail=f"Invalid edge_type filter: {sorted(invalid)}")
            edge_filter = raw_edges

        search_term = search.strip().lower() if search and search.strip() else None

        with db_lock:
            accessible_nodes = [
                n for n in store.get_all_nodes() if n.is_accessible_to(role)
            ]
            filtered_nodes = accessible_nodes
            if status_filter is not None:
                filtered_nodes = [n for n in filtered_nodes if n.status.value in status_filter]
            if search_term is not None:
                filtered_nodes = [
                    n
                    for n in filtered_nodes
                    if (
                        search_term in n.id.lower()
                        or search_term in n.entity.lower()
                        or search_term in n.attribute.lower()
                        or search_term in n.value.lower()
                        or search_term in n.content.lower()
                    )
                ]

            visible_ids = {n.id for n in filtered_nodes}
            accessible_edges = [
                e
                for e in store.get_all_edges(caller_role=role)
                if e.source_node_id in visible_ids and e.target_node_id in visible_ids
            ]
            if edge_filter is not None:
                accessible_edges = [
                    e for e in accessible_edges if e.edge_type.value in edge_filter
                ]

            by_status: dict[str, int] = {st.value: 0 for st in MemoryStatus}
            for node in filtered_nodes:
                by_status[node.status.value] = by_status.get(node.status.value, 0) + 1

            edges_by_type: dict[str, int] = {et.value: 0 for et in EdgeType}
            for edge in accessible_edges:
                edges_by_type[edge.edge_type.value] = edges_by_type.get(edge.edge_type.value, 0) + 1

            return {
                "caller_role": role,
                "nodes": [n.model_dump(mode="json") for n in filtered_nodes],
                "edges": [e.model_dump(mode="json") for e in accessible_edges],
                "stats": {
                    "total_nodes": len(filtered_nodes),
                    "total_edges": len(accessible_edges),
                    "by_status": by_status,
                    "edges_by_type": edges_by_type,
                },
            }

    @app.get("/audit")
    def get_audit(
        caller_role: str = Query(default="all", min_length=1),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        role = caller_role.strip()
        if not role:
            raise HTTPException(status_code=422, detail="caller_role must not be blank.")
        with db_lock:
            entries = store.get_audit_log(limit=limit, caller_role=role)
            return {
                "caller_role": role,
                "count": len(entries),
                "entries": entries,
            }

    @app.get("/conflicts", response_model=ConflictsResponse)
    def get_conflicts(
        caller_role: str = Query(default="all", min_length=1),
    ) -> ConflictsResponse:
        role = caller_role.strip()
        if not role:
            raise HTTPException(status_code=422, detail="caller_role must not be blank.")
        with db_lock:
            groups = store.get_contested_groups(caller_role=role)
            resolvable = role in ALLOWED_RESOLVER_ROLES
            conflict_items: list[ConflictGroupResponse] = []
            for grp in groups:
                nodes: list[MemoryNode] = grp["nodes"]
                scope_json = json.dumps(grp["context_scope"], sort_keys=True)
                conflict_key = f"{grp['entity']}::{grp['attribute']}::{scope_json}"
                claims = [
                    ConflictClaimItem(
                        node_id=n.id,
                        content=n.content,
                        value=n.value,
                        status=n.status.value,
                        source_id=n.provenance.source_id,
                        source_type=n.provenance.source_type.value,
                        authority_weight=n.provenance.source_type.weight(),
                        verified=n.provenance.verified,
                        confidence=n.confidence,
                        valid_from=n.valid_from,
                        allowed_roles=list(n.allowed_roles),
                        decision_reason=n.decision_reason,
                    )
                    for n in nodes
                ]
                conflict_items.append(
                    ConflictGroupResponse(
                        conflict_key=conflict_key,
                        entity=grp["entity"],
                        attribute=grp["attribute"],
                        context_scope=grp["context_scope"],
                        claim_count=len(claims),
                        resolvable_by_role=resolvable,
                        claims=claims,
                        edges=grp["edges"],
                    )
                )
            return ConflictsResponse(
                caller_role=role,
                count=len(conflict_items),
                conflicts=conflict_items,
            )

    @app.post("/resolve", response_model=ResolveResponse)
    def resolve_conflict(payload: ResolveRequest) -> ResolveResponse:
        with db_lock:
            try:
                summary = engine.resolve_contested_detailed(
                    winner_node_id=payload.winner_node_id,
                    reviewer_id=payload.reviewer_id,
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                msg = str(exc)
                status_code = 404 if "does not exist" in msg else 400
                raise HTTPException(status_code=status_code, detail=msg) from exc

            return ResolveResponse(
                status=summary.status,
                winner_node=summary.winner_node,
                loser_nodes=summary.loser_nodes,
                edges_created=summary.edges_created,
                cascade_alerts=summary.cascade_alerts,
                explanation=summary.explanation,
            )

    @app.get("/benchmarks/report")
    def get_benchmark_report() -> dict[str, Any]:
        if not resolved_report_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Benchmark report not found. Run `python3 -m benchmarks.runner` first.",
            )
        try:
            return json.loads(resolved_report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=500,
                detail="Benchmark report file is corrupted.",
            ) from exc

    return app


app = create_app()
