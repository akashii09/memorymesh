"""
Data models for MemoryMesh.

Think of this file as the "blueprint" for everything stored in MemoryMesh.
Using Pydantic ensures every memory node and graph edge has valid timestamps,
confidence bounds, provenance metadata, and access-control roles.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional
import uuid

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return the current UTC timestamp (timezone-aware)."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a short, human-readable unique ID like 'mem_a1b2c3d4'."""
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class MemoryStatus(str, Enum):
    """Lifecycle status of a memory node inside the graph."""

    ACTIVE = "active"              # Currently valid and trusted
    HISTORICAL = "historical"      # Previously valid, now superseded (valid_to is set)
    CONTESTED = "contested"        # Unresolved conflict between competing sources
    REJECTED = "rejected"          # Blocked/ignored because a trusted fact contradicts it
    NEEDS_REVIEW = "needs_review"  # Downstream memory affected by an upstream change


class EdgeType(str, Enum):
    """Semantic relationship types connecting two memory nodes."""

    SUPERSEDES = "SUPERSEDES"        # New node replaces old node
    CONTRADICTS = "CONTRADICTS"      # Direct conflict detected
    MODIFIES = "MODIFIES"            # Refines an existing node
    COEXISTS_WITH = "COEXISTS_WITH"  # Valid in a different context scope (e.g., staging vs prod)
    CORROBORATES = "CORROBORATES"    # Duplicate/supporting claim merged
    DEPENDS_ON = "DEPENDS_ON"        # Child memory relies on parent memory


class SourceAuthority(str, Enum):
    """
    Trust tier of the source that provided a memory.
    Higher authority wins when resolving contradictions.
    """

    VERIFIED_SYSTEM = "verified_system"          # e.g., KYC portal, CI/CD webhook, DB sync
    AUTHENTICATED_USER = "authenticated_user"    # Logged-in user via verified session
    DOCUMENTATION = "documentation"              # Official runbook or policy document
    CHAT_CLAIM = "chat_claim"                    # Unverified statement made in chat
    UNVERIFIED_EXTERNAL = "unverified_external"  # Rumor or unauthenticated external input

    def weight(self) -> float:
        """Numeric trust score (0.0 to 1.0) used in conflict & confidence math."""
        weights = {
            SourceAuthority.VERIFIED_SYSTEM: 1.00,
            SourceAuthority.AUTHENTICATED_USER: 0.85,
            SourceAuthority.DOCUMENTATION: 0.75,
            SourceAuthority.CHAT_CLAIM: 0.50,
            SourceAuthority.UNVERIFIED_EXTERNAL: 0.25,
        }
        return weights[self]


class ResolutionAction(str, Enum):
    """Decision made by the Conflict Resolution Engine during ingestion."""

    ADD_NEW = "add_new"
    SUPERSEDE = "supersede"
    MODIFY = "modify"
    COEXIST = "coexist"
    MERGE = "merge"
    CONTEST = "contest"
    REJECT = "reject"


class SourceProvenance(BaseModel):
    """Tracks *where* a memory came from and whether it was verified."""

    source_id: str = Field(..., description="Identifier of the source, e.g. 'kyc_api' or 'user_42'")
    source_type: SourceAuthority = Field(default=SourceAuthority.CHAT_CLAIM)
    channel: str = Field(default="api", description="Origin channel, e.g. 'support_chat', 'ci_cd'")
    verified: bool = Field(default=False, description="True if cryptographically or system-verified")
    ingested_at: datetime = Field(default_factory=utc_now)
    corroborating_sources: list[str] = Field(
        default_factory=list,
        description="Distinct source_ids that have confirmed this exact claim",
    )
    notes: Optional[str] = Field(default=None)


class MemoryNode(BaseModel):
    """
    A single unit of knowledge in MemoryMesh.

    Unlike flat vector chunks, each MemoryNode tracks:
    1. Structured claim fields (entity, attribute, value)
    2. Context scope (e.g., {"env": "prod"}) so different contexts don't clash
    3. Temporal validity (valid_from -> valid_to)
    4. Provenance & confidence score
    5. Role-based access control (allowed_roles)
    """

    id: str = Field(default_factory=lambda: new_id("mem"))
    content: str = Field(..., description="Human-readable memory statement")

    # Structured claim representation for precise conflict checking
    entity: str = Field(..., description="Normalized subject, e.g. 'server_a' or 'customer_101'")
    attribute: str = Field(..., description="Normalized property, e.g. 'python_version' or 'phone'")
    value: str = Field(..., description="Claimed value, e.g. '3.12' or '+1-555-0199'")

    # Context & Access Control
    context_scope: dict[str, str] = Field(
        default_factory=dict,
        description="Scope tags such as {'env': 'prod'} or {'channel': 'mobile'}",
    )
    allowed_roles: list[str] = Field(
        default_factory=lambda: ["all"],
        description="Roles permitted to retrieve this memory; ['all'] means public/unrestricted",
    )

    # Temporal Validity
    valid_from: datetime = Field(default_factory=utc_now)
    valid_to: Optional[datetime] = Field(
        default=None,
        description="None means still valid; a timestamp means validity ended then",
    )
    status: MemoryStatus = Field(default=MemoryStatus.ACTIVE)

    # Reliability & Explainability
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    corroboration_count: int = Field(default=1, ge=1)
    provenance: SourceProvenance
    decision_reason: Optional[str] = Field(
        default=None,
        description="Plain-English explanation of why this memory has its current status",
    )

    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def is_valid_at(self, query_time: datetime) -> bool:
        """
        Return True if this memory was temporally valid at `query_time`.
        Note: Rejected or contested memories are not considered cleanly valid.
        """
        if self.status in (MemoryStatus.REJECTED, MemoryStatus.CONTESTED):
            return False
        if query_time < self.valid_from:
            return False
        if self.valid_to is not None and query_time >= self.valid_to:
            return False
        return True

    def is_accessible_to(self, caller_role: str) -> bool:
        """Return True if `caller_role` is allowed to read this memory."""
        if "all" in self.allowed_roles:
            return True
        if caller_role == "admin":
            return True
        return caller_role in self.allowed_roles


class MemoryEdge(BaseModel):
    """A directed, typed relationship between two MemoryNodes."""

    id: str = Field(default_factory=lambda: new_id("edge"))
    source_node_id: str = Field(..., description="Origin node (e.g., newer fact or child memory)")
    target_node_id: str = Field(..., description="Target node (e.g., older fact or parent dependency)")
    edge_type: EdgeType
    reason: str = Field(..., description="Why this relationship was created")
    created_at: datetime = Field(default_factory=utc_now)


class IngestionResult(BaseModel):
    """Structured summary returned after MemoryMesh processes a new statement."""

    action: ResolutionAction
    primary_node: MemoryNode
    affected_nodes: list[MemoryNode] = Field(default_factory=list)
    edges_created: list[MemoryEdge] = Field(default_factory=list)
    cascade_alerts: list[str] = Field(default_factory=list)
    explanation: str


class ResolutionSummary(BaseModel):
    """Structured summary returned after resolving a CONTESTED conflict."""

    status: str = "resolved"
    winner_node: MemoryNode
    loser_nodes: list[MemoryNode] = Field(default_factory=list)
    edges_created: list[MemoryEdge] = Field(default_factory=list)
    cascade_alerts: list[str] = Field(default_factory=list)
    explanation: str
