"""
Pydantic v2 schemas for MemoryMesh Task C: 100-Scenario Benchmark Dataset.

Architectural & fairness guarantees:
- Imports ONLY Python stdlib and Pydantic (zero imports from `memorymesh.*` or
  `benchmarks.naive_rag`) so ground truth remains structurally independent.
- Supports dual execution tracks from a single scenario definition:
  1. Structured track (explicit entity, attribute, value, context_scope)
  2. Raw natural-language track (`content` only, testing claim extraction)
- Uses symbolic `event_id`s mapped at runtime to MemoryMesh UUIDs and Naive RAG
  sequential chunk IDs.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class ScenarioCategory(str, Enum):
    """Benchmark scenario categories matching Task C allocation."""

    OUTDATED_STALE = "outdated_stale"
    CONTRADICTORY = "contradictory"
    DUPLICATE = "duplicate"
    UNCERTAIN_UNVERIFIED = "uncertain_unverified"
    CONTEXT_SWITCHING = "context_switching"
    DEPENDENCY_UPDATE = "dependency_update"


class GroundTruthConflictLabel(str, Enum):
    """Independent domain-level conflict label assigned per event."""

    NOT_APPLICABLE = "not_applicable"
    CONFLICT = "conflict"
    NON_CONFLICT = "non_conflict"


class AuthorityTier(str, Enum):
    """Source authority labels matching domain provenance tiers."""

    VERIFIED_SYSTEM = "verified_system"
    AUTHENTICATED_USER = "authenticated_user"
    DOCUMENTATION = "documentation"
    CHAT_CLAIM = "chat_claim"
    UNVERIFIED_EXTERNAL = "unverified_external"


class ExpectedResolutionAction(str, Enum):
    """Expected ingestion resolution outcome from domain specification."""

    ADD_NEW = "add_new"
    SUPERSEDE = "supersede"
    MODIFY = "modify"
    COEXIST = "coexist"
    MERGE = "merge"
    CONTEST = "contest"
    REJECT = "reject"


class ExpectedNodeStatus(str, Enum):
    """Expected final lifecycle status of a scenario event's memory record."""

    ACTIVE = "active"
    HISTORICAL = "historical"
    CONTESTED = "contested"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


class ExpectedExclusionReason(str, Enum):
    """Expected exclusion reason for non-selected events."""

    ACCESS_DENIED = "access_denied"
    HISTORICAL_OUTDATED = "historical_outdated"
    NOT_YET_VALID = "not_yet_valid"
    REJECTED_LOW_AUTHORITY = "rejected_low_authority"
    CONTESTED_CONFLICT = "contested_conflict"
    CONTEXT_MISMATCH = "context_mismatch"
    LOW_RELEVANCE = "low_relevance"


class BenchmarkEvent(BaseModel):
    """A single time-stamped ingestion event usable in Structured and Raw-NL tracks."""

    event_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=5)
    entity: str = Field(..., min_length=1)
    attribute: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    context_scope: dict[str, str] = Field(default_factory=dict)
    allowed_roles: list[str] = Field(default_factory=lambda: ["all"])
    source_id: str = Field(..., min_length=1)
    source_type: AuthorityTier
    verified: bool
    timestamp: datetime
    depends_on_events: list[str] = Field(default_factory=list)
    is_modification: bool = False
    ground_truth_conflict_label: GroundTruthConflictLabel
    expected_action: ExpectedResolutionAction
    raw_nl_offline_supported: bool = True
    raw_nl_unsupported_reason: Optional[str] = None

    @model_validator(mode="after")
    def _validate_tz_aware(self) -> "BenchmarkEvent":
        if self.timestamp.tzinfo is None:
            raise ValueError(f"Event '{self.event_id}' timestamp must be timezone-aware.")
        return self


class BenchmarkQuery(BaseModel):
    """Fixed-timestamp query executed identically across all evaluated systems."""

    question: str = Field(..., min_length=3)
    caller_role: str = Field(default="all", min_length=1)
    as_of: datetime
    context_filter: Optional[dict[str, str]] = None
    k: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_tz_aware(self) -> "BenchmarkQuery":
        if self.as_of.tzinfo is None:
            raise ValueError("Query `as_of` timestamp must be timezone-aware.")
        return self


class RBACExpectation(BaseModel):
    """Cross-cutting RBAC test specification across retrieval, graph, audit, and control roles."""

    has_rbac_check: bool = False
    authorized_control_role: Optional[str] = None
    restricted_event_ids: list[str] = Field(default_factory=list)
    forbidden_secret_tokens: list[str] = Field(default_factory=list)
    surfaces_tested: list[str] = Field(default_factory=list)
    expected_retrieval_behavior: str = "no_restriction"
    expected_graph_behavior: str = "not_applicable"
    expected_audit_behavior: str = "not_applicable"
    expected_baseline_behavior: str = "no_restriction"
    authorized_expected_relevant_event_groups: list[list[str]] = Field(default_factory=list)
    authorized_expected_excluded_events: dict[str, ExpectedExclusionReason] = Field(
        default_factory=dict
    )
    authorized_expected_truth_values: list[str] = Field(default_factory=list)
    authorized_expected_warnings: list[str] = Field(default_factory=list)


class BenchmarkScenario(BaseModel):
    """
    Complete self-contained specification for one benchmark scenario.

    Note for Task D evaluators on `expected_excluded_events`:
    Ground truth exclusion mappings are authored at the **event level** (`event_id`).
    When multiple duplicate/corroborating events merge into a single MemoryMesh node
    (e.g., `DUP-13`, `DUP-14`), MemoryMesh emits one `ExcludedMemory` record per merged
    `MemoryNode`, whereas append-only Naive RAG emits one chunk exclusion per ingested
    event. Evaluators must map `event_id`s to each system's stored node/chunk IDs rather
    than assuming identical raw exclusion counts across systems.
    """

    scenario_id: str = Field(..., min_length=3)
    category: ScenarioCategory
    domain: str = Field(..., min_length=2)
    title: str = Field(..., min_length=5)
    description: str = Field(..., min_length=10)
    initial_events: list[BenchmarkEvent] = Field(..., min_length=1)
    subsequent_events: list[BenchmarkEvent] = Field(default_factory=list)
    query: BenchmarkQuery
    expected_relevant_event_groups: list[list[str]] = Field(default_factory=list)
    expected_truth_values: list[str] = Field(default_factory=list)
    expected_excluded_events: dict[str, ExpectedExclusionReason] = Field(default_factory=dict)
    expected_conflict_outcome: list[ExpectedResolutionAction] = Field(default_factory=list)
    expected_final_statuses: dict[str, ExpectedNodeStatus] = Field(default_factory=dict)
    expected_warnings: list[str] = Field(default_factory=list)
    rbac_spec: RBACExpectation = Field(default_factory=RBACExpectation)
    raw_nl_offline_supported: bool = True
    raw_nl_notes: Optional[str] = None
    time_travel_past_query: bool = False
    duplicate_subtype: Optional[str] = None
    correction_applicable: bool = False

    @model_validator(mode="after")
    def _validate_consistency(self) -> "BenchmarkScenario":
        all_events = [*self.initial_events, *self.subsequent_events]
        event_ids = [e.event_id for e in all_events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError(f"Scenario '{self.scenario_id}' contains duplicate event_ids.")

        seen: set[str] = set()
        for ev in all_events:
            for dep in ev.depends_on_events:
                if dep not in seen:
                    raise ValueError(
                        f"Scenario '{self.scenario_id}' event '{ev.event_id}' depends on "
                        f"unknown/future event '{dep}'."
                    )
            seen.add(ev.event_id)

        if len(self.expected_conflict_outcome) != len(self.subsequent_events):
            raise ValueError(
                f"Scenario '{self.scenario_id}' expected_conflict_outcome length "
                f"must equal len(subsequent_events)."
            )

        for group in self.expected_relevant_event_groups:
            if not group:
                raise ValueError(f"Scenario '{self.scenario_id}' has empty relevant group.")
            for eid in group:
                if eid not in seen:
                    raise ValueError(
                        f"Scenario '{self.scenario_id}' references unknown relevant event '{eid}'."
                    )

        for eid in self.expected_excluded_events:
            if eid not in seen:
                raise ValueError(
                    f"Scenario '{self.scenario_id}' references unknown excluded event '{eid}'."
                )

        if set(self.expected_final_statuses.keys()) != seen:
            raise ValueError(
                f"Scenario '{self.scenario_id}' expected_final_statuses must cover every event."
            )

        return self


class BenchmarkDataset(BaseModel):
    """Top-level reproducible benchmark dataset container."""

    dataset_version: str = "1.0.0"
    description: str
    total_scenarios: int
    category_counts: dict[str, int]
    rbac_scenario_count: int
    raw_nl_offline_supported_count: int
    raw_nl_offline_unsupported_ids: list[str]
    scenarios: list[BenchmarkScenario]

    @model_validator(mode="after")
    def _validate_summary_consistency(self) -> "BenchmarkDataset":
        if self.total_scenarios != len(self.scenarios):
            raise ValueError(
                f"total_scenarios ({self.total_scenarios}) does not match "
                f"len(scenarios) ({len(self.scenarios)})."
            )

        scenario_ids = [s.scenario_id for s in self.scenarios]
        if len(scenario_ids) != len(set(scenario_ids)):
            raise ValueError("BenchmarkDataset contains duplicate scenario_ids.")

        expected_categories: dict[str, int] = {cat.value: 0 for cat in ScenarioCategory}
        for s in self.scenarios:
            expected_categories[s.category.value] += 1
        if self.category_counts != expected_categories:
            raise ValueError(
                f"category_counts ({self.category_counts}) does not match "
                f"actual counts ({expected_categories})."
            )

        actual_rbac_count = sum(1 for s in self.scenarios if s.rbac_spec.has_rbac_check)
        if self.rbac_scenario_count != actual_rbac_count:
            raise ValueError(
                f"rbac_scenario_count ({self.rbac_scenario_count}) does not match "
                f"actual RBAC scenario count ({actual_rbac_count})."
            )

        actual_raw_nl_ok = sum(1 for s in self.scenarios if s.raw_nl_offline_supported)
        if self.raw_nl_offline_supported_count != actual_raw_nl_ok:
            raise ValueError(
                f"raw_nl_offline_supported_count ({self.raw_nl_offline_supported_count}) "
                f"does not match actual supported count ({actual_raw_nl_ok})."
            )

        actual_unsupported_ids = [
            s.scenario_id for s in self.scenarios if not s.raw_nl_offline_supported
        ]
        if self.raw_nl_offline_unsupported_ids != actual_unsupported_ids:
            raise ValueError(
                f"raw_nl_offline_unsupported_ids ({self.raw_nl_offline_unsupported_ids}) "
                f"does not match actual unsupported IDs ({actual_unsupported_ids})."
            )

        return self
