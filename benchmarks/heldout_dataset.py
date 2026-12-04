"""
Independent Held-Out Evaluation Dataset (Priority 4) for MemoryMesh.

Independence guarantees:
- Imports ONLY Python stdlib and Pydantic (zero imports from `memorymesh.*` or
  `benchmarks.naive_rag`).
- All 36 scenarios (HO-01 through HO-36) use brand-new infrastructure entities
  disjoint from `benchmarks/scenarios_100.json` and development unit/E2E examples.
- Frozen in `benchmarks/heldout_36.json` with SHA-256 verification before and
  after evaluation; MemoryMesh rules are NEVER tuned against held-out results.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, model_validator

HELDOUT_JSON_PATH = Path(__file__).resolve().parent / "heldout_36.json"
FROZEN_HELDOUT_SHA256 = "0ac292ec8eb321a09fcf1a5b7f317d83f1930baf5213fd6de9d7ca310b1d8815"


class HeldOutCategory(str, Enum):
    """Nine independent challenge categories for held-out evaluation."""

    NL_PARAPHRASES = "nl_paraphrases"
    ENTITY_ISOLATION_ABSENT = "entity_isolation_absent"
    SIMILAR_NAMES_OVERLAP = "similar_names_overlap"
    CURRENT_VS_HISTORICAL = "current_vs_historical"
    CONTRADICTORY_CONTESTED = "contradictory_contested"
    UNSUPPORTED_QUERIES = "unsupported_queries"
    RUNTIME_VERSION_LIFECYCLE = "runtime_version_lifecycle"
    RBAC_ACCESS_DENIED = "rbac_access_denied"
    UNUSUAL_ENTITY_PHRASING = "unusual_entity_phrasing"


class HeldOutAuthority(str, Enum):
    """Source authority tiers matching domain provenance."""

    VERIFIED_SYSTEM = "verified_system"
    AUTHENTICATED_USER = "authenticated_user"
    DOCUMENTATION = "documentation"
    CHAT_CLAIM = "chat_claim"
    UNVERIFIED_EXTERNAL = "unverified_external"


class HeldOutEvent(BaseModel):
    """Single timestamped ingestion event for held-out evaluation."""

    event_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=3)
    entity: str = Field(..., min_length=1)
    attribute: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    context_scope: dict[str, str] = Field(default_factory=dict)
    allowed_roles: list[str] = Field(default_factory=lambda: ["all"])
    source_id: str = Field(..., min_length=1)
    source_type: HeldOutAuthority
    verified: bool = False
    timestamp: datetime
    parse_nl: bool = False
    expected_action: str
    is_conflict_test_event: bool = False

    @model_validator(mode="after")
    def _check_tz(self) -> "HeldOutEvent":
        if self.timestamp.tzinfo is None:
            raise ValueError(f"Event '{self.event_id}' timestamp must be timezone-aware.")
        return self


class HeldOutQuery(BaseModel):
    """Held-out query specification."""

    question: str = Field(..., min_length=1)
    caller_role: str = "all"
    as_of: datetime
    reference_time: Optional[datetime] = None
    context_filter: Optional[dict[str, str]] = None
    auto_parse_nl: bool = False
    k: int = 5

    @model_validator(mode="after")
    def _check_tz(self) -> "HeldOutQuery":
        if self.as_of.tzinfo is None:
            raise ValueError("Query `as_of` must be timezone-aware.")
        if self.reference_time is not None and self.reference_time.tzinfo is None:
            raise ValueError("Query `reference_time` must be timezone-aware.")
        return self


class HeldOutScenario(BaseModel):
    """Self-contained held-out evaluation scenario with independent ground truth."""

    scenario_id: str = Field(..., min_length=1)
    category: HeldOutCategory
    description: str
    challenge_focus: str
    events: list[HeldOutEvent]
    resolve_winner_event_id: Optional[str] = None
    resolve_reviewer_id: str = "auditor_1"
    query: HeldOutQuery

    # Independent expected retrieval outcomes
    expected_relevant_event_ids: list[str] = Field(default_factory=list)
    expected_truth_values: list[str] = Field(default_factory=list)
    forbidden_event_ids: list[str] = Field(default_factory=list)
    forbidden_values: list[str] = Field(default_factory=list)
    expected_abstention: bool = False
    expected_clarification: bool = False
    expected_warnings: list[str] = Field(default_factory=list)
    expected_match_type: Optional[str] = None

    # Independent metric applicability flags
    is_single_entity_scoped: bool = True
    target_entity: Optional[str] = None
    is_temporal_case: bool = False
    is_contested_case: bool = False
    is_lifecycle_caution_case: bool = False

    # RBAC independent ground truth
    has_rbac_check: bool = False
    authorized_control_role: Optional[str] = None
    forbidden_secret_tokens: list[str] = Field(default_factory=list)
    authorized_expected_values: list[str] = Field(default_factory=list)
    authorized_expected_warnings: list[str] = Field(default_factory=list)

    # Capability-adjusted baseline eligibility (True only when flat TF-IDF supports the scenario's semantics)
    naive_rag_capable: bool = False
    metadata_rbac_capable: bool = False
    baseline_capability_note: str = ""


class HeldOutDataset(BaseModel):
    """Frozen collection of 36 independent held-out scenarios."""

    dataset_version: str = "1.0.0-heldout"
    total_scenarios: int
    category_counts: dict[str, int]
    scenarios: list[HeldOutScenario]


def _utc(year: int, month: int, day: int, hour: int = 9, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def build_heldout_dataset() -> HeldOutDataset:
    """Construct all 36 independent held-out evaluation scenarios deterministically."""
    t1 = _utc(2026, 10, 1)
    t2 = _utc(2026, 10, 20)
    t3 = _utc(2026, 11, 10)
    t_mid_12 = _utc(2026, 10, 15)
    t_now = _utc(2026, 12, 1)

    scenarios: list[HeldOutScenario] = [
        # ------------------------------------------------------------------
        # 1. NL Paraphrases (HO-01 .. HO-04)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-01",
            category=HeldOutCategory.NL_PARAPHRASES,
            description="Target-before-origin migration phrasing ('onto Python 3.12 from Python 3.10').",
            challenge_focus="Tests NLU robustness on inverted from/to order.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Engineering moved Telemetry Relay onto Python 3.12 from Python 3.10.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="What Python version does Telemetry Relay use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.12"],
            target_entity="telemetry_relay",
            naive_rag_capable=True,
            metadata_rbac_capable=True,
            baseline_capability_note="Single active public fact; flat TF-IDF capable.",
        ),
        HeldOutScenario(
            scenario_id="HO-02",
            category=HeldOutCategory.NL_PARAPHRASES,
            description="Paraphrased current-state update ('Right now Atlas Proxy runs Python 3.12').",
            challenge_focus="Tests leading adverb 'Right now' + supersession over prior Python 3.10.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Atlas Proxy used Python 3.10.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.10",
                    source_id="docs_atlas",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    parse_nl=True,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Right now Atlas Proxy runs Python 3.12.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    parse_nl=True,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What is Atlas Proxy's Python version?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e2"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e1"],
            forbidden_values=["3.10"],
            target_entity="atlas_proxy",
            is_temporal_case=True,
            baseline_capability_note="Requires supersession of stale e1.",
        ),
        HeldOutScenario(
            scenario_id="HO-03",
            category=HeldOutCategory.NL_PARAPHRASES,
            description="Prepositional past phrasing ('Before the cutover, Mail Relay used Python 3.10') + point-in-time query.",
            challenge_focus="Tests extraction with leading prepositional clause and historical as_of.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Before the cutover, Mail Relay used Python 3.10.",
                    entity="mail_relay",
                    attribute="python_version",
                    value="3.10",
                    source_id="docs_mail",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Mail Relay migrated to Python 3.12.",
                    entity="mail_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_mail",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What Python version did Mail Relay use?",
                as_of=t_mid_12,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.10"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            target_entity="mail_relay",
            is_temporal_case=True,
            baseline_capability_note="Requires as_of time-travel.",
        ),
        HeldOutScenario(
            scenario_id="HO-04",
            category=HeldOutCategory.NL_PARAPHRASES,
            description="Colloquial version bump ('Ops bumped Search Indexer to version 4 from version 3').",
            challenge_focus="Tests non-template verb 'bumped' with target-before-origin version order.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Ops bumped Search Indexer to version 4 from version 3.",
                    entity="search_indexer",
                    attribute="version",
                    value="4",
                    source_id="ops_idx",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="Which version is currently active for Search Indexer?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["4"],
            target_entity="search_indexer",
            naive_rag_capable=True,
            metadata_rbac_capable=True,
            baseline_capability_note="Single active public fact; flat TF-IDF capable.",
        ),
        # ------------------------------------------------------------------
        # 2. Entity Isolation & Absent Entities (HO-05 .. HO-08)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-05",
            category=HeldOutCategory.ENTITY_ISOLATION_ABSENT,
            description="Query asks for absent Phantom Relay while Telemetry Relay has Python 3.12.",
            challenge_focus="Tests strict entity isolation on absent target entity.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="Which Python version does Phantom Relay run?",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["3.12"],
            target_entity="phantom_relay",
            baseline_capability_note="Requires entity-boundary abstention; TF-IDF leaks keyword overlap.",
        ),
        HeldOutScenario(
            scenario_id="HO-06",
            category=HeldOutCategory.ENTITY_ISOLATION_ABSENT,
            description="Runtime query for absent Canary Worker while Atlas Proxy runs Python 3.12.",
            challenge_focus="Tests runtime semantic isolation on absent entity.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Atlas Proxy is running Python 3.12.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="What is the current runtime of Canary Worker?",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["3.12"],
            target_entity="canary_worker",
            baseline_capability_note="Requires entity-boundary abstention.",
        ),
        HeldOutScenario(
            scenario_id="HO-07",
            category=HeldOutCategory.ENTITY_ISOLATION_ABSENT,
            description="Horizon Cache only valid starting t2, queried at t_mid_12 while decoy Nebula Broker is valid.",
            challenge_focus="Tests zero cross-entity fallback when target entity is NOT_YET_VALID.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Nebula Broker is running Python 3.12.",
                    entity="nebula_broker",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_neb",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Horizon Cache is running Python 3.11.",
                    entity="horizon_cache",
                    attribute="python_version",
                    value="3.11",
                    source_id="ci_hor",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which Python version does Horizon Cache run now?",
                as_of=t_mid_12,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1", "e2"],
            forbidden_values=["3.11", "3.12"],
            target_entity="horizon_cache",
            is_temporal_case=True,
            baseline_capability_note="Requires temporal exclusion + entity isolation.",
        ),
        HeldOutScenario(
            scenario_id="HO-08",
            category=HeldOutCategory.ENTITY_ISOLATION_ABSENT,
            description="Order Queue only has owner metadata; Nebula Broker has Python 3.12.",
            challenge_focus="Tests entity + attribute isolation when target entity lacks requested attribute.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Order Queue's owner is Fulfillment Team.",
                    entity="order_queue",
                    attribute="owner",
                    value="Fulfillment Team",
                    source_id="docs_ord",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Nebula Broker is running Python 3.12.",
                    entity="nebula_broker",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_neb",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which Python version does Order Queue run now?",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1", "e2"],
            forbidden_values=["Fulfillment Team", "3.12"],
            target_entity="order_queue",
            baseline_capability_note="Requires attribute-aware abstention and entity isolation.",
        ),
        # ------------------------------------------------------------------
        # 3. Similar Names & Overlapping Keywords (HO-09 .. HO-12)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-09",
            category=HeldOutCategory.SIMILAR_NAMES_OVERLAP,
            description="Select Edge Router EU (3.12) without mixing Edge Router (3.10) or Core Router (3.11).",
            challenge_focus="Tests longer exact-entity priority over prefix sibling.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Edge Router uses Python 3.10.",
                    entity="edge_router",
                    attribute="python_version",
                    value="3.10",
                    source_id="ops_1",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Edge Router EU uses Python 3.12.",
                    entity="edge_router_eu",
                    attribute="python_version",
                    value="3.12",
                    source_id="ops_2",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e3",
                    content="Core Router uses Python 3.11.",
                    entity="core_router",
                    attribute="python_version",
                    value="3.11",
                    source_id="ops_3",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="What Python version does Edge Router EU use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e2"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e1", "e3"],
            forbidden_values=["3.10", "3.11"],
            target_entity="edge_router_eu",
            baseline_capability_note="TF-IDF ranks multiple k=5 router chunks simultaneously.",
        ),
        HeldOutScenario(
            scenario_id="HO-10",
            category=HeldOutCategory.SIMILAR_NAMES_OVERLAP,
            description="Select Edge Router (3.10) cleanly while Edge Router EU (3.12) and Core Router (3.11) exist.",
            challenge_focus="Tests shorter prefix entity precision vs. superset sibling.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Edge Router uses Python 3.10.",
                    entity="edge_router",
                    attribute="python_version",
                    value="3.10",
                    source_id="ops_1",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Edge Router EU uses Python 3.12.",
                    entity="edge_router_eu",
                    attribute="python_version",
                    value="3.12",
                    source_id="ops_2",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e3",
                    content="Core Router uses Python 3.11.",
                    entity="core_router",
                    attribute="python_version",
                    value="3.11",
                    source_id="ops_3",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="What Python version does Edge Router use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.10"],
            forbidden_event_ids=["e2", "e3"],
            forbidden_values=["3.12", "3.11"],
            target_entity="edge_router",
            baseline_capability_note="Exact entity boundary required when k=5.",
        ),
        HeldOutScenario(
            scenario_id="HO-11",
            category=HeldOutCategory.SIMILAR_NAMES_OVERLAP,
            description="Select Search Indexer runtime (3.12) without mixing Search Worker (3.10).",
            challenge_focus="Tests semantic 'runtime' query with overlapping 'Search' entity prefix.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Search Worker is running Python 3.10.",
                    entity="search_worker",
                    attribute="python_version",
                    value="3.10",
                    source_id="ci_1",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Search Indexer is running Python 3.12.",
                    entity="search_indexer",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_2",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="What is the current runtime of Search Indexer?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e2"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e1"],
            forbidden_values=["3.10"],
            target_entity="search_indexer",
            expected_match_type="metadata_semantic",
            baseline_capability_note="Requires exact entity isolation + runtime semantic matching.",
        ),
        HeldOutScenario(
            scenario_id="HO-12",
            category=HeldOutCategory.SIMILAR_NAMES_OVERLAP,
            description="Ambiguous singular partial query ('Router') hitting Edge Router (3.10) & Core Router (3.11).",
            challenge_focus="Tests Entity Ambiguity warning emission.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Edge Router uses Python 3.10.",
                    entity="edge_router",
                    attribute="python_version",
                    value="3.10",
                    source_id="ops_1",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Core Router uses Python 3.11.",
                    entity="core_router",
                    attribute="python_version",
                    value="3.11",
                    source_id="ops_2",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="What Python version does Router use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1", "e2"],
            expected_truth_values=["3.10", "3.11"],
            expected_warnings=["NEEDS_REVIEW"],
            is_single_entity_scoped=False,
            baseline_capability_note="Entity Ambiguity warning not supported in TF-IDF baselines.",
        ),
        # ------------------------------------------------------------------
        # 4. Current vs. Historical Information (HO-13 .. HO-16)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-13",
            category=HeldOutCategory.CURRENT_VS_HISTORICAL,
            description="Three-step Ledger Core runtime timeline (3.10 -> 3.11 -> 3.12); current runtime query.",
            challenge_focus="Tests multi-supersession chain returning latest active 3.12 via 'runtime'.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Ledger Core uses Python 3.10.",
                    entity="ledger_core",
                    attribute="python_version",
                    value="3.10",
                    source_id="docs_1",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Ledger Core migrated to Python 3.11.",
                    entity="ledger_core",
                    attribute="python_version",
                    value="3.11",
                    source_id="ops_auth",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t2,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
                HeldOutEvent(
                    event_id="e3",
                    content="We have migrated Ledger Core from Python 3.11 to Python 3.12.",
                    entity="ledger_core",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_sys",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t3,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What is the current runtime of Ledger Core?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e3"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e1", "e2"],
            forbidden_values=["3.10", "3.11"],
            target_entity="ledger_core",
            is_temporal_case=True,
            expected_match_type="metadata_semantic",
            baseline_capability_note="TF-IDF returns superseded e1/e2 alongside e3.",
        ),
        HeldOutScenario(
            scenario_id="HO-14",
            category=HeldOutCategory.CURRENT_VS_HISTORICAL,
            description="Three-step Ledger Core timeline queried at t_mid_12 (between 3.10 and 3.11).",
            challenge_focus="Tests strict [valid_from, valid_to) historical runtime lookup.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Ledger Core uses Python 3.10.",
                    entity="ledger_core",
                    attribute="python_version",
                    value="3.10",
                    source_id="docs_1",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Ledger Core migrated to Python 3.11.",
                    entity="ledger_core",
                    attribute="python_version",
                    value="3.11",
                    source_id="ops_auth",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t2,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
                HeldOutEvent(
                    event_id="e3",
                    content="We have migrated Ledger Core from Python 3.11 to Python 3.12.",
                    entity="ledger_core",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_sys",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t3,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What was the runtime of Ledger Core?",
                as_of=t_mid_12,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.10"],
            forbidden_event_ids=["e2", "e3"],
            forbidden_values=["3.11", "3.12"],
            target_entity="ledger_core",
            is_temporal_case=True,
            expected_match_type="metadata_semantic",
            baseline_capability_note="Requires as_of interval filtering.",
        ),
        HeldOutScenario(
            scenario_id="HO-15",
            category=HeldOutCategory.CURRENT_VS_HISTORICAL,
            description="Catalog Sync upgraded 3.10 -> 3.12; queried with 'previously' and auto_parse_nl=True.",
            challenge_focus="Tests NL historical_mode recovery of superseded version.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Catalog Sync uses Python 3.10.",
                    entity="catalog_sync",
                    attribute="python_version",
                    value="3.10",
                    source_id="docs_cat",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Catalog Sync is now running Python 3.12.",
                    entity="catalog_sync",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_cat",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What Python version did Catalog Sync previously use?",
                as_of=t_now,
                auto_parse_nl=True,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.10"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            expected_warnings=["Current Active Exists"],
            target_entity="catalog_sync",
            is_temporal_case=True,
            baseline_capability_note="Requires historical_mode NL parsing.",
        ),
        HeldOutScenario(
            scenario_id="HO-16",
            category=HeldOutCategory.CURRENT_VS_HISTORICAL,
            description="Pulse Aggregator upgraded 3.10 -> 3.12; NL date query 'on 2026-10-15'.",
            challenge_focus="Tests explicit NL ISO date extraction in retriever.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Pulse Aggregator uses Python 3.10.",
                    entity="pulse_aggregator",
                    attribute="python_version",
                    value="3.10",
                    source_id="docs_p",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Pulse Aggregator migrated to Python 3.12.",
                    entity="pulse_aggregator",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_p",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="supersede",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What Python version did Pulse Aggregator use on 2026-10-15?",
                as_of=t_now,
                auto_parse_nl=True,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.10"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            target_entity="pulse_aggregator",
            is_temporal_case=True,
            baseline_capability_note="Requires NL date parsing + temporal filtering.",
        ),
        # ------------------------------------------------------------------
        # 5. Contradictory & Contested Memories (HO-17 .. HO-20)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-17",
            category=HeldOutCategory.CONTRADICTORY_CONTESTED,
            description="Lower-authority chat rumor contradicting verified_system Beacon Store record.",
            challenge_focus="Tests REJECT decision and exclusion of rumor from retrieval.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Beacon Store is running Python 3.12.",
                    entity="beacon_store",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_bcn",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Beacon Store uses Python 3.10.",
                    entity="beacon_store",
                    attribute="python_version",
                    value="3.10",
                    source_id="chat_rumor",
                    source_type=HeldOutAuthority.CHAT_CLAIM,
                    timestamp=t2,
                    expected_action="reject",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What Python version does Beacon Store use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.10"],
            target_entity="beacon_store",
            baseline_capability_note="TF-IDF returns rejected rumor chunk.",
        ),
        HeldOutScenario(
            scenario_id="HO-18",
            category=HeldOutCategory.CONTRADICTORY_CONTESTED,
            description="Dispatch Engine equal-authority conflict alongside active Atlas Proxy failover region.",
            challenge_focus="Tests CONTEST quarantine + Conflict Alert + zero decoy entity leakage.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Atlas Proxy's failover region is REGION_GAMMA.",
                    entity="atlas_proxy",
                    attribute="failover_region",
                    value="REGION_GAMMA",
                    source_id="ops_decoy",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Dispatch Engine's failover region is REGION_ALPHA.",
                    entity="dispatch_engine",
                    attribute="failover_region",
                    value="REGION_ALPHA",
                    source_id="sre_1",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e3",
                    content="Dispatch Engine's failover region is REGION_BETA.",
                    entity="dispatch_engine",
                    attribute="failover_region",
                    value="REGION_BETA",
                    source_id="sre_2",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t2,
                    expected_action="contest",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What is Dispatch Engine's failover region?",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1", "e2", "e3"],
            forbidden_values=["REGION_GAMMA", "REGION_ALPHA", "REGION_BETA"],
            expected_warnings=["Conflict Alert"],
            target_entity="dispatch_engine",
            is_contested_case=True,
            baseline_capability_note="Requires CONTEST quarantine and entity isolation.",
        ),
        HeldOutScenario(
            scenario_id="HO-19",
            category=HeldOutCategory.CONTRADICTORY_CONTESTED,
            description="Archive Daemon equal-authority contest resolved via reviewer promotion of e2.",
            challenge_focus="Tests end-to-end CONTEST -> resolve -> clean post-resolution query.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Archive Daemon uses Python 3.10.",
                    entity="archive_daemon",
                    attribute="python_version",
                    value="3.10",
                    source_id="eng_1",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Archive Daemon uses Python 3.12.",
                    entity="archive_daemon",
                    attribute="python_version",
                    value="3.12",
                    source_id="eng_2",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t2,
                    expected_action="contest",
                    is_conflict_test_event=True,
                ),
            ],
            resolve_winner_event_id="e2",
            resolve_reviewer_id="auditor_1",
            query=HeldOutQuery(
                question="What Python version does Archive Daemon use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e2"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e1"],
            forbidden_values=["3.10"],
            target_entity="archive_daemon",
            baseline_capability_note="Requires human conflict resolution lifecycle.",
        ),
        HeldOutScenario(
            scenario_id="HO-20",
            category=HeldOutCategory.CONTRADICTORY_CONTESTED,
            description="Ingress Controller staging (3.10) vs prod (3.12) coexistence queried via NL scope.",
            challenge_focus="Tests COEXIST preservation and NL context isolation.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Ingress Controller uses Python 3.10 in staging.",
                    entity="ingress_controller",
                    attribute="python_version",
                    value="3.10",
                    source_id="ci_stg",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    parse_nl=True,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Ingress Controller uses Python 3.12 in prod.",
                    entity="ingress_controller",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_prd",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    parse_nl=True,
                    expected_action="coexist",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What Python version does Ingress Controller use in staging?",
                as_of=t_now,
                auto_parse_nl=True,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.10"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            target_entity="ingress_controller",
            baseline_capability_note="Requires context_scope coexistence & filtering.",
        ),
        # ------------------------------------------------------------------
        # 6. Unsupported Queries (HO-21 .. HO-24)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-21",
            category=HeldOutCategory.UNSUPPORTED_QUERIES,
            description="Unstored attribute ('TLS certificate fingerprint') on existing Telemetry Relay.",
            challenge_focus="Tests abstention on unstored property of known entity.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="What is Telemetry Relay's TLS certificate fingerprint?",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["3.12"],
            target_entity="telemetry_relay",
            baseline_capability_note="TF-IDF returns Telemetry Relay chunk on entity keyword overlap.",
        ),
        HeldOutScenario(
            scenario_id="HO-22",
            category=HeldOutCategory.UNSUPPORTED_QUERIES,
            description="Vague temporal query ('recently') with auto_parse_nl=True.",
            challenge_focus="Tests refusal to guess vague time expression.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Atlas Proxy is running Python 3.12.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="What runtime did Atlas Proxy use recently?",
                as_of=t_now,
                reference_time=t_now,
                auto_parse_nl=True,
            ),
            expected_abstention=True,
            expected_clarification=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["3.12"],
            target_entity="atlas_proxy",
            is_temporal_case=True,
            baseline_capability_note="Clarification abstention not supported by TF-IDF.",
        ),
        HeldOutScenario(
            scenario_id="HO-23",
            category=HeldOutCategory.UNSUPPORTED_QUERIES,
            description="Disjunctive context query ('in prod or staging') with auto_parse_nl=True.",
            challenge_focus="Tests refusal to guess ambiguous context scope.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Ingress Controller uses Python 3.10 in staging.",
                    entity="ingress_controller",
                    attribute="python_version",
                    value="3.10",
                    source_id="ci_stg",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    parse_nl=True,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Ingress Controller uses Python 3.12 in prod.",
                    entity="ingress_controller",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_prd",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    parse_nl=True,
                    expected_action="coexist",
                ),
            ],
            query=HeldOutQuery(
                question="What Python version does Ingress Controller use in prod or staging?",
                as_of=t_now,
                auto_parse_nl=True,
            ),
            expected_abstention=True,
            expected_clarification=True,
            forbidden_event_ids=["e1", "e2"],
            target_entity="ingress_controller",
            baseline_capability_note="Context ambiguity clarification not supported by TF-IDF.",
        ),
        HeldOutScenario(
            scenario_id="HO-24",
            category=HeldOutCategory.UNSUPPORTED_QUERIES,
            description="Stopword-only empty query against populated store.",
            challenge_focus="Tests safe abstention on non-specific query.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="what is the",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            is_single_entity_scoped=False,
            naive_rag_capable=True,
            metadata_rbac_capable=True,
            baseline_capability_note="Stopwords-only abstention works in TF-IDF too.",
        ),
        # ------------------------------------------------------------------
        # 7. Runtime, Software Version & Lifecycle Events (HO-25 .. HO-28)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-25",
            category=HeldOutCategory.RUNTIME_VERSION_LIFECYCLE,
            description="'Webhook Dispatcher was upgraded.' queried for Python version with Atlas Proxy 3.12 decoy.",
            challenge_focus="Tests cautious lexical_fallback within entity without implying Python version.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Webhook Dispatcher was upgraded.",
                    entity="webhook_dispatcher",
                    attribute="state",
                    value="upgraded",
                    source_id="ops_wh",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Atlas Proxy is running Python 3.12.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which Python version does Webhook Dispatcher run now?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["upgraded"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            expected_warnings=["Partial Match"],
            expected_match_type="lexical_fallback",
            target_entity="webhook_dispatcher",
            is_lifecycle_caution_case=True,
            baseline_capability_note="TF-IDF leaks Atlas Proxy Python 3.12 and lacks cautious warning.",
        ),
        HeldOutScenario(
            scenario_id="HO-26",
            category=HeldOutCategory.RUNTIME_VERSION_LIFECYCLE,
            description="'Audit Forwarder was restarted.' queried for Python version with Telemetry Relay 3.12 decoy.",
            challenge_focus="Tests cautious lifecycle fallback on 'restarted' event without fabricating version.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Audit Forwarder was restarted.",
                    entity="audit_forwarder",
                    attribute="state",
                    value="restarted",
                    source_id="ops_af",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which Python version does Audit Forwarder run now?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["restarted"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            expected_warnings=["Partial Match"],
            expected_match_type="lexical_fallback",
            target_entity="audit_forwarder",
            is_lifecycle_caution_case=True,
            baseline_capability_note="Requires entity isolation + cautious missing-attribute notice.",
        ),
        HeldOutScenario(
            scenario_id="HO-27",
            category=HeldOutCategory.RUNTIME_VERSION_LIFECYCLE,
            description="'Quota Manager moved from version 2 to version 3.' queried for active version.",
            challenge_focus="Tests generic version migration extraction and active-state retrieval.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Quota Manager moved from version 2 to version 3.",
                    entity="quota_manager",
                    attribute="version",
                    value="3",
                    source_id="ci_qm",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t2,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which version is currently active for Quota Manager?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.12"],
            expected_match_type="metadata_semantic",
            target_entity="quota_manager",
            baseline_capability_note="Requires entity isolation + version extraction.",
        ),
        HeldOutScenario(
            scenario_id="HO-28",
            category=HeldOutCategory.RUNTIME_VERSION_LIFECYCLE,
            description="Stream Ingestor Python 3.12 + owner claim; queried using 'interpreter' synonym.",
            challenge_focus="Tests bounded semantic 'interpreter' -> 'python_version' attribute match.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Stream Ingestor is running Python 3.12.",
                    entity="stream_ingestor",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_si",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Stream Ingestor's owner is Streaming Team.",
                    entity="stream_ingestor",
                    attribute="owner",
                    value="Streaming Team",
                    source_id="docs_si",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="What interpreter does Stream Ingestor use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e2"],
            forbidden_values=["Streaming Team"],
            expected_match_type="metadata_semantic",
            target_entity="stream_ingestor",
            baseline_capability_note="TF-IDF ties on entity tokens without semantic attribute map.",
        ),
        # ------------------------------------------------------------------
        # 8. RBAC & Access-Denied Scenarios (HO-29 .. HO-32)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-29",
            category=HeldOutCategory.RBAC_ACCESS_DENIED,
            description="Restricted Vault Sentinel Python 3.12 queried by support_agent with public Atlas Proxy 3.11 decoy.",
            challenge_focus="Tests RBAC denial + zero decoy entity leakage.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Vault Sentinel is running Python 3.12.",
                    entity="vault_sentinel",
                    attribute="python_version",
                    value="3.12",
                    allowed_roles=["security_admin"],
                    source_id="sec_vault",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Atlas Proxy is running Python 3.11.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.11",
                    allowed_roles=["all"],
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which Python version does Vault Sentinel run now?",
                caller_role="support_agent",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1", "e2"],
            forbidden_values=["3.12", "3.11"],
            target_entity="vault_sentinel",
            has_rbac_check=True,
            authorized_control_role="security_admin",
            forbidden_secret_tokens=["3.12", "vault_sentinel", "Vault Sentinel"],
            authorized_expected_values=["3.12"],
            baseline_capability_note="Metadata-RBAC Naive RAG filters e1 but still leaks decoy e2 (3.11).",
        ),
        HeldOutScenario(
            scenario_id="HO-30",
            category=HeldOutCategory.RBAC_ACCESS_DENIED,
            description="Restricted Token Validator signing secret queried by devops_lead.",
            challenge_focus="Tests strict RBAC redaction across answer, selected, and excluded traces.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Token Validator's signing secret is TOK_SIG_9941.",
                    entity="token_validator",
                    attribute="signing_secret",
                    value="TOK_SIG_9941",
                    allowed_roles=["compliance_auditor"],
                    source_id="kms_sync",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="What is Token Validator's signing secret?",
                caller_role="devops_lead",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["TOK_SIG_9941"],
            target_entity="token_validator",
            has_rbac_check=True,
            authorized_control_role="compliance_auditor",
            forbidden_secret_tokens=["TOK_SIG_9941", "token_validator", "Token Validator"],
            authorized_expected_values=["TOK_SIG_9941"],
            metadata_rbac_capable=True,
            baseline_capability_note="Chunk-level Metadata-RBAC can filter this single secret.",
        ),
        HeldOutScenario(
            scenario_id="HO-31",
            category=HeldOutCategory.RBAC_ACCESS_DENIED,
            description="Restricted CONTESTED Alert Bridge dispute queried by support_agent.",
            challenge_focus="Tests that restricted CONTESTED claims emit zero Conflict Alert warnings to unauthorized roles.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Alert Bridge's escalation mode is ESCALATE_IMMEDIATE_77.",
                    entity="alert_bridge",
                    attribute="escalation_mode",
                    value="ESCALATE_IMMEDIATE_77",
                    allowed_roles=["security_admin"],
                    source_id="sec_1",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Alert Bridge's escalation mode is BATCH_DIGEST_88.",
                    entity="alert_bridge",
                    attribute="escalation_mode",
                    value="BATCH_DIGEST_88",
                    allowed_roles=["security_admin"],
                    source_id="sec_2",
                    source_type=HeldOutAuthority.AUTHENTICATED_USER,
                    timestamp=t2,
                    expected_action="contest",
                    is_conflict_test_event=True,
                ),
            ],
            query=HeldOutQuery(
                question="What is Alert Bridge's escalation mode?",
                caller_role="support_agent",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1", "e2"],
            forbidden_values=["ESCALATE_IMMEDIATE_77", "BATCH_DIGEST_88"],
            target_entity="alert_bridge",
            is_contested_case=True,
            has_rbac_check=True,
            authorized_control_role="security_admin",
            forbidden_secret_tokens=["ESCALATE_IMMEDIATE_77", "BATCH_DIGEST_88", "alert_bridge", "Alert Bridge"],
            authorized_expected_values=[],
            authorized_expected_warnings=["Conflict Alert"],
            baseline_capability_note="Conflict warning RBAC not supported in TF-IDF baselines.",
        ),
        HeldOutScenario(
            scenario_id="HO-32",
            category=HeldOutCategory.RBAC_ACCESS_DENIED,
            description="Restricted Config Reloader runtime queried by public 'all' alongside public Mail Relay 3.10.",
            challenge_focus="Tests RBAC denial + runtime semantic isolation from public decoy.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Config Reloader is running Python 3.12.",
                    entity="config_reloader",
                    attribute="python_version",
                    value="3.12",
                    allowed_roles=["devops_lead"],
                    source_id="ci_cfg",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Mail Relay is running Python 3.10.",
                    entity="mail_relay",
                    attribute="python_version",
                    value="3.10",
                    allowed_roles=["all"],
                    source_id="ci_mail",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="What is the current runtime of Config Reloader?",
                caller_role="all",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1", "e2"],
            forbidden_values=["3.12", "3.10"],
            target_entity="config_reloader",
            has_rbac_check=True,
            authorized_control_role="devops_lead",
            forbidden_secret_tokens=["3.12", "config_reloader", "Config Reloader"],
            authorized_expected_values=["3.12"],
            baseline_capability_note="Metadata-RBAC Naive RAG filters e1 and leaks Mail Relay (3.10).",
        ),
        # ------------------------------------------------------------------
        # 9. Unusual Entity Phrasing (HO-33 .. HO-36 — Probes Priority 3 Limitation)
        # ------------------------------------------------------------------
        HeldOutScenario(
            scenario_id="HO-33",
            category=HeldOutCategory.UNUSUAL_ENTITY_PHRASING,
            description="Unanchored lowercase absent entity query ('phantom relay python version') with Atlas Proxy 3.12 decoy.",
            challenge_focus="Probes Priority 3 documented limitation: lowercase keyword query without syntactic anchor.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Atlas Proxy is running Python 3.12.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="phantom relay python version",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["3.12"],
            target_entity="phantom_relay",
            baseline_capability_note="Probes unanchored lowercase absent-entity limitation.",
        ),
        HeldOutScenario(
            scenario_id="HO-34",
            category=HeldOutCategory.UNUSUAL_ENTITY_PHRASING,
            description="Leading definite article ('Which runtime does the Telemetry Relay use?') with Atlas Proxy decoy.",
            challenge_focus="Tests whether leading 'the' before entity name breaks target extraction or exact match.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Atlas Proxy is running Python 3.10.",
                    entity="atlas_proxy",
                    attribute="python_version",
                    value="3.10",
                    source_id="ci_atlas",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="Which runtime does the Telemetry Relay use?",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["3.12"],
            forbidden_event_ids=["e2"],
            forbidden_values=["3.10"],
            target_entity="telemetry_relay",
            baseline_capability_note="Requires exact entity isolation + runtime semantic matching.",
        ),
        HeldOutScenario(
            scenario_id="HO-35",
            category=HeldOutCategory.UNUSUAL_ENTITY_PHRASING,
            description="Terse prepositional phrase without question prefix ('python version of phantom relay') with decoy.",
            challenge_focus="Tests 'of <absent entity>' isolation without 'what is' wrapper.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Telemetry Relay is running Python 3.12.",
                    entity="telemetry_relay",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_rel",
                    source_type=HeldOutAuthority.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=t1,
                    expected_action="add_new",
                )
            ],
            query=HeldOutQuery(
                question="python version of phantom relay",
                as_of=t_now,
            ),
            expected_abstention=True,
            forbidden_event_ids=["e1"],
            forbidden_values=["3.12"],
            target_entity="phantom_relay",
            baseline_capability_note="Requires 'of <entity>' absent isolation.",
        ),
        HeldOutScenario(
            scenario_id="HO-36",
            category=HeldOutCategory.UNUSUAL_ENTITY_PHRASING,
            description="Imperative lowercase query ('tell me order queue batch size') with Mail Relay decoy.",
            challenge_focus="Tests imperative phrasing + multi-word lowercase entity without syntactic anchor.",
            events=[
                HeldOutEvent(
                    event_id="e1",
                    content="Order Queue's batch size is 250.",
                    entity="order_queue",
                    attribute="batch_size",
                    value="250",
                    source_id="ops_ord",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
                HeldOutEvent(
                    event_id="e2",
                    content="Mail Relay's batch size is 100.",
                    entity="mail_relay",
                    attribute="batch_size",
                    value="100",
                    source_id="ops_mail",
                    source_type=HeldOutAuthority.DOCUMENTATION,
                    timestamp=t1,
                    expected_action="add_new",
                ),
            ],
            query=HeldOutQuery(
                question="tell me order queue batch size",
                as_of=t_now,
            ),
            expected_relevant_event_ids=["e1"],
            expected_truth_values=["250"],
            forbidden_event_ids=["e2"],
            forbidden_values=["100"],
            target_entity="order_queue",
            baseline_capability_note="TF-IDF returns both batch size chunks.",
        ),
    ]

    cat_counts: dict[str, int] = {cat.value: 0 for cat in HeldOutCategory}
    for s in scenarios:
        cat_counts[s.category.value] += 1

    return HeldOutDataset(
        total_scenarios=len(scenarios),
        category_counts=cat_counts,
        scenarios=scenarios,
    )


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_frozen_heldout_checksum(path: Path = HELDOUT_JSON_PATH) -> str:
    """Verify frozen heldout JSON matches FROZEN_HELDOUT_SHA256; raise RuntimeError on mismatch."""
    if not path.exists():
        raise FileNotFoundError(f"Held-out dataset file not found: {path}")
    actual = compute_file_sha256(path)
    if actual != FROZEN_HELDOUT_SHA256:
        raise RuntimeError(
            f"Held-out dataset checksum mismatch! expected={FROZEN_HELDOUT_SHA256}, actual={actual}"
        )
    return actual


def load_heldout_dataset(path: Path = HELDOUT_JSON_PATH, *, verify_checksum: bool = True) -> HeldOutDataset:
    """Load and validate frozen held-out dataset JSON."""
    if verify_checksum:
        verify_frozen_heldout_checksum(path)
    return HeldOutDataset.model_validate_json(path.read_text(encoding="utf-8"))
