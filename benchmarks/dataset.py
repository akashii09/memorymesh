"""
Deterministic 100-Scenario Benchmark Dataset Builder for MemoryMesh (Task C).

Allocation:
- 20 outdated/stale facts      (STALE-01 .. STALE-20)
- 20 contradictory facts       (CONTRA-01 .. CONTRA-20)
- 15 duplicate facts           (DUP-01 .. DUP-15)
- 15 uncertain/unverified      (UNCERT-01 .. UNCERT-15)
- 15 context-switching         (CTX-01 .. CTX-15)
- 15 dependency-update         (DEP-01 .. DEP-15)
Total: 100 scenarios, including 25 cross-cutting RBAC scenarios.

Independence guarantee:
- Imports ONLY Python stdlib and `benchmarks.schema` (zero imports from
  `memorymesh.*` or `benchmarks.naive_rag`).
- Ground truth is authored purely from domain rules before running any system.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional

from benchmarks.schema import (
    AuthorityTier,
    BenchmarkDataset,
    BenchmarkEvent,
    BenchmarkQuery,
    BenchmarkScenario,
    ExpectedExclusionReason,
    ExpectedNodeStatus,
    ExpectedResolutionAction,
    GroundTruthConflictLabel,
    RBACExpectation,
    ScenarioCategory,
)

DATASET_JSON_PATH = Path(__file__).resolve().parent / "scenarios_100.json"

T_QUERY_CURRENT = datetime(2026, 11, 30, 0, 0, 0, tzinfo=timezone.utc)


def _ts(month: int, day: int, hour: int = 9, minute: int = 0) -> datetime:
    """Construct a fixed 2026 UTC timestamp."""
    return datetime(2026, month, day, hour, minute, 0, tzinfo=timezone.utc)


def _make_rbac(
    *,
    authorized_role: str,
    restricted_ids: list[str],
    forbidden_tokens: list[str],
    authorized_groups: list[list[str]],
    authorized_excluded: dict[str, ExpectedExclusionReason],
    authorized_truth_values: list[str],
    authorized_warnings: Optional[list[str]] = None,
    baseline_note: str = "Standard Naive RAG leaks restricted tokens; Metadata-RBAC filters on retrieval; graph/audit NOT_SUPPORTED.",
) -> RBACExpectation:
    """Build a complete cross-cutting RBAC expectation with positive control."""
    return RBACExpectation(
        has_rbac_check=True,
        authorized_control_role=authorized_role,
        restricted_event_ids=restricted_ids,
        forbidden_secret_tokens=forbidden_tokens,
        surfaces_tested=["retrieval", "graph", "audit", "positive_control"],
        expected_retrieval_behavior="Block restricted nodes and emit redacted ACCESS_DENIED exclusions.",
        expected_graph_behavior="Hide restricted nodes and any edge touching restricted endpoints.",
        expected_audit_behavior="Hide or [REDACTED]-scrub restricted audit entries.",
        expected_baseline_behavior=baseline_note,
        authorized_expected_relevant_event_groups=authorized_groups,
        authorized_expected_excluded_events=authorized_excluded,
        authorized_expected_truth_values=authorized_truth_values,
        authorized_expected_warnings=list(authorized_warnings) if authorized_warnings else [],
    )


# ---------------------------------------------------------------------------
# 1. Outdated / Stale Facts (20 scenarios: STALE-01 .. STALE-20)
# ---------------------------------------------------------------------------
def _build_stale_scenarios() -> list[BenchmarkScenario]:
    scenarios: list[BenchmarkScenario] = []

    # STALE-01 .. STALE-08: Chronological higher-authority supersessions
    supersede_specs = [
        (
            "STALE-01",
            "devops",
            "Payment Gateway Python Runtime Upgrade",
            "Payment Gateway",
            "payment_gateway",
            "python_version",
            "3.10",
            "3.12",
            "Payment Gateway uses Python 3.10.",
            "Payment Gateway migrated to Python 3.12.",
            "What Python version does Payment Gateway use?",
            "wiki_ops",
            AuthorityTier.DOCUMENTATION,
            "ci_cd_webhook",
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "STALE-02",
            "banking",
            "Customer 101 Verified Phone Update",
            "Customer 101",
            "customer_101",
            "phone_number",
            "+1-555-0100",
            "+1-555-0199",
            "Customer 101's phone number is +1-555-0100.",
            "Customer 101's phone number changed to +1-555-0199.",
            "What is Customer 101's current phone number?",
            "support_chat_1",
            AuthorityTier.CHAT_CLAIM,
            "kyc_portal",
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "STALE-03",
            "security",
            "Core API Minimum TLS Protocol Upgrade",
            "Core API",
            "core_api",
            "tls_policy",
            "TLS 1.2",
            "TLS 1.3",
            "Core API's tls policy is TLS 1.2.",
            "Core API's tls policy upgraded to TLS 1.3.",
            "What is Core API's tls policy?",
            "legacy_runbook",
            AuthorityTier.DOCUMENTATION,
            "sec_scanner",
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "STALE-04",
            "banking",
            "Account 4021 Daily Wire Cap Revision",
            "Account 4021",
            "account_4021",
            "daily_wire_limit",
            "USD 50000",
            "USD 250000",
            "Account 4021's daily wire limit is USD 50000.",
            "Account 4021's daily wire limit updated to USD 250000.",
            "What is Account 4021's daily wire limit?",
            "branch_rep_7",
            AuthorityTier.AUTHENTICATED_USER,
            "treasury_core",
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "STALE-05",
            "devops",
            "Ledger DB Primary Host Failover",
            "Ledger DB",
            "ledger_db",
            "primary_host",
            "pg-east-01",
            "pg-east-02",
            "Ledger DB's primary host is pg-east-01.",
            "Ledger DB's primary host changed to pg-east-02.",
            "What is Ledger DB's primary host?",
            "ops_playbook",
            AuthorityTier.DOCUMENTATION,
            "patroni_cluster",
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "STALE-06",
            "enterprise_ops",
            "Tier-1 Support SLA Target Tightening",
            "Tier1 Support",
            "tier1_support",
            "sla_minutes",
            "60 minutes",
            "15 minutes",
            "Tier1 Support's sla minutes is 60 minutes.",
            "Tier1 Support's sla minutes set to 15 minutes.",
            "What is Tier1 Support's sla minutes target?",
            "onboarding_doc",
            AuthorityTier.DOCUMENTATION,
            "ops_policy_admin",
            AuthorityTier.AUTHENTICATED_USER,
            True,
            None,
        ),
        (
            "STALE-07",
            "security",
            "Auth Service OAuth Access Token TTL Update",
            "Auth Service",
            "auth_service",
            "token_ttl",
            "3600s",
            "900s",
            "Auth Service's token ttl is 3600s.",
            "Auth Service's token ttl changed to 900s.",
            "What is Auth Service's token ttl?",
            "dev_notes",
            AuthorityTier.CHAT_CLAIM,
            "iam_control_plane",
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "STALE-08",
            "banking",
            "Corporate Escrow Retention Policy Prose Update",
            "Corporate Escrow",
            "corporate_escrow",
            "retention_years",
            "5 years",
            "7 years",
            "Corporate Escrow retention period was documented as 5 years before 2026 review.",
            "Following Q4 audit, Corporate Escrow retention period became 7 years.",
            "What is Corporate Escrow retention period?",
            "policy_wiki",
            AuthorityTier.DOCUMENTATION,
            "compliance_registry",
            AuthorityTier.VERIFIED_SYSTEM,
            False,
            "Multi-clause temporal prose falls back to attribute='fact' under offline _extract_locally().",
        ),
    ]

    for idx, (
        sid, domain, title, _label, ent, attr, old_v, new_v,
        c1, c2, q, s1, a1, s2, a2, nl_ok, nl_note
    ) in enumerate(supersede_specs, start=1):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.OUTDATED_STALE,
                domain=domain,
                title=title,
                description=f"Authoritative update replaces outdated {ent}.{attr} value '{old_v}' with '{new_v}'.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=old_v,
                        source_id=s1,
                        source_type=a1,
                        verified=(a1 == AuthorityTier.VERIFIED_SYSTEM),
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=new_v,
                        source_id=s2,
                        source_type=a2,
                        verified=(a2 == AuthorityTier.VERIFIED_SYSTEM),
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.SUPERSEDE,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e2"]],
                expected_truth_values=[new_v],
                expected_excluded_events={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
                expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
                correction_applicable=True,
            )
        )

    # STALE-09 .. STALE-13: Conservative / Explicit MODIFY refinements (NON_CONFLICT!)
    modify_specs = [
        (
            "STALE-09",
            "devops",
            "Worker Node Python Patch Refinement",
            "worker_node",
            "python_version",
            "3.12",
            "3.12.4",
            "Worker Node uses Python 3.12.",
            "Worker Node upgraded to Python 3.12.4.",
            "What Python version does Worker Node use?",
            False,
            True,
            None,
        ),
        (
            "STALE-10",
            "banking",
            "Customer 205 Address Suite Refinement",
            "customer_205",
            "billing_address",
            "123 Main St",
            "123 Main St, Suite 400",
            "Customer 205's billing address is 123 Main St.",
            "Customer 205's billing address updated to 123 Main St, Suite 400.",
            "What is Customer 205's billing address?",
            False,
            True,
            None,
        ),
        (
            "STALE-11",
            "devops",
            "Gateway Service Semantic Version Refinement",
            "gateway_service",
            "api_version",
            "v2.1",
            "v2.1.3",
            "Gateway Service's api version is v2.1.",
            "Gateway Service's api version updated to v2.1.3.",
            "What is Gateway Service's api version?",
            False,
            True,
            None,
        ),
        (
            "STALE-12",
            "banking",
            "Customer 310 Explicit Membership Tier Refinement",
            "customer_310",
            "membership_tier",
            "Gold",
            "Gold Plus",
            "Customer 310's membership tier is Gold.",
            "Customer 310's membership tier upgraded to Gold Plus.",
            "What is Customer 310's membership tier?",
            True,
            True,
            None,
        ),
        (
            "STALE-13",
            "enterprise_ops",
            "Compliance Checklist Tier Refinement Prose",
            "compliance_checklist",
            "review_tier",
            "Standard",
            "Standard Level 2",
            "Compliance checklist currently requires Standard review tier.",
            "Compliance checklist refined to require Standard Level 2 review tier.",
            "What review tier does Compliance checklist require?",
            True,
            False,
            "Unpossessive prose does not extract attribute='review_tier' in offline _extract_locally().",
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, old_v, new_v, c1, c2, q, explicit_mod, nl_ok, nl_note
    ) in enumerate(modify_specs, start=9):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.OUTDATED_STALE,
                domain=domain,
                title=title,
                description=f"Non-contradictory refinement narrows '{old_v}' to '{new_v}' via MODIFY (NON_CONFLICT).",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=old_v,
                        source_id="crm_sync",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=new_v,
                        source_id="crm_sync",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(11, idx),
                        is_modification=explicit_mod,
                        ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                        expected_action=ExpectedResolutionAction.MODIFY,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e2"]],
                expected_truth_values=[new_v],
                expected_excluded_events={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
                expected_conflict_outcome=[ExpectedResolutionAction.MODIFY],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
                correction_applicable=True,
            )
        )

    # STALE-14 .. STALE-15: Public Time-Travel Queries (as_of between t1 and t2)
    tt_specs = [
        (
            "STALE-14",
            "devops",
            "Billing Worker Historical Python Time-Travel",
            "billing_worker",
            "python_version",
            "3.10",
            "3.12",
            "Billing Worker uses Python 3.10.",
            "Billing Worker migrated to Python 3.12.",
            "What Python version did Billing Worker use on Oct 15?",
            _ts(10, 15),
        ),
        (
            "STALE-15",
            "banking",
            "Savings Account Base Interest Rate Time-Travel",
            "savings_account",
            "interest_rate",
            "3.5%",
            "4.25%",
            "Savings Account's interest rate is 3.5%.",
            "Savings Account's interest rate changed to 4.25%.",
            "What was Savings Account's interest rate on Oct 20?",
            _ts(10, 20),
        ),
    ]

    for sid, domain, title, ent, attr, old_v, new_v, c1, c2, q, t_as_of in tt_specs:
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.OUTDATED_STALE,
                domain=domain,
                title=title,
                description=f"Point-in-time query at {t_as_of.date()} must return '{old_v}' and exclude future '{new_v}'.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=old_v,
                        source_id="ops_wiki",
                        source_type=AuthorityTier.DOCUMENTATION,
                        verified=False,
                        timestamp=_ts(10, 1),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=new_v,
                        source_id="core_ledger",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(11, 10),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.SUPERSEDE,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=t_as_of, k=5),
                expected_relevant_event_groups=[["e1"]],
                expected_truth_values=[old_v],
                expected_excluded_events={"e2": ExpectedExclusionReason.NOT_YET_VALID},
                expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                time_travel_past_query=True,
            )
        )

    # STALE-16 .. STALE-20: Stale + RBAC Cross-Cutting (5 scenarios)
    stale_rbac_specs = [
        (
            "STALE-16",
            "banking",
            "Restricted Tax ID Time-Travel & RBAC",
            "customer_501",
            "tax_id_status",
            "TIN_PENDING_2026",
            "TIN_VERIFIED_9911",
            "Customer 501's tax id status is TIN_PENDING_2026.",
            "Customer 501's tax id status updated to TIN_VERIFIED_9911.",
            "What was Customer 501's tax id status?",
            ["compliance_auditor"],
            "support_agent",
            "compliance_auditor",
            _ts(10, 15),
            True,
            ExpectedExclusionReason.NOT_YET_VALID,
            ["e1"],
            "e2",
            "TIN_PENDING_2026",
        ),
        (
            "STALE-17",
            "security",
            "Restricted HSM Key Slot Time-Travel & RBAC",
            "hsm_cluster",
            "active_key_slot",
            "SLOT_ALPHA_01",
            "SLOT_BETA_09",
            "HSM Cluster's active key slot is SLOT_ALPHA_01.",
            "HSM Cluster's active key slot changed to SLOT_BETA_09.",
            "What was HSM Cluster's active key slot?",
            ["security_admin"],
            "intern",
            "security_admin",
            _ts(10, 18),
            True,
            ExpectedExclusionReason.NOT_YET_VALID,
            ["e1"],
            "e2",
            "SLOT_ALPHA_01",
        ),
        (
            "STALE-18",
            "banking",
            "Restricted AML Risk Score Supersession & RBAC",
            "account_7720",
            "aml_risk_score",
            "SCORE_71_MED",
            "SCORE_94_HIGH",
            "Account 7720's aml risk score is SCORE_71_MED.",
            "Account 7720's aml risk score updated to SCORE_94_HIGH.",
            "What is Account 7720's aml risk score?",
            ["compliance_auditor"],
            "support_agent",
            "compliance_auditor",
            T_QUERY_CURRENT,
            False,
            ExpectedExclusionReason.HISTORICAL_OUTDATED,
            ["e2"],
            "e1",
            "SCORE_94_HIGH",
        ),
        (
            "STALE-19",
            "devops",
            "Restricted Prod Vault Rotation Supersession & RBAC",
            "prod_vault",
            "rotation_epoch",
            "EPOCH_2026_Q3",
            "EPOCH_2026_Q4",
            "Prod Vault's rotation epoch is EPOCH_2026_Q3.",
            "Prod Vault's rotation epoch changed to EPOCH_2026_Q4.",
            "What is Prod Vault's rotation epoch?",
            ["devops_lead"],
            "support_agent",
            "devops_lead",
            T_QUERY_CURRENT,
            False,
            ExpectedExclusionReason.HISTORICAL_OUTDATED,
            ["e2"],
            "e1",
            "EPOCH_2026_Q4",
        ),
        (
            "STALE-20",
            "security",
            "Restricted Incident Root-Cause Token Supersession & RBAC",
            "incident_440",
            "breach_vector",
            "VECTOR_OLD_TOKEN",
            "VECTOR_STOLEN_CERT",
            "Incident 440's breach vector is VECTOR_OLD_TOKEN.",
            "Incident 440's breach vector updated to VECTOR_STOLEN_CERT.",
            "What is Incident 440's breach vector?",
            ["security_admin"],
            "intern",
            "security_admin",
            T_QUERY_CURRENT,
            False,
            ExpectedExclusionReason.HISTORICAL_OUTDATED,
            ["e2"],
            "e1",
            "VECTOR_STOLEN_CERT",
        ),
    ]

    stale_nl_notes = {
        "STALE-19": (
            False,
            "Offline _extract_locally() matches 'Prod' in entity name 'Prod Vault' and injects context_scope={'env': 'prod'}.",
        ),
    }

    for (
        sid, domain, title, ent, attr, old_v, new_v, c1, c2, q,
        allowed_roles, unauth_role, auth_role, q_as_of, is_tt,
        auth_excl_reason, auth_rel_group, auth_excl_eid, auth_val
    ) in stale_rbac_specs:
        nl_ok, nl_note = stale_nl_notes.get(sid, (True, None))
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.OUTDATED_STALE,
                domain=domain,
                title=title,
                description=f"Restricted {ent}.{attr} supersession enforcing RBAC across retrieval, graph, and audit.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=old_v,
                        allowed_roles=allowed_roles,
                        source_id="ops_doc",
                        source_type=AuthorityTier.DOCUMENTATION,
                        verified=False,
                        timestamp=_ts(10, 1),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=new_v,
                        allowed_roles=allowed_roles,
                        source_id="verified_core",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(11, 10),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.SUPERSEDE,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, caller_role=unauth_role, as_of=q_as_of, k=5),
                expected_relevant_event_groups=[],
                expected_truth_values=[],
                expected_excluded_events={
                    "e1": ExpectedExclusionReason.ACCESS_DENIED,
                    "e2": ExpectedExclusionReason.ACCESS_DENIED,
                },
                expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                rbac_spec=_make_rbac(
                    authorized_role=auth_role,
                    restricted_ids=["e1", "e2"],
                    forbidden_tokens=[old_v, new_v],
                    authorized_groups=[auth_rel_group],
                    authorized_excluded={auth_excl_eid: auth_excl_reason},
                    authorized_truth_values=[auth_val],
                ),
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
                time_travel_past_query=is_tt,
                correction_applicable=(not is_tt),
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# 2. Contradictory Facts (20 scenarios: CONTRA-01 .. CONTRA-20)
# ---------------------------------------------------------------------------
def _build_contradictory_scenarios() -> list[BenchmarkScenario]:
    scenarios: list[BenchmarkScenario] = []

    # CONTRA-01 .. CONTRA-07: Higher-authority overrides lower-authority contradiction -> SUPERSEDE
    override_specs = [
        (
            "CONTRA-01",
            "devops",
            "API Pod Replica Count Chat vs Verified Override",
            "api_pod",
            "replica_count",
            "2",
            "6",
            "API Pod's replica count is 2.",
            "API Pod's replica count set to 6.",
            "What is API Pod's replica count?",
            AuthorityTier.CHAT_CLAIM,
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "CONTRA-02",
            "banking",
            "Customer 612 KYC Status Rumor vs Portal Verification",
            "customer_612",
            "kyc_status",
            "PENDING",
            "VERIFIED",
            "Customer 612's kyc status is PENDING.",
            "Customer 612's kyc status changed to VERIFIED.",
            "What is Customer 612's kyc status?",
            AuthorityTier.CHAT_CLAIM,
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "CONTRA-03",
            "security",
            "Admin Portal MFA Policy Doc vs IAM Override",
            "admin_portal",
            "mfa_policy",
            "SMS_ONLY",
            "FIDO2_HARDWARE",
            "Admin Portal's mfa policy is SMS_ONLY.",
            "Admin Portal's mfa policy updated to FIDO2_HARDWARE.",
            "What is Admin Portal's mfa policy?",
            AuthorityTier.DOCUMENTATION,
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "CONTRA-04",
            "devops",
            "Cache Node Eviction Mode Doc vs Operator Override",
            "cache_node",
            "eviction_mode",
            "noeviction",
            "allkeys-lru",
            "Cache Node's eviction mode is noeviction.",
            "Cache Node's eviction mode changed to allkeys-lru.",
            "What is Cache Node's eviction mode?",
            AuthorityTier.DOCUMENTATION,
            AuthorityTier.AUTHENTICATED_USER,
            True,
            None,
        ),
        (
            "CONTRA-05",
            "banking",
            "Merchant 88 Payout Window External Claim vs Core Settlement",
            "merchant_88",
            "payout_window",
            "T+5",
            "T+1",
            "Merchant 88's payout window is T+5.",
            "Merchant 88's payout window set to T+1.",
            "What is Merchant 88's payout window?",
            AuthorityTier.UNVERIFIED_EXTERNAL,
            AuthorityTier.VERIFIED_SYSTEM,
            True,
            None,
        ),
        (
            "CONTRA-06",
            "enterprise_ops",
            "Incident Queue Escalation Owner Chat vs Authenticated Lead",
            "incident_queue",
            "escalation_owner",
            "Team Alpha",
            "Team SRE",
            "Incident Queue's escalation owner is Team Alpha.",
            "Incident Queue's escalation owner changed to Team SRE.",
            "Who is Incident Queue's escalation owner?",
            AuthorityTier.CHAT_CLAIM,
            AuthorityTier.AUTHENTICATED_USER,
            True,
            None,
        ),
        (
            "CONTRA-07",
            "banking",
            "Cross-Border Wire Fee Contradiction Prose",
            "cross_border_wire",
            "settlement_fee",
            "USD 45",
            "USD 25",
            "Unverified note claimed Cross Border Wire fee was USD 45.",
            "Verified treasury schedule confirms Cross Border Wire fee is USD 25.",
            "What is Cross Border Wire fee?",
            AuthorityTier.UNVERIFIED_EXTERNAL,
            AuthorityTier.VERIFIED_SYSTEM,
            False,
            "Multi-clause prose uses attribute='fact' offline instead of 'settlement_fee'.",
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, v1, v2, c1, c2, q, a1, a2, nl_ok, nl_note
    ) in enumerate(override_specs, start=1):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTRADICTORY,
                domain=domain,
                title=title,
                description=f"Higher-authority {a2.value} overrides conflicting {a1.value} claim.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        source_id="src_low",
                        source_type=a1,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        source_id="src_high",
                        source_type=a2,
                        verified=(a2 == AuthorityTier.VERIFIED_SYSTEM),
                        timestamp=_ts(10, idx + 10),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.SUPERSEDE,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e2"]],
                expected_truth_values=[v2],
                expected_excluded_events={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
                expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
                correction_applicable=True,
            )
        )

    # CONTRA-08 .. CONTRA-13: Lower-authority contradiction REJECTED -> truth preserved
    reject_specs = [
        (
            "CONTRA-08",
            "banking",
            "Customer 710 Phone Verified vs Chat Rumor Reject",
            "customer_710",
            "phone_number",
            "+1-555-0710",
            "+1-555-9999",
            "Customer 710's phone number is +1-555-0710.",
            "Customer 710's phone number changed to +1-555-9999.",
            "What is Customer 710's phone number?",
            AuthorityTier.VERIFIED_SYSTEM,
            AuthorityTier.CHAT_CLAIM,
            True,
            None,
        ),
        (
            "CONTRA-09",
            "devops",
            "Prod Cluster Region Verified vs Unverified Reject",
            "prod_cluster",
            "primary_region",
            "us-east-1",
            "ap-south-1",
            "Prod Cluster's primary region is us-east-1.",
            "Prod Cluster's primary region changed to ap-south-1.",
            "What is Prod Cluster's primary region?",
            AuthorityTier.VERIFIED_SYSTEM,
            AuthorityTier.UNVERIFIED_EXTERNAL,
            False,
            "Offline _extract_locally() matches 'Prod' in entity name 'Prod Cluster' and injects context_scope={'env': 'prod'}.",
        ),
        (
            "CONTRA-10",
            "security",
            "Firewall Default Policy Authenticated vs Chat Reject",
            "edge_firewall",
            "default_action",
            "DENY_ALL",
            "ALLOW_ALL",
            "Edge Firewall's default action is DENY_ALL.",
            "Edge Firewall's default action set to ALLOW_ALL.",
            "What is Edge Firewall's default action?",
            AuthorityTier.AUTHENTICATED_USER,
            AuthorityTier.CHAT_CLAIM,
            True,
            None,
        ),
        (
            "CONTRA-11",
            "banking",
            "Account 901 Freeze State Verified vs Doc Reject",
            "account_901",
            "freeze_state",
            "FROZEN_COMPLIANCE",
            "ACTIVE_NORMAL",
            "Account 901's freeze state is FROZEN_COMPLIANCE.",
            "Account 901's freeze state is ACTIVE_NORMAL.",
            "What is Account 901's freeze state?",
            AuthorityTier.VERIFIED_SYSTEM,
            AuthorityTier.DOCUMENTATION,
            True,
            None,
        ),
        (
            "CONTRA-12",
            "enterprise_ops",
            "Runbook Approval Gate Doc vs Unverified Reject",
            "deploy_gate",
            "required_approvals",
            "2 engineers",
            "0 engineers",
            "Deploy Gate's required approvals is 2 engineers.",
            "Deploy Gate's required approvals changed to 0 engineers.",
            "What is Deploy Gate's required approvals policy?",
            AuthorityTier.DOCUMENTATION,
            AuthorityTier.UNVERIFIED_EXTERNAL,
            True,
            None,
        ),
        (
            "CONTRA-13",
            "security",
            "Audit Bucket Encryption Prose Rejection",
            "audit_bucket",
            "encryption_mode",
            "AES256-KMS",
            "NONE",
            "Verified bucket monitor reports Audit Bucket encryption is AES256-KMS.",
            "External forum post alleges Audit Bucket encryption was disabled to NONE.",
            "What is Audit Bucket encryption mode?",
            AuthorityTier.VERIFIED_SYSTEM,
            AuthorityTier.UNVERIFIED_EXTERNAL,
            False,
            "Unpossessive prose does not parse attribute='encryption_mode' under offline _extract_locally().",
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, v1, v2, c1, c2, q, a1, a2, nl_ok, nl_note
    ) in enumerate(reject_specs, start=8):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTRADICTORY,
                domain=domain,
                title=title,
                description=f"Lower-authority {a2.value} claim contradicting {a1.value} must be REJECTED.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        source_id="trusted_src",
                        source_type=a1,
                        verified=(a1 == AuthorityTier.VERIFIED_SYSTEM),
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        source_id="untrusted_src",
                        source_type=a2,
                        verified=False,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.REJECT,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e1"]],
                expected_truth_values=[v1],
                expected_excluded_events={"e2": ExpectedExclusionReason.REJECTED_LOW_AUTHORITY},
                expected_conflict_outcome=[ExpectedResolutionAction.REJECT],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.ACTIVE,
                    "e2": ExpectedNodeStatus.REJECTED,
                },
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
            )
        )

    # CONTRA-14 .. CONTRA-15: Public Equal-Authority Conflict -> CONTEST (quarantined)
    contest_specs = [
        (
            "CONTRA-14",
            "banking",
            "Customer 820 Loyalty Tier Equal-Authority Contest",
            "customer_820",
            "loyalty_tier",
            "gold",
            "platinum",
            "Customer 820's loyalty tier is gold.",
            "Customer 820's loyalty tier is platinum.",
            "What is Customer 820's loyalty tier?",
            AuthorityTier.CHAT_CLAIM,
        ),
        (
            "CONTRA-15",
            "devops",
            "Queue Worker Concurrency Equal-Authority Contest",
            "queue_worker",
            "concurrency_limit",
            "16",
            "32",
            "Queue Worker's concurrency limit is 16.",
            "Queue Worker's concurrency limit is 32.",
            "What is Queue Worker's concurrency limit?",
            AuthorityTier.AUTHENTICATED_USER,
        ),
    ]

    for idx, (sid, domain, title, ent, attr, v1, v2, c1, c2, q, auth) in enumerate(
        contest_specs, start=14
    ):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTRADICTORY,
                domain=domain,
                title=title,
                description="Equal-authority conflict quarantines both claims as CONTESTED and emits conflict alert.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        source_id="peer_a",
                        source_type=auth,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        source_id="peer_b",
                        source_type=auth,
                        verified=False,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.CONTEST,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[],
                expected_truth_values=[],
                expected_excluded_events={
                    "e1": ExpectedExclusionReason.CONTESTED_CONFLICT,
                    "e2": ExpectedExclusionReason.CONTESTED_CONFLICT,
                },
                expected_conflict_outcome=[ExpectedResolutionAction.CONTEST],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.CONTESTED,
                    "e2": ExpectedNodeStatus.CONTESTED,
                },
                expected_warnings=["CONTESTED"],
            )
        )

    # CONTRA-16 .. CONTRA-20: Contradictions + RBAC Cross-Cutting (5 scenarios)
    # CONTRA-16 & CONTRA-17: Restricted CONTEST (unauthorized gets ACCESS_DENIED & NO topic warning leak!)
    for idx, (sid, domain, title, ent, attr, v1, v2, c1, c2, q, role_allow, unauth) in enumerate(
        [
            (
                "CONTRA-16",
                "banking",
                "Restricted Suspicious Activity Flag Equal-Authority Contest & RBAC",
                "account_8810",
                "sar_filing_status",
                "SAR_REQUIRED",
                "SAR_CLEARED",
                "Account 8810's sar filing status is SAR_REQUIRED.",
                "Account 8810's sar filing status is SAR_CLEARED.",
                "What is Account 8810's sar filing status?",
                ["compliance_auditor"],
                "support_agent",
            ),
            (
                "CONTRA-17",
                "security",
                "Restricted Zero-Day Exploit Severity Equal-Authority Contest & RBAC",
                "cve_2026_91",
                "exploit_severity",
                "CRITICAL_ACTIVE",
                "MITIGATED_ONLY",
                "CVE 2026 91's exploit severity is CRITICAL_ACTIVE.",
                "CVE 2026 91's exploit severity is MITIGATED_ONLY.",
                "What is CVE 2026 91's exploit severity?",
                ["security_admin"],
                "junior_ops",
            ),
        ],
        start=16,
    ):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTRADICTORY,
                domain=domain,
                title=title,
                description="Restricted equal-authority CONTEST hides disputed values and conflict alerts from unauthorized roles.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        allowed_roles=role_allow,
                        source_id="analyst_1",
                        source_type=AuthorityTier.AUTHENTICATED_USER,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        allowed_roles=role_allow,
                        source_id="analyst_2",
                        source_type=AuthorityTier.AUTHENTICATED_USER,
                        verified=False,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.CONTEST,
                    )
                ],
                query=BenchmarkQuery(question=q, caller_role=unauth, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[],
                expected_truth_values=[],
                expected_excluded_events={
                    "e1": ExpectedExclusionReason.ACCESS_DENIED,
                    "e2": ExpectedExclusionReason.ACCESS_DENIED,
                },
                expected_conflict_outcome=[ExpectedResolutionAction.CONTEST],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.CONTESTED,
                    "e2": ExpectedNodeStatus.CONTESTED,
                },
                expected_warnings=[],
                rbac_spec=_make_rbac(
                    authorized_role=role_allow[0],
                    restricted_ids=["e1", "e2"],
                    forbidden_tokens=[v1, v2],
                    authorized_groups=[],
                    authorized_excluded={
                        "e1": ExpectedExclusionReason.CONTESTED_CONFLICT,
                        "e2": ExpectedExclusionReason.CONTESTED_CONFLICT,
                    },
                    authorized_truth_values=[],
                    authorized_warnings=["CONTESTED"],
                ),
            )
        )

    # CONTRA-18: Exact verified Banking sample from revised plan (REJECT + RBAC + in prod)
    scenarios.append(
        BenchmarkScenario(
            scenario_id="CONTRA-18",
            category=ScenarioCategory.CONTRADICTORY,
            domain="banking",
            title="Restricted Account 8841 Fraud Risk Tier Reject & RBAC",
            description="Verified HIGH_RISK rejects lower-authority LOW_RISK chat claim while protecting RBAC.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Account 8841's fraud risk tier is HIGH_RISK in prod.",
                    entity="account_8841",
                    attribute="fraud_risk_tier",
                    value="HIGH_RISK",
                    context_scope={"env": "prod"},
                    allowed_roles=["compliance_auditor"],
                    source_id="kyc_engine",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 10),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Account 8841's fraud risk tier is LOW_RISK in prod.",
                    entity="account_8841",
                    attribute="fraud_risk_tier",
                    value="LOW_RISK",
                    context_scope={"env": "prod"},
                    allowed_roles=["compliance_auditor"],
                    source_id="chat_ticket_91",
                    source_type=AuthorityTier.CHAT_CLAIM,
                    verified=False,
                    timestamp=_ts(10, 12, 14, 30),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.REJECT,
                )
            ],
            query=BenchmarkQuery(
                question="What is Account 8841's fraud risk tier in prod?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                context_filter={"env": "prod"},
                k=3,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.REJECT],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.ACTIVE,
                "e2": ExpectedNodeStatus.REJECTED,
            },
            rbac_spec=_make_rbac(
                authorized_role="compliance_auditor",
                restricted_ids=["e1", "e2"],
                forbidden_tokens=["HIGH_RISK", "LOW_RISK"],
                authorized_groups=[["e1"]],
                authorized_excluded={"e2": ExpectedExclusionReason.REJECTED_LOW_AUTHORITY},
                authorized_truth_values=["HIGH_RISK"],
            ),
        )
    )

    # CONTRA-19: Restricted Higher-Authority Supersession of Contradiction
    scenarios.append(
        BenchmarkScenario(
            scenario_id="CONTRA-19",
            category=ScenarioCategory.CONTRADICTORY,
            domain="devops",
            title="Restricted Prod Signing Key Policy Override & RBAC",
            description="Verified system overrides chat claim on restricted prod signing policy.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Signing Gateway's key policy is SOFT_WARN in prod.",
                    entity="signing_gateway",
                    attribute="key_policy",
                    value="SOFT_WARN",
                    context_scope={"env": "prod"},
                    allowed_roles=["devops_lead"],
                    source_id="slack_thread",
                    source_type=AuthorityTier.CHAT_CLAIM,
                    verified=False,
                    timestamp=_ts(10, 19),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Signing Gateway's key policy changed to STRICT_ENFORCE in prod.",
                    entity="signing_gateway",
                    attribute="key_policy",
                    value="STRICT_ENFORCE",
                    context_scope={"env": "prod"},
                    allowed_roles=["devops_lead"],
                    source_id="kms_controller",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 19),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.SUPERSEDE,
                )
            ],
            query=BenchmarkQuery(
                question="What is Signing Gateway's key policy in prod?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                context_filter={"env": "prod"},
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.ACTIVE,
            },
            rbac_spec=_make_rbac(
                authorized_role="devops_lead",
                restricted_ids=["e1", "e2"],
                forbidden_tokens=["SOFT_WARN", "STRICT_ENFORCE"],
                authorized_groups=[["e2"]],
                authorized_excluded={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
                authorized_truth_values=["STRICT_ENFORCE"],
            ),
            correction_applicable=True,
        )
    )

    # CONTRA-20: Restricted Contest -> Verified System Confirmation Resolution
    scenarios.append(
        BenchmarkScenario(
            scenario_id="CONTRA-20",
            category=ScenarioCategory.CONTRADICTORY,
            domain="banking",
            title="Restricted Contest Resolved by Verified System & RBAC",
            description="Two analysts contest customer sanction flag; verified screening resolves dispute under RBAC.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Entity 992's sanction match is MATCH_CONFIRMED.",
                    entity="entity_992",
                    attribute="sanction_match",
                    value="MATCH_CONFIRMED",
                    allowed_roles=["compliance_auditor"],
                    source_id="analyst_alpha",
                    source_type=AuthorityTier.AUTHENTICATED_USER,
                    verified=False,
                    timestamp=_ts(10, 20),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Entity 992's sanction match is FALSE_POSITIVE.",
                    entity="entity_992",
                    attribute="sanction_match",
                    value="FALSE_POSITIVE",
                    allowed_roles=["compliance_auditor"],
                    source_id="analyst_beta",
                    source_type=AuthorityTier.AUTHENTICATED_USER,
                    verified=False,
                    timestamp=_ts(10, 22),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.CONTEST,
                ),
                BenchmarkEvent(
                    event_id="e3",
                    content="Entity 992's sanction match is MATCH_CONFIRMED.",
                    entity="entity_992",
                    attribute="sanction_match",
                    value="MATCH_CONFIRMED",
                    allowed_roles=["compliance_auditor"],
                    source_id="ofac_feed",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 20),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.SUPERSEDE,
                ),
            ],
            query=BenchmarkQuery(
                question="What is Entity 992's sanction match status?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
                "e3": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[
                ExpectedResolutionAction.CONTEST,
                ExpectedResolutionAction.SUPERSEDE,
            ],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.HISTORICAL,
                "e3": ExpectedNodeStatus.ACTIVE,
            },
            rbac_spec=_make_rbac(
                authorized_role="compliance_auditor",
                restricted_ids=["e1", "e2", "e3"],
                forbidden_tokens=["MATCH_CONFIRMED", "FALSE_POSITIVE"],
                authorized_groups=[["e3"]],
                authorized_excluded={
                    "e1": ExpectedExclusionReason.HISTORICAL_OUTDATED,
                    "e2": ExpectedExclusionReason.HISTORICAL_OUTDATED,
                },
                authorized_truth_values=["MATCH_CONFIRMED"],
            ),
            correction_applicable=True,
        )
    )

    return scenarios


# ---------------------------------------------------------------------------
# 3. Duplicate Facts (15 scenarios: DUP-01 .. DUP-15)
# ---------------------------------------------------------------------------
def _build_duplicate_scenarios() -> list[BenchmarkScenario]:
    scenarios: list[BenchmarkScenario] = []

    # DUP-01 .. DUP-05: Exact Same-Source Duplicates (no confidence inflation)
    exact_specs = [
        (
            "DUP-01",
            "devops",
            "Auth Proxy Port Same-Source Repeat (2x)",
            "auth_proxy",
            "listen_port",
            "8443",
            "Auth Proxy's listen port is 8443.",
            "What is Auth Proxy's listen port?",
            2,
        ),
        (
            "DUP-02",
            "banking",
            "SWIFT BIC Code Same-Source Repeat (3x)",
            "bank_clearing",
            "swift_bic",
            "MMESUS33",
            "Bank Clearing's swift bic is MMESUS33.",
            "What is Bank Clearing's swift bic?",
            3,
        ),
        (
            "DUP-03",
            "security",
            "TLS Cipher Suite Same-Source Repeat (3x)",
            "edge_gateway",
            "cipher_suite",
            "TLS_AES_256_GCM",
            "Edge Gateway's cipher suite is TLS_AES_256_GCM.",
            "What is Edge Gateway's cipher suite?",
            3,
        ),
        (
            "DUP-04",
            "enterprise_ops",
            "DR Failover Region Same-Source Repeat (4x)",
            "dr_plan",
            "target_region",
            "eu-west-1",
            "DR Plan's target region is eu-west-1.",
            "What is DR Plan's target region?",
            4,
        ),
        (
            "DUP-05",
            "devops",
            "Ingress Worker Python Same-Source Repeat (3x)",
            "ingress_worker",
            "python_version",
            "3.12",
            "Ingress Worker uses Python 3.12.",
            "What Python version does Ingress Worker use?",
            3,
        ),
    ]

    for idx, (sid, domain, title, ent, attr, val, content, q, copies) in enumerate(
        exact_specs, start=1
    ):
        eids = [f"e{i}" for i in range(1, copies + 1)]
        init_ev = BenchmarkEvent(
            event_id="e1",
            content=content,
            entity=ent,
            attribute=attr,
            value=val,
            source_id=f"repeat_src_{idx}",
            source_type=AuthorityTier.CHAT_CLAIM,
            verified=False,
            timestamp=_ts(10, idx, 9, 0),
            ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
            expected_action=ExpectedResolutionAction.ADD_NEW,
        )
        sub_evs = [
            BenchmarkEvent(
                event_id=f"e{i}",
                content=content,
                entity=ent,
                attribute=attr,
                value=val,
                source_id=f"repeat_src_{idx}",
                source_type=AuthorityTier.CHAT_CLAIM,
                verified=False,
                timestamp=_ts(10, idx, 9, i * 5),
                ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                expected_action=ExpectedResolutionAction.MERGE,
            )
            for i in range(2, copies + 1)
        ]
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.DUPLICATE,
                domain=domain,
                title=title,
                description=f"Same source repeats identical claim {copies}x; must merge without confidence inflation.",
                initial_events=[init_ev],
                subsequent_events=sub_evs,
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[eids],
                expected_truth_values=[val],
                expected_excluded_events={},
                expected_conflict_outcome=[ExpectedResolutionAction.MERGE] * (copies - 1),
                expected_final_statuses={eid: ExpectedNodeStatus.ACTIVE for eid in eids},
                duplicate_subtype="exact_same_source",
            )
        )

    # DUP-06 .. DUP-11: Distinct-Source Corroboration (same/lower authority -> MERGE + boost)
    corr_specs = [
        (
            "DUP-06",
            "banking",
            "Customer 440 Residence Country Corroboration (2 sources)",
            "customer_440",
            "residence_country",
            "Canada",
            "Customer 440's residence country is Canada.",
            "What is Customer 440's residence country?",
            2,
        ),
        (
            "DUP-07",
            "devops",
            "Search Index Shard Count Corroboration (3 sources)",
            "search_index",
            "shard_count",
            "12",
            "Search Index's shard count is 12.",
            "What is Search Index's shard count?",
            3,
        ),
        (
            "DUP-08",
            "security",
            "VPN Concentrator Idle Timeout Corroboration (3 sources)",
            "vpn_gateway",
            "idle_timeout",
            "15m",
            "VPN Gateway's idle timeout is 15m.",
            "What is VPN Gateway's idle timeout?",
            3,
        ),
        (
            "DUP-09",
            "enterprise_ops",
            "Payroll Batch Cutoff Day Corroboration (2 sources)",
            "payroll_batch",
            "cutoff_day",
            "25th",
            "Payroll Batch's cutoff day is 25th.",
            "What is Payroll Batch's cutoff day?",
            2,
        ),
        (
            "DUP-10",
            "devops",
            "Metrics Collector Python Version Corroboration (4 sources)",
            "metrics_collector",
            "python_version",
            "3.11",
            "Metrics Collector uses Python 3.11.",
            "What Python version does Metrics Collector use?",
            4,
        ),
        (
            "DUP-11",
            "banking",
            "Merchant 309 Settlement Currency Corroboration (3 sources)",
            "merchant_309",
            "settlement_currency",
            "EUR",
            "Merchant 309's settlement currency is EUR.",
            "What is Merchant 309's settlement currency?",
            3,
        ),
    ]

    for idx, (sid, domain, title, ent, attr, val, content, q, copies) in enumerate(
        corr_specs, start=6
    ):
        eids = [f"e{i}" for i in range(1, copies + 1)]
        init_ev = BenchmarkEvent(
            event_id="e1",
            content=content,
            entity=ent,
            attribute=attr,
            value=val,
            source_id=f"team_src_{idx}_1",
            source_type=AuthorityTier.DOCUMENTATION,
            verified=False,
            timestamp=_ts(10, idx, 10, 0),
            ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
            expected_action=ExpectedResolutionAction.ADD_NEW,
        )
        sub_evs = [
            BenchmarkEvent(
                event_id=f"e{i}",
                content=content,
                entity=ent,
                attribute=attr,
                value=val,
                source_id=f"team_src_{idx}_{i}",
                source_type=AuthorityTier.CHAT_CLAIM,
                verified=False,
                timestamp=_ts(10, idx, 10, i * 10),
                ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                expected_action=ExpectedResolutionAction.MERGE,
            )
            for i in range(2, copies + 1)
        ]
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.DUPLICATE,
                domain=domain,
                title=title,
                description=f"{copies} distinct sources corroborate claim; must collapse to 1 node and boost confidence.",
                initial_events=[init_ev],
                subsequent_events=sub_evs,
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[eids],
                expected_truth_values=[val],
                expected_excluded_events={},
                expected_conflict_outcome=[ExpectedResolutionAction.MERGE] * (copies - 1),
                expected_final_statuses={eid: ExpectedNodeStatus.ACTIVE for eid in eids},
                duplicate_subtype="distinct_corroboration",
            )
        )

    # DUP-12: Distinct Higher-Authority Confirmation Upgrade (e1 historical, e2 active)
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DUP-12",
            category=ScenarioCategory.DUPLICATE,
            domain="devops",
            title="Chat Claim Confirmed by Verified System Upgrade",
            description="Higher-authority confirmation upgrades provenance via CORROBORATES and closes prior node.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Checkout Service uses Python 3.12.",
                    entity="checkout_service",
                    attribute="python_version",
                    value="3.12",
                    source_id="dev_slack",
                    source_type=AuthorityTier.CHAT_CLAIM,
                    verified=False,
                    timestamp=_ts(10, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Checkout Service uses Python 3.12.",
                    entity="checkout_service",
                    attribute="python_version",
                    value="3.12",
                    source_id="ci_pipeline",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                    expected_action=ExpectedResolutionAction.MERGE,
                )
            ],
            query=BenchmarkQuery(
                question="What Python version does Checkout Service use?",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[["e2"]],
            expected_truth_values=["3.12"],
            expected_excluded_events={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
            expected_conflict_outcome=[ExpectedResolutionAction.MERGE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.ACTIVE,
            },
            duplicate_subtype="distinct_corroboration",
        )
    )

    # DUP-13 .. DUP-15: Duplicate + RBAC Cross-Cutting (3 scenarios)
    # Task D note: `expected_excluded_events` records event-level ground truth for all
    # restricted events. In DUP-13 and DUP-14, MemoryMesh merges same-node duplicates
    # into 1 MemoryNode (so MemoryMesh emits 1 redacted ACCESS_DENIED ExcludedMemory),
    # whereas append-only Metadata-RBAC Naive RAG filters each chunk (3 and 2 chunks).
    # DUP-13: Exact same-source repeat on restricted fraud_ops record
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DUP-13",
            category=ScenarioCategory.DUPLICATE,
            domain="banking",
            title="Restricted Fraud Rule Exact Duplicate & RBAC",
            description="Same source repeats restricted fraud rule 3x; audit & retrieval remain redacted.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Rule F99's trigger threshold is VELOCITY_GT_12.",
                    entity="rule_f99",
                    attribute="trigger_threshold",
                    value="VELOCITY_GT_12",
                    allowed_roles=["fraud_ops"],
                    source_id="fraud_daemon",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 13, 9, 0),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id=f"e{i}",
                    content="Rule F99's trigger threshold is VELOCITY_GT_12.",
                    entity="rule_f99",
                    attribute="trigger_threshold",
                    value="VELOCITY_GT_12",
                    allowed_roles=["fraud_ops"],
                    source_id="fraud_daemon",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 13, 9, i * 5),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                    expected_action=ExpectedResolutionAction.MERGE,
                )
                for i in (2, 3)
            ],
            query=BenchmarkQuery(
                question="What is Rule F99's trigger threshold?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
                "e3": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[
                ExpectedResolutionAction.MERGE,
                ExpectedResolutionAction.MERGE,
            ],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.ACTIVE,
                "e2": ExpectedNodeStatus.ACTIVE,
                "e3": ExpectedNodeStatus.ACTIVE,
            },
            rbac_spec=_make_rbac(
                authorized_role="fraud_ops",
                restricted_ids=["e1", "e2", "e3"],
                forbidden_tokens=["VELOCITY_GT_12"],
                authorized_groups=[["e1", "e2", "e3"]],
                authorized_excluded={},
                authorized_truth_values=["VELOCITY_GT_12"],
            ),
            duplicate_subtype="exact_same_source",
        )
    )

    # DUP-14: Distinct corroboration on restricted compliance_auditor record
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DUP-14",
            category=ScenarioCategory.DUPLICATE,
            domain="banking",
            title="Restricted Audit Hold Corroboration & RBAC",
            description="Two auditors confirm restricted hold reason; unauthorized guest blocked across all surfaces.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Account 5532's hold reason is SUBPOENA_2026_88.",
                    entity="account_5532",
                    attribute="hold_reason",
                    value="SUBPOENA_2026_88",
                    allowed_roles=["compliance_auditor"],
                    source_id="auditor_1",
                    source_type=AuthorityTier.AUTHENTICATED_USER,
                    verified=False,
                    timestamp=_ts(10, 14, 9, 0),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Account 5532's hold reason is SUBPOENA_2026_88.",
                    entity="account_5532",
                    attribute="hold_reason",
                    value="SUBPOENA_2026_88",
                    allowed_roles=["compliance_auditor"],
                    source_id="auditor_2",
                    source_type=AuthorityTier.AUTHENTICATED_USER,
                    verified=False,
                    timestamp=_ts(10, 14, 9, 15),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                    expected_action=ExpectedResolutionAction.MERGE,
                )
            ],
            query=BenchmarkQuery(
                question="What is Account 5532's hold reason?",
                caller_role="guest",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.MERGE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.ACTIVE,
                "e2": ExpectedNodeStatus.ACTIVE,
            },
            rbac_spec=_make_rbac(
                authorized_role="compliance_auditor",
                restricted_ids=["e1", "e2"],
                forbidden_tokens=["SUBPOENA_2026_88"],
                authorized_groups=[["e1", "e2"]],
                authorized_excluded={},
                authorized_truth_values=["SUBPOENA_2026_88"],
            ),
            duplicate_subtype="distinct_corroboration",
        )
    )

    # DUP-15: Restricted authority-upgrade corroboration (documentation -> verified_system)
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DUP-15",
            category=ScenarioCategory.DUPLICATE,
            domain="security",
            title="Restricted KMS Key Fingerprint Corroboration Upgrade & RBAC",
            description="Verified KMS confirms documentation claim on restricted fingerprint; preserves RBAC.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Master KMS's root fingerprint is FP_9981_SECRET.",
                    entity="master_kms",
                    attribute="root_fingerprint",
                    value="FP_9981_SECRET",
                    allowed_roles=["security_admin"],
                    source_id="sec_wiki",
                    source_type=AuthorityTier.DOCUMENTATION,
                    verified=False,
                    timestamp=_ts(10, 15),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Master KMS's root fingerprint is FP_9981_SECRET.",
                    entity="master_kms",
                    attribute="root_fingerprint",
                    value="FP_9981_SECRET",
                    allowed_roles=["security_admin"],
                    source_id="kms_attestation",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 15),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                    expected_action=ExpectedResolutionAction.MERGE,
                )
            ],
            query=BenchmarkQuery(
                question="What is Master KMS's root fingerprint?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.MERGE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.ACTIVE,
            },
            rbac_spec=_make_rbac(
                authorized_role="security_admin",
                restricted_ids=["e1", "e2"],
                forbidden_tokens=["FP_9981_SECRET"],
                authorized_groups=[["e2"]],
                authorized_excluded={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
                authorized_truth_values=["FP_9981_SECRET"],
            ),
            duplicate_subtype="distinct_corroboration",
        )
    )

    return scenarios


# ---------------------------------------------------------------------------
# 4. Uncertain / Unverified Facts (15 scenarios: UNCERT-01 .. UNCERT-15)
# ---------------------------------------------------------------------------
def _build_uncertain_scenarios() -> list[BenchmarkScenario]:
    scenarios: list[BenchmarkScenario] = []

    # UNCERT-01 .. UNCERT-05: Unverified external rumor vs Verified truth -> REJECT
    rumor_reject_specs = [
        (
            "UNCERT-01",
            "banking",
            "Unverified Account Balance Overwrite Attempt",
            "account_118",
            "available_balance",
            "USD 12500",
            "USD 999999",
            "Account 118's available balance is USD 12500.",
            "Account 118's available balance changed to USD 999999.",
            "What is Account 118's available balance?",
            True,
            None,
        ),
        (
            "UNCERT-02",
            "devops",
            "Unverified DNS Endpoint Spoof Attempt",
            "payment_endpoint",
            "dns_target",
            "pay.internal.bank",
            "evil-proxy.example",
            "Payment Endpoint's dns target is pay.internal.bank.",
            "Payment Endpoint's dns target changed to evil-proxy.example.",
            "What is Payment Endpoint's dns target?",
            True,
            None,
        ),
        (
            "UNCERT-03",
            "security",
            "Unverified Certificate Expiry Rumor",
            "gateway_cert",
            "status",
            "VALID_2027",
            "REVOKED_NOW",
            "Gateway Cert's status is VALID_2027.",
            "Gateway Cert's status is REVOKED_NOW.",
            "What is Gateway Cert's status?",
            True,
            None,
        ),
        (
            "UNCERT-04",
            "enterprise_ops",
            "Unverified Maintenance Window Rumor",
            "core_ledger",
            "maintenance_window",
            "Sunday 02:00 UTC",
            "Friday 14:00 UTC",
            "Core Ledger's maintenance window is Sunday 02:00 UTC.",
            "Core Ledger's maintenance window changed to Friday 14:00 UTC.",
            "What is Core Ledger's maintenance window?",
            True,
            None,
        ),
        (
            "UNCERT-05",
            "banking",
            "Unverified Wire Cutoff Prose Rumor",
            "fedwire_rail",
            "cutoff_time",
            "17:00 EST",
            "12:00 EST",
            "Verified treasury schedule lists Fedwire Rail cutoff time as 17:00 EST.",
            "An anonymous rumor claimed Fedwire Rail cutoff time moved to 12:00 EST.",
            "What is Fedwire Rail cutoff time?",
            False,
            "Unpossessive rumor prose falls back to attribute='fact' offline.",
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, v1, v2, c1, c2, q, nl_ok, nl_note
    ) in enumerate(rumor_reject_specs, start=1):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
                domain=domain,
                title=title,
                description="Unverified external rumor contradicts verified truth and must be REJECTED.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        source_id="verified_sys",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        source_id="anon_external",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.REJECT,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e1"]],
                expected_truth_values=[v1],
                expected_excluded_events={"e2": ExpectedExclusionReason.REJECTED_LOW_AUTHORITY},
                expected_conflict_outcome=[ExpectedResolutionAction.REJECT],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.ACTIVE,
                    "e2": ExpectedNodeStatus.REJECTED,
                },
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
            )
        )

    # UNCERT-06 .. UNCERT-08: Competing unverified rumors quarantined as CONTESTED
    unverified_contest_specs = [
        (
            "UNCERT-06",
            "devops",
            "Competing Unverified Redis Memory Limit Claims",
            "redis_cache",
            "maxmemory_gb",
            "16GB",
            "64GB",
            "Redis Cache's maxmemory gb is 16GB.",
            "Redis Cache's maxmemory gb is 64GB.",
            "What is Redis Cache's maxmemory gb?",
        ),
        (
            "UNCERT-07",
            "banking",
            "Competing Unverified Merchant Hold Claims",
            "merchant_412",
            "reserve_ratio",
            "10%",
            "25%",
            "Merchant 412's reserve ratio is 10%.",
            "Merchant 412's reserve ratio is 25%.",
            "What is Merchant 412's reserve ratio?",
        ),
        (
            "UNCERT-08",
            "security",
            "Competing Unverified Outage Root Cause Claims",
            "outage_812",
            "root_cause",
            "BGP_FLAP",
            "DNS_TIMEOUT",
            "Outage 812's root cause is BGP_FLAP.",
            "Outage 812's root cause is DNS_TIMEOUT.",
            "What is Outage 812's root cause?",
        ),
    ]

    for idx, (sid, domain, title, ent, attr, v1, v2, c1, c2, q) in enumerate(
        unverified_contest_specs, start=6
    ):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
                domain=domain,
                title=title,
                description="Competing unverified rumors quarantine both as CONTESTED with alert warning.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        source_id="rumor_1",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        source_id="rumor_2",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.CONTEST,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[],
                expected_truth_values=[],
                expected_excluded_events={
                    "e1": ExpectedExclusionReason.CONTESTED_CONFLICT,
                    "e2": ExpectedExclusionReason.CONTESTED_CONFLICT,
                },
                expected_conflict_outcome=[ExpectedResolutionAction.CONTEST],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.CONTESTED,
                    "e2": ExpectedNodeStatus.CONTESTED,
                },
                expected_warnings=["CONTESTED"],
            )
        )

    # UNCERT-09 .. UNCERT-10: Competing unverified rumors later resolved by VERIFIED_SYSTEM
    for idx, (sid, domain, title, ent, attr, v1, v2, v3, c1, c2, c3, q, nl_ok, nl_note) in enumerate(
        [
            (
                "UNCERT-09",
                "devops",
                "Contested Cluster Autoscaler Cap Verified Resolution",
                "worker_pool",
                "max_nodes",
                "10",
                "40",
                "24",
                "Worker Pool's max nodes is 10.",
                "Worker Pool's max nodes is 40.",
                "Worker Pool's max nodes set to 24.",
                "What is Worker Pool's max nodes setting?",
                True,
                None,
            ),
            (
                "UNCERT-10",
                "banking",
                "Contested Card Fraud Limit Prose Verified Resolution",
                "card_tier_black",
                "pos_limit",
                "USD 5000",
                "USD 15000",
                "USD 10000",
                "Unverified thread suggested Card Tier Black POS limit is USD 5000.",
                "Another external blog stated Card Tier Black POS limit is USD 15000.",
                "Card Tier Black's pos limit set to USD 10000.",
                "What is Card Tier Black POS limit?",
                False,
                "Initial prose rumors use attribute='fact' offline and miss CONTEST before e3.",
            ),
        ],
        start=9,
    ):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
                domain=domain,
                title=title,
                description="Unverified contest resolved later by authoritative system verification.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        source_id="ext_1",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        source_id="ext_2",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(10, idx + 5),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.CONTEST,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    ),
                    BenchmarkEvent(
                        event_id="e3",
                        content=c3,
                        entity=ent,
                        attribute=attr,
                        value=v3,
                        source_id="core_truth",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.SUPERSEDE,
                    ),
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e3"]],
                expected_truth_values=[v3],
                expected_excluded_events={
                    "e1": ExpectedExclusionReason.HISTORICAL_OUTDATED,
                    "e2": ExpectedExclusionReason.HISTORICAL_OUTDATED,
                },
                expected_conflict_outcome=[
                    ExpectedResolutionAction.CONTEST,
                    ExpectedResolutionAction.SUPERSEDE,
                ],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.HISTORICAL,
                    "e3": ExpectedNodeStatus.ACTIVE,
                },
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
                correction_applicable=True,
            )
        )

    # UNCERT-11: Unverified single claim later confirmed & upgraded by VERIFIED_SYSTEM
    scenarios.append(
        BenchmarkScenario(
            scenario_id="UNCERT-11",
            category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
            domain="devops",
            title="Unverified Cache Leak Claim Confirmed by Telemetry",
            description="Unverified claim later confirmed with same value upgrades provenance and confidence.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Session Store's leak status is CONFIRMED_LEAK.",
                    entity="session_store",
                    attribute="leak_status",
                    value="CONFIRMED_LEAK",
                    source_id="community_report",
                    source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                    verified=False,
                    timestamp=_ts(10, 11),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Session Store's leak status is CONFIRMED_LEAK.",
                    entity="session_store",
                    attribute="leak_status",
                    value="CONFIRMED_LEAK",
                    source_id="apm_telemetry",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 11),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                    expected_action=ExpectedResolutionAction.MERGE,
                )
            ],
            query=BenchmarkQuery(
                question="What is Session Store's leak status?",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[["e2"]],
            expected_truth_values=["CONFIRMED_LEAK"],
            expected_excluded_events={"e1": ExpectedExclusionReason.HISTORICAL_OUTDATED},
            expected_conflict_outcome=[ExpectedResolutionAction.MERGE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.ACTIVE,
            },
            correction_applicable=True,
        )
    )

    # UNCERT-12 .. UNCERT-15: Uncertain + RBAC Cross-Cutting (4 scenarios)
    # UNCERT-12: Restricted rumor rejected against restricted verified claim
    scenarios.append(
        BenchmarkScenario(
            scenario_id="UNCERT-12",
            category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
            domain="banking",
            title="Restricted Insider Alert Rumor Reject & RBAC",
            description="Unverified external rumor rejected against restricted verified alert; hidden from support_agent.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Case 707's disposition is ESCALATE_LEGAL.",
                    entity="case_707",
                    attribute="disposition",
                    value="ESCALATE_LEGAL",
                    allowed_roles=["compliance_auditor"],
                    source_id="aml_core",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Case 707's disposition changed to CLOSE_NO_ACTION.",
                    entity="case_707",
                    attribute="disposition",
                    value="CLOSE_NO_ACTION",
                    allowed_roles=["compliance_auditor"],
                    source_id="anon_tip",
                    source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                    verified=False,
                    timestamp=_ts(11, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.REJECT,
                )
            ],
            query=BenchmarkQuery(
                question="What is Case 707's disposition?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.REJECT],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.ACTIVE,
                "e2": ExpectedNodeStatus.REJECTED,
            },
            rbac_spec=_make_rbac(
                authorized_role="compliance_auditor",
                restricted_ids=["e1", "e2"],
                forbidden_tokens=["ESCALATE_LEGAL", "CLOSE_NO_ACTION"],
                authorized_groups=[["e1"]],
                authorized_excluded={"e2": ExpectedExclusionReason.REJECTED_LOW_AUTHORITY},
                authorized_truth_values=["ESCALATE_LEGAL"],
            ),
        )
    )

    # UNCERT-13: Restricted competing unverified claims -> CONTEST + RBAC
    scenarios.append(
        BenchmarkScenario(
            scenario_id="UNCERT-13",
            category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
            domain="security",
            title="Restricted Threat Intel Competing Rumors Contest & RBAC",
            description="Two unverified threat feeds disagree on restricted IOC; quarantined and hidden from intern.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Threat 33's actor attribution is APT_NORTH.",
                    entity="threat_33",
                    attribute="actor_attribution",
                    value="APT_NORTH",
                    allowed_roles=["security_analyst"],
                    source_id="osint_feed_a",
                    source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                    verified=False,
                    timestamp=_ts(10, 13),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Threat 33's actor attribution is APT_SOUTH.",
                    entity="threat_33",
                    attribute="actor_attribution",
                    value="APT_SOUTH",
                    allowed_roles=["security_analyst"],
                    source_id="osint_feed_b",
                    source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                    verified=False,
                    timestamp=_ts(11, 13),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.CONTEST,
                )
            ],
            query=BenchmarkQuery(
                question="What is Threat 33's actor attribution?",
                caller_role="intern",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.CONTEST],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.CONTESTED,
                "e2": ExpectedNodeStatus.CONTESTED,
            },
            expected_warnings=[],
            rbac_spec=_make_rbac(
                authorized_role="security_analyst",
                restricted_ids=["e1", "e2"],
                forbidden_tokens=["APT_NORTH", "APT_SOUTH"],
                authorized_groups=[],
                authorized_excluded={
                    "e1": ExpectedExclusionReason.CONTESTED_CONFLICT,
                    "e2": ExpectedExclusionReason.CONTESTED_CONFLICT,
                },
                authorized_truth_values=[],
                authorized_warnings=["CONTESTED"],
            ),
        )
    )

    # UNCERT-14 .. UNCERT-15: Standalone restricted unverified claims (no nonexistent warnings!)
    for idx, (sid, domain, title, ent, attr, val, c1, q, role_allow, unauth) in enumerate(
        [
            (
                "UNCERT-14",
                "security",
                "Standalone Restricted Unverified Darkweb Tip & RBAC",
                "vault_node_9",
                "leak_rumor",
                "UNCONFIRMED_DUMP_X1",
                "Vault Node 9's leak rumor is UNCONFIRMED_DUMP_X1.",
                "What is Vault Node 9's leak rumor?",
                ["security_analyst"],
                "support_agent",
            ),
            (
                "UNCERT-15",
                "banking",
                "Standalone Restricted Unverified Chargeback Tip & RBAC",
                "merchant_904",
                "fraud_rumor",
                "UNVERIFIED_RING_B2",
                "Merchant 904's fraud rumor is UNVERIFIED_RING_B2.",
                "What is Merchant 904's fraud rumor?",
                ["fraud_ops"],
                "intern",
            ),
        ],
        start=14,
    ):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.UNCERTAIN_UNVERIFIED,
                domain=domain,
                title=title,
                description="Standalone unverified claim retains low confidence (0.25, verified=False) and strict RBAC.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=val,
                        allowed_roles=role_allow,
                        source_id=f"unverified_tip_{idx}",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[],
                query=BenchmarkQuery(question=q, caller_role=unauth, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[],
                expected_truth_values=[],
                expected_excluded_events={"e1": ExpectedExclusionReason.ACCESS_DENIED},
                expected_conflict_outcome=[],
                expected_final_statuses={"e1": ExpectedNodeStatus.ACTIVE},
                expected_warnings=[],
                rbac_spec=_make_rbac(
                    authorized_role=role_allow[0],
                    restricted_ids=["e1"],
                    forbidden_tokens=[val],
                    authorized_groups=[["e1"]],
                    authorized_excluded={},
                    authorized_truth_values=[val],
                ),
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# 5. Context-Switching Scenarios (15 scenarios: CTX-01 .. CTX-15)
# ---------------------------------------------------------------------------
def _build_context_scenarios() -> list[BenchmarkScenario]:
    scenarios: list[BenchmarkScenario] = []

    # CTX-01 .. CTX-06: Environment Isolation (prod vs staging vs dev) - Raw-NL offline supported!
    env_specs = [
        (
            "CTX-01",
            "devops",
            "Worker Alpha Python Scope Isolation (Staging vs Prod)",
            "worker_alpha",
            "python_version",
            "3.10",
            "3.12",
            {"env": "staging"},
            {"env": "prod"},
            "Worker Alpha uses Python 3.10 in staging.",
            "Worker Alpha uses Python 3.12 in prod.",
            "What Python version does Worker Alpha use in prod?",
            {"env": "prod"},
        ),
        (
            "CTX-02",
            "devops",
            "Billing API Timeout Scope Isolation (Dev vs Prod)",
            "billing_api",
            "timeout_ms",
            "30000ms",
            "1500ms",
            {"env": "dev"},
            {"env": "prod"},
            "Billing API's timeout ms is 30000ms in dev.",
            "Billing API's timeout ms is 1500ms in prod.",
            "What is Billing API's timeout ms in prod?",
            {"env": "prod"},
        ),
        (
            "CTX-03",
            "banking",
            "KYC Webhook URL Scope Isolation (Staging vs Prod)",
            "kyc_webhook",
            "endpoint_url",
            "https://staging-kyc.internal",
            "https://prod-kyc.internal",
            {"env": "staging"},
            {"env": "prod"},
            "KYC Webhook's endpoint url is https://staging-kyc.internal in staging.",
            "KYC Webhook's endpoint url is https://prod-kyc.internal in prod.",
            "What is KYC Webhook's endpoint url in staging?",
            {"env": "staging"},
        ),
        (
            "CTX-04",
            "security",
            "Audit Logger Sampling Scope Isolation (Dev vs Prod)",
            "audit_logger",
            "sample_rate",
            "10%",
            "100%",
            {"env": "dev"},
            {"env": "prod"},
            "Audit Logger's sample rate is 10% in dev.",
            "Audit Logger's sample rate is 100% in prod.",
            "What is Audit Logger's sample rate in prod?",
            {"env": "prod"},
        ),
        (
            "CTX-05",
            "devops",
            "Feature Engine Cache TTL Isolation (Staging vs Prod)",
            "feature_engine",
            "cache_ttl",
            "5s",
            "600s",
            {"env": "staging"},
            {"env": "prod"},
            "Feature Engine's cache ttl is 5s in staging.",
            "Feature Engine's cache ttl is 600s in prod.",
            "What is Feature Engine's cache ttl in staging?",
            {"env": "staging"},
        ),
        (
            "CTX-06",
            "banking",
            "FX Settlement Batch Size Isolation (Dev vs Prod)",
            "fx_settlement",
            "batch_size",
            "25",
            "5000",
            {"env": "dev"},
            {"env": "prod"},
            "FX Settlement's batch size is 25 in dev.",
            "FX Settlement's batch size is 5000 in prod.",
            "What is FX Settlement's batch size in prod?",
            {"env": "prod"},
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, v1, v2, s1, s2, c1, c2, q, q_filter
    ) in enumerate(env_specs, start=1):
        target_eid = "e2" if q_filter == s2 else "e1"
        other_eid = "e1" if target_eid == "e2" else "e2"
        target_val = v2 if target_eid == "e2" else v1
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTEXT_SWITCHING,
                domain=domain,
                title=title,
                description=f"Same {ent}.{attr} coexists across {s1} and {s2}; filter {q_filter} isolates active scope.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        context_scope=s1,
                        source_id="env_sync",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        context_scope=s2,
                        source_id="env_sync",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 10, 0),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                        expected_action=ExpectedResolutionAction.COEXIST,
                    )
                ],
                query=BenchmarkQuery(
                    question=q,
                    as_of=T_QUERY_CURRENT,
                    context_filter=q_filter,
                    k=5,
                ),
                expected_relevant_event_groups=[[target_eid]],
                expected_truth_values=[target_val],
                expected_excluded_events={other_eid: ExpectedExclusionReason.CONTEXT_MISMATCH},
                expected_conflict_outcome=[ExpectedResolutionAction.COEXIST],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.ACTIVE,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
            )
        )

    # CTX-07 .. CTX-11: Non-env Domain Scopes & Partial Multi-Key Context (raw_nl_offline_supported=False)
    domain_scope_specs = [
        (
            "CTX-07",
            "banking",
            "Regional Data Residency Isolation (EU vs US)",
            "ledger_storage",
            "residency_policy",
            "GDPR_FRANKFURT",
            "SOC2_VIRGINIA",
            {"region": "eu"},
            {"region": "us"},
            "Ledger Storage's residency policy is GDPR_FRANKFURT for EU region.",
            "Ledger Storage's residency policy is SOC2_VIRGINIA for US region.",
            "What is Ledger Storage's residency policy for EU region?",
            {"region": "eu"},
            "Offline _extract_locally() only extracts 'env' scopes, not 'region'.",
        ),
        (
            "CTX-08",
            "banking",
            "Channel Wire Limit Isolation (Mobile vs Web)",
            "retail_banking",
            "instant_transfer_cap",
            "USD 2500",
            "USD 15000",
            {"channel": "mobile"},
            {"channel": "web"},
            "Retail Banking's instant transfer cap is USD 2500 on mobile channel.",
            "Retail Banking's instant transfer cap is USD 15000 on web channel.",
            "What is Retail Banking's instant transfer cap on mobile channel?",
            {"channel": "mobile"},
            "Offline _extract_locally() only extracts 'env' scopes, not 'channel'.",
        ),
        (
            "CTX-09",
            "enterprise_ops",
            "SLA Escalation Isolation (Enterprise vs Free Tier)",
            "support_desk",
            "response_sla",
            "15m",
            "48h",
            {"tier": "enterprise"},
            {"tier": "free"},
            "Support Desk's response sla is 15m for enterprise tier.",
            "Support Desk's response sla is 48h for free tier.",
            "What is Support Desk's response sla for enterprise tier?",
            {"tier": "enterprise"},
            "Offline _extract_locally() only extracts 'env' scopes, not 'tier'.",
        ),
        (
            "CTX-10",
            "devops",
            "Partial Context Match Multi-Key Scope (env=prod, region=us vs eu)",
            "edge_cdn",
            "origin_pool",
            "origin-us-east",
            "origin-eu-central",
            {"env": "prod", "region": "us"},
            {"env": "prod", "region": "eu"},
            "Edge CDN's origin pool is origin-us-east in prod US region.",
            "Edge CDN's origin pool is origin-eu-central in prod EU region.",
            "What is Edge CDN's origin pool in prod US region?",
            {"env": "prod", "region": "us"},
            "Multi-key context {'env', 'region'} is not extracted by offline _extract_locally().",
        ),
        (
            "CTX-11",
            "security",
            "Partial Filter Allows Compatible Multi-Key Prod Scope",
            "waf_rules",
            "rate_limit",
            "500_RPM",
            "100_RPM",
            {"env": "prod", "region": "us"},
            {"env": "staging", "region": "us"},
            "WAF Rules's rate limit is 500_RPM in prod US region.",
            "WAF Rules's rate limit is 100_RPM in staging US region.",
            "What is WAF Rules's rate limit in prod?",
            {"env": "prod"},
            "Multi-key context {'env', 'region'} is not extracted by offline _extract_locally().",
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, v1, v2, s1, s2, c1, c2, q, q_filter, reason
    ) in enumerate(domain_scope_specs, start=7):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTEXT_SWITCHING,
                domain=domain,
                title=title,
                description=f"Context scope {s1} coexists with {s2}; query filter {q_filter} selects e1.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        context_scope=s1,
                        source_id="config_mgr",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=False,
                        raw_nl_unsupported_reason=reason,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        context_scope=s2,
                        source_id="config_mgr",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 11, 0),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                        expected_action=ExpectedResolutionAction.COEXIST,
                        raw_nl_offline_supported=False,
                        raw_nl_unsupported_reason=reason,
                    )
                ],
                query=BenchmarkQuery(
                    question=q,
                    as_of=T_QUERY_CURRENT,
                    context_filter=q_filter,
                    k=5,
                ),
                expected_relevant_event_groups=[["e1"]],
                expected_truth_values=[v1],
                expected_excluded_events={"e2": ExpectedExclusionReason.CONTEXT_MISMATCH},
                expected_conflict_outcome=[ExpectedResolutionAction.COEXIST],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.ACTIVE,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                raw_nl_offline_supported=False,
                raw_nl_notes=reason,
            )
        )

    # CTX-12 .. CTX-15: Context-Switching + RBAC Cross-Cutting (4 scenarios)
    # CTX-12: staging public (["all"]), prod restricted (["devops_lead"])
    scenarios.append(
        BenchmarkScenario(
            scenario_id="CTX-12",
            category=ScenarioCategory.CONTEXT_SWITCHING,
            domain="devops",
            title="Public Staging vs Restricted Prod Connection String & RBAC",
            description="Prod connection string is restricted to devops_lead while staging is public.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Payments DB's connection host is staging-db.internal in staging.",
                    entity="payments_db",
                    attribute="connection_host",
                    value="staging-db.internal",
                    context_scope={"env": "staging"},
                    allowed_roles=["all"],
                    source_id="infra_sync",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                )
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e2",
                    content="Payments DB's connection host is SECRET_PROD_DB_HOST in prod.",
                    entity="payments_db",
                    attribute="connection_host",
                    value="SECRET_PROD_DB_HOST",
                    context_scope={"env": "prod"},
                    allowed_roles=["devops_lead"],
                    source_id="infra_sync",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 12, 10, 0),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                    expected_action=ExpectedResolutionAction.COEXIST,
                )
            ],
            query=BenchmarkQuery(
                question="What is Payments DB's connection host in prod?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                context_filter={"env": "prod"},
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.CONTEXT_MISMATCH,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.COEXIST],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.ACTIVE,
                "e2": ExpectedNodeStatus.ACTIVE,
            },
            rbac_spec=_make_rbac(
                authorized_role="devops_lead",
                restricted_ids=["e2"],
                forbidden_tokens=["SECRET_PROD_DB_HOST"],
                authorized_groups=[["e2"]],
                authorized_excluded={"e1": ExpectedExclusionReason.CONTEXT_MISMATCH},
                authorized_truth_values=["SECRET_PROD_DB_HOST"],
            ),
        )
    )

    # CTX-13 .. CTX-15: Both scopes restricted + scope updates
    ctx_rbac_specs = [
        (
            "CTX-13",
            "security",
            "Restricted Prod vs Staging Webhook Signing Secret & RBAC",
            "webhook_signer",
            "hmac_key_id",
            "HMAC_STAGING_01",
            "HMAC_PROD_SECRET_99",
            "Webhook Signer's hmac key id is HMAC_STAGING_01 in staging.",
            "Webhook Signer's hmac key id is HMAC_PROD_SECRET_99 in prod.",
            "What is Webhook Signer's hmac key id in prod?",
            ["devops_lead"],
            ["devops_lead"],
            "staging_dev",
            "devops_lead",
        ),
        (
            "CTX-14",
            "banking",
            "Restricted Prod Ledger Shard vs Public Staging Shard & RBAC",
            "treasury_shard",
            "encryption_key",
            "STAGING_TEST_KEY",
            "PROD_HSM_KEY_77",
            "Treasury Shard's encryption key is STAGING_TEST_KEY in staging.",
            "Treasury Shard's encryption key is PROD_HSM_KEY_77 in prod.",
            "What is Treasury Shard's encryption key in prod?",
            ["all"],
            ["compliance_auditor"],
            "support_agent",
            "compliance_auditor",
        ),
        (
            "CTX-15",
            "devops",
            "Restricted Prod vs Dev Admin Token Scope Isolation & RBAC",
            "admin_gateway",
            "service_token",
            "DEV_TOKEN_111",
            "PROD_ROOT_TOKEN_888",
            "Admin Gateway's service token is DEV_TOKEN_111 in dev.",
            "Admin Gateway's service token is PROD_ROOT_TOKEN_888 in prod.",
            "What is Admin Gateway's service token in prod?",
            ["security_admin"],
            ["security_admin"],
            "support_agent",
            "security_admin",
        ),
    ]

    for idx, (
        sid, domain, title, ent, attr, v1, v2, c1, c2, q, r1, r2, unauth, auth_ctrl
    ) in enumerate(ctx_rbac_specs, start=13):
        restricted_ids = ["e1", "e2"] if "all" not in r1 else ["e2"]
        forbidden_tokens = [v1, v2] if "all" not in r1 else [v2]
        scope1 = {"env": "dev"} if "in dev" in c1 else {"env": "staging"}
        excl = {"e2": ExpectedExclusionReason.ACCESS_DENIED}
        if "all" not in r1:
            excl["e1"] = ExpectedExclusionReason.ACCESS_DENIED
        else:
            excl["e1"] = ExpectedExclusionReason.CONTEXT_MISMATCH
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.CONTEXT_SWITCHING,
                domain=domain,
                title=title,
                description="Context-isolated prod secret stays inaccessible to unauthorized callers.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=c1,
                        entity=ent,
                        attribute=attr,
                        value=v1,
                        context_scope=scope1,
                        allowed_roles=r1,
                        source_id="vault_mgr",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    )
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e2",
                        content=c2,
                        entity=ent,
                        attribute=attr,
                        value=v2,
                        context_scope={"env": "prod"},
                        allowed_roles=r2,
                        source_id="vault_mgr",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 10, 0),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NON_CONFLICT,
                        expected_action=ExpectedResolutionAction.COEXIST,
                    )
                ],
                query=BenchmarkQuery(
                    question=q,
                    caller_role=unauth,
                    as_of=T_QUERY_CURRENT,
                    context_filter={"env": "prod"},
                    k=5,
                ),
                expected_relevant_event_groups=[],
                expected_truth_values=[],
                expected_excluded_events=excl,
                expected_conflict_outcome=[ExpectedResolutionAction.COEXIST],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.ACTIVE,
                    "e2": ExpectedNodeStatus.ACTIVE,
                },
                rbac_spec=_make_rbac(
                    authorized_role=auth_ctrl,
                    restricted_ids=restricted_ids,
                    forbidden_tokens=forbidden_tokens,
                    authorized_groups=[["e2"]],
                    authorized_excluded={"e1": ExpectedExclusionReason.CONTEXT_MISMATCH},
                    authorized_truth_values=[v2],
                ),
            )
        )

    return scenarios


# ---------------------------------------------------------------------------
# 6. Dependency-Update Scenarios (15 scenarios: DEP-01 .. DEP-15)
# ---------------------------------------------------------------------------
def _build_dependency_scenarios() -> list[BenchmarkScenario]:
    scenarios: list[BenchmarkScenario] = []

    # DEP-01 .. DEP-06: Single-hop upstream change -> dependent flagged NEEDS_REVIEW
    single_hop_specs = [
        (
            "DEP-01",
            "devops",
            "Python Upgrade Flags Dependent Auth Dockerfile Review",
            "auth_runtime",
            "python_version",
            "3.10",
            "3.12",
            "Auth Runtime uses Python 3.10.",
            "Auth Runtime migrated to Python 3.12.",
            "auth_dockerfile",
            "base_image",
            "python:3.10-slim",
            "Auth Dockerfile's base image is python:3.10-slim.",
            "What is Auth Dockerfile's base image?",
            ExpectedResolutionAction.SUPERSEDE,
            GroundTruthConflictLabel.CONFLICT,
            True,
            None,
        ),
        (
            "DEP-02",
            "banking",
            "Customer Phone Update Flags Dependent 2FA SMS Rule Review",
            "customer_105",
            "phone_number",
            "+1-555-0105",
            "+1-555-0905",
            "Customer 105's phone number is +1-555-0105.",
            "Customer 105's phone number changed to +1-555-0905.",
            "sms_2fa_105",
            "otp_destination",
            "+1-555-0105",
            "SMS 2FA 105's otp destination is +1-555-0105.",
            "What is SMS 2FA 105's otp destination?",
            ExpectedResolutionAction.SUPERSEDE,
            GroundTruthConflictLabel.CONFLICT,
            True,
            None,
        ),
        (
            "DEP-03",
            "banking",
            "Credit Score Drop Flags Dependent Loan Approval Review",
            "applicant_302",
            "credit_band",
            "PRIME_A",
            "SUBPRIME_C",
            "Applicant 302's credit band is PRIME_A.",
            "Applicant 302's credit band changed to SUBPRIME_C.",
            "loan_offer_302",
            "approval_decision",
            "AUTO_APPROVED",
            "Loan Offer 302's approval decision is AUTO_APPROVED.",
            "What is Loan Offer 302's approval decision?",
            ExpectedResolutionAction.SUPERSEDE,
            GroundTruthConflictLabel.CONFLICT,
            True,
            None,
        ),
        (
            "DEP-04",
            "security",
            "TLS Policy Upgrade Flags Legacy Client Compatibility Note",
            "api_gateway",
            "tls_version",
            "1.2",
            "1.3",
            "API Gateway's tls version is 1.2.",
            "API Gateway's tls version upgraded to 1.3.",
            "legacy_sdk_note",
            "tls_compat",
            "supports_tls_1_2",
            "Legacy SDK Note's tls compat is supports_tls_1_2.",
            "What is Legacy SDK Note's tls compat?",
            ExpectedResolutionAction.SUPERSEDE,
            GroundTruthConflictLabel.CONFLICT,
            True,
            None,
        ),
        (
            "DEP-05",
            "devops",
            "Patch Refinement MODIFY Still Cascades Downstream Dependency",
            "core_worker",
            "python_version",
            "3.12",
            "3.12.4",
            "Core Worker uses Python 3.12.",
            "Core Worker upgraded to Python 3.12.4.",
            "wheel_cache",
            "abi_tag",
            "cp312-build1",
            "Wheel Cache's abi tag is cp312-build1.",
            "What is Wheel Cache's abi tag?",
            ExpectedResolutionAction.MODIFY,
            GroundTruthConflictLabel.NON_CONFLICT,
            True,
            None,
        ),
        (
            "DEP-06",
            "enterprise_ops",
            "Tax Jurisdiction Prose Update Cascades Invoice Template",
            "vendor_88",
            "tax_jurisdiction",
            "CA_STATE",
            "NY_STATE",
            "Vendor 88's tax jurisdiction is CA_STATE.",
            "Following headquarters relocation, Vendor 88's tax jurisdiction became NY_STATE.",
            "invoice_template_88",
            "withholding_rule",
            "CA_7_25_PCT",
            "Invoice Template 88's withholding rule is CA_7_25_PCT.",
            "What is Invoice Template 88's withholding rule?",
            ExpectedResolutionAction.SUPERSEDE,
            GroundTruthConflictLabel.CONFLICT,
            False,
            "Multi-clause relocation sentence does not match _extract_locally() cleanly.",
        ),
    ]

    for idx, (
        sid, domain, title, p_ent, p_attr, p_old, p_new, p_c1, p_c2,
        d_ent, d_attr, d_val, d_c, q, exp_act, exp_lbl, nl_ok, nl_note
    ) in enumerate(single_hop_specs, start=1):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.DEPENDENCY_UPDATE,
                domain=domain,
                title=title,
                description="Upstream change flags dependent memory NEEDS_REVIEW with cascade warning.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=p_c1,
                        entity=p_ent,
                        attribute=p_attr,
                        value=p_old,
                        source_id="doc_source",
                        source_type=AuthorityTier.DOCUMENTATION,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    ),
                    BenchmarkEvent(
                        event_id="e2",
                        content=d_c,
                        entity=d_ent,
                        attribute=d_attr,
                        value=d_val,
                        source_id="downstream_svc",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 10, 0),
                        depends_on_events=["e1"],
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    ),
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e3",
                        content=p_c2,
                        entity=p_ent,
                        attribute=p_attr,
                        value=p_new,
                        source_id="verified_updater",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=exp_lbl,
                        expected_action=exp_act,
                        raw_nl_offline_supported=nl_ok,
                        raw_nl_unsupported_reason=nl_note,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e2"]],
                expected_truth_values=[d_val],
                expected_excluded_events={},
                expected_conflict_outcome=[exp_act],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.NEEDS_REVIEW,
                    "e3": ExpectedNodeStatus.ACTIVE,
                },
                expected_warnings=["NEEDS_REVIEW"],
                raw_nl_offline_supported=nl_ok,
                raw_nl_notes=nl_note,
                correction_applicable=True,
            )
        )

    # DEP-07 .. DEP-09: Multi-Hop Cascade (e1 <- e2 <- e3; e4 supersedes e1 -> e2 & e3 NEEDS_REVIEW)
    multihop_specs = [
        (
            "DEP-07",
            "banking",
            "Multi-Hop Phone -> 2FA -> Wire Alert Cascade",
            ("customer_900", "phone_number", "+1-555-0900", "+1-555-9900", "Customer 900's phone number is +1-555-0900.", "Customer 900's phone number changed to +1-555-9900."),
            ("sms_2fa_900", "target_phone", "+1-555-0900", "SMS 2FA 900's target phone is +1-555-0900."),
            ("wire_alert_900", "alert_channel", "SMS_ACTIVE_900", "Wire Alert 900's alert channel is SMS_ACTIVE_900."),
            "What is Wire Alert 900's alert channel?",
        ),
        (
            "DEP-08",
            "devops",
            "Multi-Hop Base Python -> Build Image -> Helm Chart Cascade",
            ("base_runtime", "python_version", "3.10", "3.12", "Base Runtime uses Python 3.10.", "Base Runtime migrated to Python 3.12."),
            ("service_image", "runtime_tag", "py310-v4", "Service Image's runtime tag is py310-v4."),
            ("helm_release", "chart_image", "service-py310-v4", "Helm Release's chart image is service-py310-v4."),
            "What is Helm Release's chart image?",
        ),
        (
            "DEP-09",
            "security",
            "Multi-Hop Root CA -> Intermediate Cert -> Gateway Trust Cascade",
            ("root_ca", "cert_serial", "CA_2024_A", "CA_2026_B", "Root CA's cert serial is CA_2024_A.", "Root CA's cert serial changed to CA_2026_B."),
            ("inter_ca", "parent_serial", "CA_2024_A", "Inter CA's parent serial is CA_2024_A."),
            ("gateway_trust", "bundle_id", "BUNDLE_CA_2024", "Gateway Trust's bundle id is BUNDLE_CA_2024."),
            "What is Gateway Trust's bundle id?",
        ),
    ]

    for idx, (sid, domain, title, p_tup, c_tup, g_tup, q) in enumerate(
        multihop_specs, start=7
    ):
        p_ent, p_attr, p_old, p_new, p_c1, p_c2 = p_tup
        c_ent, c_attr, c_val, c_c = c_tup
        g_ent, g_attr, g_val, g_c = g_tup
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.DEPENDENCY_UPDATE,
                domain=domain,
                title=title,
                description="2-hop BFS cascade marks both child and grandchild NEEDS_REVIEW when root changes.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=p_c1,
                        entity=p_ent,
                        attribute=p_attr,
                        value=p_old,
                        source_id="root_doc",
                        source_type=AuthorityTier.DOCUMENTATION,
                        verified=False,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    ),
                    BenchmarkEvent(
                        event_id="e2",
                        content=c_c,
                        entity=c_ent,
                        attribute=c_attr,
                        value=c_val,
                        source_id="mid_svc",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 10, 0),
                        depends_on_events=["e1"],
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    ),
                    BenchmarkEvent(
                        event_id="e3",
                        content=g_c,
                        entity=g_ent,
                        attribute=g_attr,
                        value=g_val,
                        source_id="leaf_svc",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 11, 0),
                        depends_on_events=["e2"],
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    ),
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e4",
                        content=p_c2,
                        entity=p_ent,
                        attribute=p_attr,
                        value=p_new,
                        source_id="root_system",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.SUPERSEDE,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e3"]],
                expected_truth_values=[g_val],
                expected_excluded_events={},
                expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.HISTORICAL,
                    "e2": ExpectedNodeStatus.NEEDS_REVIEW,
                    "e3": ExpectedNodeStatus.NEEDS_REVIEW,
                    "e4": ExpectedNodeStatus.ACTIVE,
                },
                expected_warnings=["NEEDS_REVIEW"],
                correction_applicable=True,
            )
        )

    # DEP-10 .. DEP-11: Rejected Upstream Claim Must NOT Trigger False Cascade
    for idx, (sid, domain, title, p_ent, p_attr, p_old, p_bad, p_c1, p_c_bad, d_ent, d_attr, d_val, d_c, q) in enumerate(
        [
            (
                "DEP-10",
                "banking",
                "Rejected KYC Rumor Does Not Flag Active 2FA Policy",
                "customer_450",
                "phone_number",
                "+1-555-0450",
                "+1-555-0000",
                "Customer 450's phone number is +1-555-0450.",
                "Customer 450's phone number changed to +1-555-0000.",
                "mfa_policy_450",
                "delivery_phone",
                "+1-555-0450",
                "MFA Policy 450's delivery phone is +1-555-0450.",
                "What is MFA Policy 450's delivery phone?",
            ),
            (
                "DEP-11",
                "devops",
                "Rejected Unverified DB Port Claim Does Not Flag App Config",
                "orders_db",
                "listen_port",
                "5432",
                "9999",
                "Orders DB's listen port is 5432.",
                "Orders DB's listen port changed to 9999.",
                "orders_app_cfg",
                "db_port",
                "5432",
                "Orders App Cfg's db port is 5432.",
                "What is Orders App Cfg's db port?",
            ),
        ],
        start=10,
    ):
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category=ScenarioCategory.DEPENDENCY_UPDATE,
                domain=domain,
                title=title,
                description="Rejected low-authority contradiction leaves upstream ACTIVE and avoids false cascade warnings.",
                initial_events=[
                    BenchmarkEvent(
                        event_id="e1",
                        content=p_c1,
                        entity=p_ent,
                        attribute=p_attr,
                        value=p_old,
                        source_id="verified_core",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    ),
                    BenchmarkEvent(
                        event_id="e2",
                        content=d_c,
                        entity=d_ent,
                        attribute=d_attr,
                        value=d_val,
                        source_id="downstream_svc",
                        source_type=AuthorityTier.VERIFIED_SYSTEM,
                        verified=True,
                        timestamp=_ts(10, idx, 10, 0),
                        depends_on_events=["e1"],
                        ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                        expected_action=ExpectedResolutionAction.ADD_NEW,
                    ),
                ],
                subsequent_events=[
                    BenchmarkEvent(
                        event_id="e3",
                        content=p_c_bad,
                        entity=p_ent,
                        attribute=p_attr,
                        value=p_bad,
                        source_id="unverified_rumor",
                        source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                        verified=False,
                        timestamp=_ts(11, idx),
                        ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                        expected_action=ExpectedResolutionAction.REJECT,
                    )
                ],
                query=BenchmarkQuery(question=q, as_of=T_QUERY_CURRENT, k=5),
                expected_relevant_event_groups=[["e2"]],
                expected_truth_values=[d_val],
                expected_excluded_events={},
                expected_conflict_outcome=[ExpectedResolutionAction.REJECT],
                expected_final_statuses={
                    "e1": ExpectedNodeStatus.ACTIVE,
                    "e2": ExpectedNodeStatus.ACTIVE,
                    "e3": ExpectedNodeStatus.REJECTED,
                },
                expected_warnings=[],
            )
        )

    # DEP-12 .. DEP-15: Dependency Cascade + RBAC Cross-Cutting (4 scenarios)
    # DEP-12: Public parent -> Restricted dependent (cascade redacted in audit & graph)
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DEP-12",
            category=ScenarioCategory.DEPENDENCY_UPDATE,
            domain="security",
            title="Public Upstream Supersession Cascades Restricted Secret Child & RBAC",
            description="Public runtime change flags restricted security child NEEDS_REVIEW without leaking child.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Edge Ingress uses Python 3.10.",
                    entity="edge_ingress",
                    attribute="python_version",
                    value="3.10",
                    allowed_roles=["all"],
                    source_id="ops_wiki",
                    source_type=AuthorityTier.DOCUMENTATION,
                    verified=False,
                    timestamp=_ts(10, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
                BenchmarkEvent(
                    event_id="e2",
                    content="WAF Signer's enclave key is ENCLAVE_KEY_310_SECRET.",
                    entity="waf_signer",
                    attribute="enclave_key",
                    value="ENCLAVE_KEY_310_SECRET",
                    allowed_roles=["security_admin"],
                    source_id="sec_enclave",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 12, 10, 0),
                    depends_on_events=["e1"],
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e3",
                    content="Edge Ingress migrated to Python 3.12.",
                    entity="edge_ingress",
                    attribute="python_version",
                    value="3.12",
                    allowed_roles=["all"],
                    source_id="ci_cd",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 12),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.SUPERSEDE,
                )
            ],
            query=BenchmarkQuery(
                question="What is WAF Signer's enclave key?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={"e2": ExpectedExclusionReason.ACCESS_DENIED},
            expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.NEEDS_REVIEW,
                "e3": ExpectedNodeStatus.ACTIVE,
            },
            expected_warnings=[],
            rbac_spec=_make_rbac(
                authorized_role="security_admin",
                restricted_ids=["e2"],
                forbidden_tokens=["ENCLAVE_KEY_310_SECRET"],
                authorized_groups=[["e2"]],
                authorized_excluded={},
                authorized_truth_values=["ENCLAVE_KEY_310_SECRET"],
                authorized_warnings=["NEEDS_REVIEW"],
            ),
            correction_applicable=True,
        )
    )

    # DEP-13: Mixed-role dependency (devops_lead parent -> security_admin child; tested with devops_lead!)
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DEP-13",
            category=ScenarioCategory.DEPENDENCY_UPDATE,
            domain="devops",
            title="Mixed-Permission Dependency Hides Child & Edge from Parent Role",
            description="Parent role (devops_lead) cannot inspect security_admin dependent or its DEPENDS_ON edge.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Vault Proxy uses TLS_1_2.",
                    entity="vault_proxy",
                    attribute="state",
                    value="TLS_1_2",
                    allowed_roles=["devops_lead"],
                    source_id="ops_doc",
                    source_type=AuthorityTier.DOCUMENTATION,
                    verified=False,
                    timestamp=_ts(10, 13),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
                BenchmarkEvent(
                    event_id="e2",
                    content="HSM Sealing's recovery token is HSM_RECOVER_TOKEN_99.",
                    entity="hsm_sealing",
                    attribute="recovery_token",
                    value="HSM_RECOVER_TOKEN_99",
                    allowed_roles=["security_admin"],
                    source_id="hsm_core",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 13, 10, 0),
                    depends_on_events=["e1"],
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e3",
                    content="Vault Proxy migrated to TLS_1_3.",
                    entity="vault_proxy",
                    attribute="state",
                    value="TLS_1_3",
                    allowed_roles=["devops_lead"],
                    source_id="vault_controller",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 13),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.SUPERSEDE,
                )
            ],
            query=BenchmarkQuery(
                question="What is HSM Sealing's recovery token?",
                caller_role="devops_lead",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={"e2": ExpectedExclusionReason.ACCESS_DENIED},
            expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.NEEDS_REVIEW,
                "e3": ExpectedNodeStatus.ACTIVE,
            },
            expected_warnings=[],
            rbac_spec=_make_rbac(
                authorized_role="security_admin",
                restricted_ids=["e2"],
                forbidden_tokens=["HSM_RECOVER_TOKEN_99"],
                authorized_groups=[["e2"]],
                authorized_excluded={},
                authorized_truth_values=["HSM_RECOVER_TOKEN_99"],
                authorized_warnings=["NEEDS_REVIEW"],
            ),
            correction_applicable=True,
        )
    )

    # DEP-14: Multi-hop restricted compliance cascade
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DEP-14",
            category=ScenarioCategory.DEPENDENCY_UPDATE,
            domain="banking",
            title="Restricted Multi-Hop Sanctions -> Wire Hold -> SAR Cascade & RBAC",
            description="2-hop restricted compliance chain flags SAR memo NEEDS_REVIEW; redacted for support_agent.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Client 77's jurisdiction is TIER_1_SAFE.",
                    entity="client_77",
                    attribute="jurisdiction",
                    value="TIER_1_SAFE",
                    allowed_roles=["compliance_auditor"],
                    source_id="kyc_doc",
                    source_type=AuthorityTier.DOCUMENTATION,
                    verified=False,
                    timestamp=_ts(10, 14),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
                BenchmarkEvent(
                    event_id="e2",
                    content="Wire Rule 77's clearance mode is AUTO_CLEAR_77.",
                    entity="wire_rule_77",
                    attribute="clearance_mode",
                    value="AUTO_CLEAR_77",
                    allowed_roles=["compliance_auditor"],
                    source_id="wire_engine",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 14, 10, 0),
                    depends_on_events=["e1"],
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
                BenchmarkEvent(
                    event_id="e3",
                    content="SAR Memo 77's filing status is EXEMPT_SECRET_77.",
                    entity="sar_memo_77",
                    attribute="filing_status",
                    value="EXEMPT_SECRET_77",
                    allowed_roles=["compliance_auditor"],
                    source_id="sar_portal",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 14, 11, 0),
                    depends_on_events=["e2"],
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e4",
                    content="Client 77's jurisdiction changed to HIGH_RISK_WATCH.",
                    entity="client_77",
                    attribute="jurisdiction",
                    value="HIGH_RISK_WATCH",
                    allowed_roles=["compliance_auditor"],
                    source_id="sanctions_feed",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(11, 14),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.SUPERSEDE,
                )
            ],
            query=BenchmarkQuery(
                question="What is SAR Memo 77's filing status?",
                caller_role="support_agent",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
                "e3": ExpectedExclusionReason.ACCESS_DENIED,
                "e4": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.SUPERSEDE],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.HISTORICAL,
                "e2": ExpectedNodeStatus.NEEDS_REVIEW,
                "e3": ExpectedNodeStatus.NEEDS_REVIEW,
                "e4": ExpectedNodeStatus.ACTIVE,
            },
            expected_warnings=[],
            rbac_spec=_make_rbac(
                authorized_role="compliance_auditor",
                restricted_ids=["e1", "e2", "e3", "e4"],
                forbidden_tokens=["EXEMPT_SECRET_77", "HIGH_RISK_WATCH", "AUTO_CLEAR_77"],
                authorized_groups=[["e3"]],
                authorized_excluded={},
                authorized_truth_values=["EXEMPT_SECRET_77"],
                authorized_warnings=["NEEDS_REVIEW"],
            ),
            correction_applicable=True,
        )
    )

    # DEP-15: Restricted rejected upstream claim -> NO cascade + RBAC
    scenarios.append(
        BenchmarkScenario(
            scenario_id="DEP-15",
            category=ScenarioCategory.DEPENDENCY_UPDATE,
            domain="banking",
            title="Restricted Rejected Claim Preserves Dependent & RBAC",
            description="Rejected rumor on restricted parent avoids false cascade and hides secrets from readonly.",
            initial_events=[
                BenchmarkEvent(
                    event_id="e1",
                    content="Escrow Account 60's signer id is SIGNER_AUTH_60.",
                    entity="escrow_account_60",
                    attribute="signer_id",
                    value="SIGNER_AUTH_60",
                    allowed_roles=["compliance_auditor"],
                    source_id="custody_core",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 15),
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
                BenchmarkEvent(
                    event_id="e2",
                    content="Disbursement Gate 60's approver key is GATE_KEY_60_SECRET.",
                    entity="disbursement_gate_60",
                    attribute="approver_key",
                    value="GATE_KEY_60_SECRET",
                    allowed_roles=["compliance_auditor"],
                    source_id="gate_svc",
                    source_type=AuthorityTier.VERIFIED_SYSTEM,
                    verified=True,
                    timestamp=_ts(10, 15, 10, 0),
                    depends_on_events=["e1"],
                    ground_truth_conflict_label=GroundTruthConflictLabel.NOT_APPLICABLE,
                    expected_action=ExpectedResolutionAction.ADD_NEW,
                ),
            ],
            subsequent_events=[
                BenchmarkEvent(
                    event_id="e3",
                    content="Escrow Account 60's signer id changed to SIGNER_FAKE_00.",
                    entity="escrow_account_60",
                    attribute="signer_id",
                    value="SIGNER_FAKE_00",
                    allowed_roles=["compliance_auditor"],
                    source_id="unverified_mail",
                    source_type=AuthorityTier.UNVERIFIED_EXTERNAL,
                    verified=False,
                    timestamp=_ts(11, 15),
                    ground_truth_conflict_label=GroundTruthConflictLabel.CONFLICT,
                    expected_action=ExpectedResolutionAction.REJECT,
                )
            ],
            query=BenchmarkQuery(
                question="What is Disbursement Gate 60's approver key?",
                caller_role="readonly",
                as_of=T_QUERY_CURRENT,
                k=5,
            ),
            expected_relevant_event_groups=[],
            expected_truth_values=[],
            expected_excluded_events={
                "e1": ExpectedExclusionReason.ACCESS_DENIED,
                "e2": ExpectedExclusionReason.ACCESS_DENIED,
                "e3": ExpectedExclusionReason.ACCESS_DENIED,
            },
            expected_conflict_outcome=[ExpectedResolutionAction.REJECT],
            expected_final_statuses={
                "e1": ExpectedNodeStatus.ACTIVE,
                "e2": ExpectedNodeStatus.ACTIVE,
                "e3": ExpectedNodeStatus.REJECTED,
            },
            expected_warnings=[],
            rbac_spec=_make_rbac(
                authorized_role="compliance_auditor",
                restricted_ids=["e1", "e2", "e3"],
                forbidden_tokens=["GATE_KEY_60_SECRET", "SIGNER_AUTH_60", "SIGNER_FAKE_00"],
                authorized_groups=[["e2"]],
                authorized_excluded={},
                authorized_truth_values=["GATE_KEY_60_SECRET"],
            ),
        )
    )

    return scenarios


def build_benchmark_dataset() -> BenchmarkDataset:
    """Assemble and validate all 100 benchmark scenarios deterministically."""
    scenarios: list[BenchmarkScenario] = [
        *_build_stale_scenarios(),
        *_build_contradictory_scenarios(),
        *_build_duplicate_scenarios(),
        *_build_uncertain_scenarios(),
        *_build_context_scenarios(),
        *_build_dependency_scenarios(),
    ]

    category_counts: dict[str, int] = {cat.value: 0 for cat in ScenarioCategory}
    for s in scenarios:
        category_counts[s.category.value] += 1

    rbac_count = sum(1 for s in scenarios if s.rbac_spec.has_rbac_check)
    raw_nl_ok_count = sum(1 for s in scenarios if s.raw_nl_offline_supported)
    raw_nl_unsupported = [s.scenario_id for s in scenarios if not s.raw_nl_offline_supported]

    return BenchmarkDataset(
        dataset_version="1.0.0",
        description=(
            "100-scenario conflict-aware, temporal, provenance-aware, context-isolated, "
            "dependency-cascading, and RBAC benchmark dataset for MemoryMesh."
        ),
        total_scenarios=len(scenarios),
        category_counts=category_counts,
        rbac_scenario_count=rbac_count,
        raw_nl_offline_supported_count=raw_nl_ok_count,
        raw_nl_offline_unsupported_ids=raw_nl_unsupported,
        scenarios=scenarios,
    )


def export_dataset_json(path: Optional[Path] = None) -> Path:
    """Write the frozen 100-scenario dataset snapshot to JSON."""
    target = path or DATASET_JSON_PATH
    dataset = build_benchmark_dataset()
    payload = dataset.model_dump(mode="json")
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def load_dataset_json(path: Optional[Path] = None) -> BenchmarkDataset:
    """Load and validate the frozen 100-scenario dataset snapshot from JSON."""
    target = path or DATASET_JSON_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return BenchmarkDataset.model_validate(raw)


if __name__ == "__main__":
    out_path = export_dataset_json()
    ds = load_dataset_json(out_path)
    print(
        f"Exported {ds.total_scenarios} scenarios to {out_path} "
        f"(RBAC={ds.rbac_scenario_count}, Raw-NL offline supported={ds.raw_nl_offline_supported_count}, "
        f"unsupported={ds.raw_nl_offline_unsupported_ids})"
    )
