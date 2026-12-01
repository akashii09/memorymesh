"""
Unit tests for RBAC fixes D1 and B3:
- D1: Distinguish allowed_roles=None (default ['all']) from allowed_roles=[] (admin-only).
- B3: Preserve restricted roles in higher-authority SUPERSEDE when allowed_roles=None.
"""

from datetime import datetime, timezone

import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import ResolutionAction, SourceAuthority, SourceProvenance
from memorymesh.retriever import ExclusionReason, MemoryRetriever
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def env(tmp_path):
    """Create isolated local-mode (store, engine, retriever) for RBAC tests."""
    store = MemoryGraphStore(db_path=str(tmp_path / "rbac_d1_b3.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=llm)
    retriever = MemoryRetriever(store=store, llm_adapter=llm)
    yield store, engine, retriever
    store.close()


def test_empty_allowed_roles_list_is_admin_only(env):
    """D1: allowed_roles=[] remains an explicit empty list (admin-only), never ['all']."""
    store, engine, retriever = env

    res = engine.ingest(
        content="Executive audit key is rotated quarterly.",
        entity="audit_vault",
        attribute="rotation_policy",
        value="quarterly",
        allowed_roles=[],
        provenance=SourceProvenance(
            source_id="sec_admin",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    assert res.primary_node.allowed_roles == []

    for denied_role in ("all", "unverified_bot", "support_agent", "compliance_auditor", "reviewer"):
        assert store.query_nodes(caller_role=denied_role) == []
        ret = retriever.retrieve("What is audit vault rotation policy?", caller_role=denied_role)
        assert ret.selected_memories == []
        assert "quarterly" not in ret.answer
        assert [e.reason for e in ret.excluded_memories] == [ExclusionReason.ACCESS_DENIED]

    assert [n.id for n in store.query_nodes(caller_role="admin")] == [res.primary_node.id]
    admin_ret = retriever.retrieve("What is audit vault rotation policy?", caller_role="admin")
    assert [m.node.id for m in admin_ret.selected_memories] == [res.primary_node.id]
    assert "quarterly" in admin_ret.answer


def test_specific_allowed_roles_restricts_access(env):
    """Ingesting with allowed_roles=['compliance_auditor'] allows only that role and admin."""
    store, engine, retriever = env

    res = engine.ingest(
        content="Customer 101 SAR flag is cleared.",
        entity="customer_101",
        attribute="sar_flag",
        value="cleared",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(
            source_id="aml_system",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    assert res.primary_node.allowed_roles == ["compliance_auditor"]
    assert store.query_nodes(caller_role="support_agent") == []
    assert store.query_nodes(caller_role="unverified_bot") == []
    assert store.query_nodes(caller_role="all") == []
    assert [n.id for n in store.query_nodes(caller_role="compliance_auditor")] == [res.primary_node.id]
    assert [n.id for n in store.query_nodes(caller_role="admin")] == [res.primary_node.id]

    denied_ret = retriever.retrieve("What is Customer 101 sar flag?", caller_role="support_agent")
    assert denied_ret.selected_memories == []
    assert "cleared" not in denied_ret.answer

    allowed_ret = retriever.retrieve("What is Customer 101 sar flag?", caller_role="compliance_auditor")
    assert [m.node.id for m in allowed_ret.selected_memories] == [res.primary_node.id]


def test_supersede_with_allowed_roles_none_preserves_old_restricted_roles(env):
    """B3: Higher-authority SUPERSEDE with allowed_roles=None inherits restricted roles."""
    store, engine, retriever = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)

    engine.ingest(
        content="Customer 101's phone number is +1-555-0100.",
        entity="customer_101",
        attribute="phone_number",
        value="+1-555-0100",
        allowed_roles=["support_agent", "compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="agent_chat", source_type=SourceAuthority.CHAT_CLAIM),
    )

    superseded = engine.ingest(
        content="Customer 101's phone number is +1-555-0199.",
        entity="customer_101",
        attribute="phone_number",
        value="+1-555-0199",
        allowed_roles=None,
        valid_from=t2,
        provenance=SourceProvenance(
            source_id="kyc_portal",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    assert superseded.action == ResolutionAction.SUPERSEDE
    assert superseded.primary_node.allowed_roles == ["support_agent", "compliance_auditor"]

    assert store.query_nodes(caller_role="unverified_bot") == []
    bot_ret = retriever.retrieve("Customer 101 phone number", caller_role="unverified_bot")
    assert bot_ret.selected_memories == []
    assert "+1-555-0199" not in bot_ret.answer

    agent_ret = retriever.retrieve("Customer 101 phone number", caller_role="support_agent")
    assert [m.node.value for m in agent_ret.selected_memories] == ["+1-555-0199"]

    # Also verify admin-only ([]) stays admin-only across SUPERSEDE with allowed_roles=None
    engine.ingest(
        content="Vault passcode hint is alpha.",
        entity="vault_1",
        attribute="hint",
        value="alpha",
        allowed_roles=[],
        valid_from=t1,
        provenance=SourceProvenance(source_id="chat", source_type=SourceAuthority.CHAT_CLAIM),
    )
    sup_empty = engine.ingest(
        content="Vault passcode hint is beta.",
        entity="vault_1",
        attribute="hint",
        value="beta",
        allowed_roles=None,
        valid_from=t2,
        provenance=SourceProvenance(source_id="hsm", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert sup_empty.primary_node.allowed_roles == []
    assert store.query_nodes(caller_role="compliance_auditor") == [superseded.primary_node]
    assert any(n.id == sup_empty.primary_node.id for n in store.query_nodes(caller_role="admin"))


def test_supersede_with_multiple_existing_memories_does_not_widen_access(env):
    """B3: Superseding multiple contested memories intersects restrictions and never widens access."""
    _, engine, _ = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 3, tzinfo=timezone.utc)

    # Case 1: Overlapping restrictions -> intersection only
    engine.ingest(
        content="VIP 101 limit is 50000.",
        entity="vip_101",
        attribute="limit",
        value="50000",
        allowed_roles=["support_agent", "compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="VIP 101 limit is 75000.",
        entity="vip_101",
        attribute="limit",
        value="75000",
        allowed_roles=["compliance_auditor"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    resolved_overlap = engine.ingest(
        content="VIP 101 limit is 100000.",
        entity="vip_101",
        attribute="limit",
        value="100000",
        allowed_roles=None,
        valid_from=t3,
        provenance=SourceProvenance(source_id="core_bank", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert resolved_overlap.action == ResolutionAction.SUPERSEDE
    assert resolved_overlap.primary_node.allowed_roles == ["compliance_auditor"]

    # Case 2: One restricted node + one public node -> restricted role wins (never widens to ['all'])
    engine.ingest(
        content="VIP 202 risk is medium.",
        entity="vip_202",
        attribute="risk",
        value="medium",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="VIP 202 risk is high.",
        entity="vip_202",
        attribute="risk",
        value="high",
        allowed_roles=["all"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    resolved_mixed = engine.ingest(
        content="VIP 202 risk is low.",
        entity="vip_202",
        attribute="risk",
        value="low",
        allowed_roles=None,
        valid_from=t3,
        provenance=SourceProvenance(source_id="core_bank", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert resolved_mixed.action == ResolutionAction.SUPERSEDE
    assert resolved_mixed.primary_node.allowed_roles == ["compliance_auditor"]


def test_public_memories_remain_public_across_supersede(env):
    """Memories ingested without restrictions (None or ['all']) stay public when superseded with None."""
    store, engine, _ = env

    r1 = engine.ingest(
        content="Server A uses Python 3.10.",
        allowed_roles=None,
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    assert r1.primary_node.allowed_roles == ["all"]

    r2 = engine.ingest(
        content="Server A migrated to Python 3.12.",
        allowed_roles=None,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert r2.action == ResolutionAction.SUPERSEDE
    assert r2.primary_node.allowed_roles == ["all"]
    assert [n.id for n in store.query_nodes(caller_role="unverified_bot")] == [r2.primary_node.id]


def test_explicit_role_lists_retain_documented_semantics_on_supersede(env):
    """Explicit allowed_roles on SUPERSEDE overrides inherited roles as specified by caller."""
    store, engine, _ = env

    # Restrict a previously public memory explicitly to admin-only ([])
    engine.ingest(
        content="Account 909 status is standard.",
        entity="account_909",
        attribute="status",
        value="standard",
        allowed_roles=None,
        provenance=SourceProvenance(source_id="chat", source_type=SourceAuthority.CHAT_CLAIM),
    )
    sup_admin_only = engine.ingest(
        content="Account 909 status is frozen.",
        entity="account_909",
        attribute="status",
        value="frozen",
        allowed_roles=[],
        provenance=SourceProvenance(source_id="fraud_sys", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert sup_admin_only.action == ResolutionAction.SUPERSEDE
    assert sup_admin_only.primary_node.allowed_roles == []
    assert store.query_nodes(caller_role="support_agent") == []
    assert [n.id for n in store.query_nodes(caller_role="admin")] == [sup_admin_only.primary_node.id]

    # Explicit role list on SUPERSEDE sets exact requested roles
    engine.ingest(
        content="Account 808 status is pending.",
        entity="account_808",
        attribute="status",
        value="pending",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="chat", source_type=SourceAuthority.CHAT_CLAIM),
    )
    sup_explicit = engine.ingest(
        content="Account 808 status is active.",
        entity="account_808",
        attribute="status",
        value="active",
        allowed_roles=["support_agent", "compliance_auditor"],
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert sup_explicit.primary_node.allowed_roles == ["support_agent", "compliance_auditor"]
