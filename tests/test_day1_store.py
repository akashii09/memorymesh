"""
Day 1 Unit Tests for MemoryMesh.

Verifies:
1. Configuration priority (Local fallback -> OpenAI -> Gemini priority)
2. Local structured claim extraction (offline mode)
3. SQLite graph persistence (nodes, typed edges, audit log)
4. Temporal ("time-travel") validity queries
5. Role-based access control (RBAC) filtering
6. Multi-hop dependency traversal (DEPENDS_ON cascade lookup)
"""

from datetime import datetime, timedelta, timezone

import pytest

from memorymesh.config import Settings
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryStatus,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def temp_store(tmp_path):
    """Create a fresh SQLite MemoryGraphStore in a temporary pytest folder."""
    db_file = tmp_path / "test_memorymesh.db"
    store = MemoryGraphStore(db_path=str(db_file))
    yield store
    store.close()


def test_provider_priority_gemini_first():
    """Gemini must take priority over OpenAI when both keys exist, else local."""
    s_local = Settings(gemini_api_key="", openai_api_key="")
    assert s_local.active_provider() == "local"

    s_openai = Settings(gemini_api_key="", openai_api_key="sk-test")
    assert s_openai.active_provider() == "openai"

    s_both = Settings(gemini_api_key="gm-test", openai_api_key="sk-test")
    assert s_both.active_provider() == "gemini"


def test_local_claim_extraction():
    """Local extractor works with zero API keys."""
    adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))

    c1 = adapter.extract_claim("Server A uses Python 3.10.")
    assert c1["entity"] == "server_a"
    assert c1["attribute"] == "python_version"
    assert c1["value"] == "3.10"

    c2 = adapter.extract_claim("Server A migrated to Python 3.12 in prod.")
    assert c2["entity"] == "server_a"
    assert c2["attribute"] == "python_version"
    assert c2["value"] == "3.12"
    assert c2["context_scope"] == {"env": "prod"}

    c3 = adapter.extract_claim("Customer 101's phone number changed to +1-555-0199")
    assert c3["entity"] == "customer_101"
    assert c3["attribute"] == "phone_number"
    assert c3["value"] == "+1-555-0199"


def test_temporal_time_travel_queries(temp_store: MemoryGraphStore):
    """Store returns historical facts when queried at a past timestamp."""
    t1 = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t_mid = datetime(2026, 10, 15, tzinfo=timezone.utc)
    t_now = datetime(2026, 12, 1, tzinfo=timezone.utc)

    old_node = MemoryNode(
        content="Server A uses Python 3.10.",
        entity="server_a",
        attribute="python_version",
        value="3.10",
        valid_from=t1,
        valid_to=t2,
        status=MemoryStatus.HISTORICAL,
        confidence=0.9,
        provenance=SourceProvenance(
            source_id="ci_cd",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    new_node = MemoryNode(
        content="Server A migrated to Python 3.12.",
        entity="server_a",
        attribute="python_version",
        value="3.12",
        valid_from=t2,
        valid_to=None,
        status=MemoryStatus.ACTIVE,
        confidence=0.98,
        provenance=SourceProvenance(
            source_id="ci_cd",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )

    temp_store.add_node(old_node)
    temp_store.add_node(new_node)
    temp_store.add_edge(
        MemoryEdge(
            source_node_id=new_node.id,
            target_node_id=old_node.id,
            edge_type=EdgeType.SUPERSEDES,
            reason="Verified migration to Python 3.12",
        )
    )

    past_results = temp_store.query_nodes(as_of=t_mid)
    assert [n.value for n in past_results] == ["3.10"]

    current_results = temp_store.query_nodes(as_of=t_now)
    assert [n.value for n in current_results] == ["3.12"]


def test_rbac_access_control(temp_store: MemoryGraphStore):
    """Restricted memories must only be returned to authorized roles."""
    pii_node = MemoryNode(
        content="Customer 101's phone number is +1-555-0199.",
        entity="customer_101",
        attribute="phone_number",
        value="+1-555-0199",
        allowed_roles=["support_agent", "compliance_auditor"],
        provenance=SourceProvenance(
            source_id="kyc_portal",
            source_type=SourceAuthority.VERIFIED_SYSTEM,
            verified=True,
        ),
    )
    temp_store.add_node(pii_node)

    assert temp_store.query_nodes(caller_role="unverified_bot") == []
    assert len(temp_store.query_nodes(caller_role="support_agent")) == 1
    assert len(temp_store.query_nodes(caller_role="admin")) == 1


def test_dependency_cascade_traversal(temp_store: MemoryGraphStore):
    """Changing a root node locates multi-hop downstream dependents."""
    phone = MemoryNode(
        content="Customer phone is +1-555-0100.",
        entity="customer_101",
        attribute="phone_number",
        value="+1-555-0100",
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    sms_2fa = MemoryNode(
        content="Send 2FA OTP to +1-555-0100.",
        entity="customer_101",
        attribute="2fa_destination",
        value="+1-555-0100",
        provenance=SourceProvenance(source_id="auth_svc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    alert_rule = MemoryNode(
        content="High-value wire alert uses active 2FA destination.",
        entity="customer_101",
        attribute="wire_alert_policy",
        value="active_2fa",
        provenance=SourceProvenance(source_id="risk_svc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    for node in (phone, sms_2fa, alert_rule):
        temp_store.add_node(node)

    # sms_2fa depends on phone; alert_rule depends on sms_2fa
    temp_store.add_edge(
        MemoryEdge(
            source_node_id=sms_2fa.id,
            target_node_id=phone.id,
            edge_type=EdgeType.DEPENDS_ON,
            reason="2FA uses verified phone",
        )
    )
    temp_store.add_edge(
        MemoryEdge(
            source_node_id=alert_rule.id,
            target_node_id=sms_2fa.id,
            edge_type=EdgeType.DEPENDS_ON,
            reason="Wire alert depends on 2FA channel",
        )
    )

    dependents = temp_store.get_dependents(phone.id)
    dependent_ids = {d.id for d in dependents}
    assert dependent_ids == {sms_2fa.id, alert_rule.id}
    assert len(temp_store.get_audit_log()) >= 5


def test_local_claim_extraction_extended_patterns():
    """Verify new Pattern 1 & Pattern 2 verbs while preserving Pattern 3 and fallback."""
    adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))

    runs_on = adapter.extract_claim("Server A runs on Python 3.12.")
    assert runs_on == {
        "entity": "server_a",
        "attribute": "python_version",
        "value": "3.12",
        "context_scope": {},
    }

    targets = adapter.extract_claim("Server A targets Python 3.12 in staging.")
    assert targets == {
        "entity": "server_a",
        "attribute": "python_version",
        "value": "3.12",
        "context_scope": {"env": "staging"},
    }

    upgraded = adapter.extract_claim("Server A's Python version upgraded to 3.12.")
    assert upgraded == {
        "entity": "server_a",
        "attribute": "python_version",
        "value": "3.12",
        "context_scope": {},
    }

    set_to = adapter.extract_claim("Server A's Python version set to 3.12.")
    assert set_to == {
        "entity": "server_a",
        "attribute": "python_version",
        "value": "3.12",
        "context_scope": {},
    }

    # Existing Pattern 3 and fallback behavior preserved
    pattern3 = adapter.extract_claim("Server A requires TLS 1.3.")
    assert pattern3["entity"] == "server_a"
    assert pattern3["attribute"] == "state"
    assert pattern3["value"] == "TLS 1.3"

    fallback = adapter.extract_claim("Unpatterned compliance log entry")
    assert fallback["attribute"] == "fact"
    assert fallback["value"] == "Unpatterned compliance log entry"


def test_package_top_level_exports():
    """MemoryEngine and LLMAdapter are exported at package top level without circular imports."""
    import memorymesh
    from memorymesh import LLMAdapter as TopLLMAdapter
    from memorymesh import MemoryEngine as TopMemoryEngine
    from memorymesh.engine import MemoryEngine as SubMemoryEngine

    assert TopMemoryEngine is SubMemoryEngine
    assert TopLLMAdapter is LLMAdapter
    assert "MemoryEngine" in memorymesh.__all__
    assert "LLMAdapter" in memorymesh.__all__
