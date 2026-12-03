"""
Tests for Task 1.3C (D2 — Graph and Audit Privacy).

Verifies:
1. to_networkx(caller_role=...) includes only accessible nodes and edges whose BOTH
   endpoints are accessible (never resurrecting filtered nodes via add_edge()).
2. get_all_edges(caller_role=...) and get_edges_for_node(node_id, caller_role=...)
   enforce access on BOTH endpoints and never leak inaccessible IDs or edge reasons.
3. Write-time audit redaction ensures restricted values, entity names, attributes,
   edge reasons, and restricted endpoint IDs are never stored in audit_log.detail.
4. get_audit_log(limit=..., caller_role=...) preserves positional compatibility,
   filters BEFORE applying limit, hides cross-node/restricted edge audits from
   non-admins, keeps safe node_id=None system logs visible, and grants full
   audit visibility to admin.
"""

from datetime import datetime, timezone

import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    MemoryEdge,
    MemoryNode,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def env(tmp_path):
    """Create isolated local-mode (store, engine) with authorized reviewers."""
    store = MemoryGraphStore(db_path=str(tmp_path / "rbac_d2.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(
        store=store,
        llm_adapter=llm,
        authorized_reviewers={"auditor_1": "compliance_auditor", "admin_1": "admin"},
    )
    yield store, engine
    store.close()


def _seed_mixed_graph(engine: MemoryEngine):
    """Seed public, restricted (compliance_auditor), and admin-only ([]) nodes with cross-node edges."""
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 3, tzinfo=timezone.utc)

    pub_base = engine.ingest(
        content="Server A uses Python 3.10.",
        entity="server_a",
        attribute="python_version",
        value="3.10",
        allowed_roles=["all"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node

    pub_new = engine.ingest(
        content="Server A migrated to Python 3.12.",
        entity="server_a",
        attribute="python_version",
        value="3.12",
        allowed_roles=["all"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    # Restricted node (compliance_auditor) + cross-node dependency on public node
    rest_1 = engine.ingest(
        content="VIP 999 secret balance is 500000.",
        entity="vip_999",
        attribute="secret_balance",
        value="500000",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        depends_on_ids=[pub_new.id],
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    # Restricted child depending on restricted parent
    rest_child = engine.ingest(
        content="VIP 999 wire limit is 900000.",
        entity="vip_999",
        attribute="wire_limit",
        value="900000",
        allowed_roles=["compliance_auditor"],
        valid_from=t2,
        depends_on_ids=[rest_1.id],
        provenance=SourceProvenance(source_id="core_bank", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    # Admin-only ([]) node depending on restricted node
    admin_node = engine.ingest(
        content="Executive vault code is TOP_SECRET_KEY.",
        entity="exec_vault",
        attribute="vault_code",
        value="TOP_SECRET_KEY",
        allowed_roles=[],
        valid_from=t3,
        depends_on_ids=[rest_1.id],
        provenance=SourceProvenance(source_id="hsm", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    # Public node depending on restricted node (tests public->restricted cross-node leak)
    pub_cross = engine.ingest(
        content="Public compliance notice references check.",
        entity="public_notice",
        attribute="status",
        value="active_notice",
        allowed_roles=["all"],
        valid_from=t3,
        depends_on_ids=[rest_1.id],
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    return {
        "pub_base": pub_base,
        "pub_new": pub_new,
        "pub_cross": pub_cross,
        "rest_1": rest_1,
        "rest_child": rest_child,
        "admin_node": admin_node,
    }


def test_to_networkx_enforces_rbac_and_never_resurrects_filtered_nodes(env):
    """to_networkx() exports only accessible nodes and edges whose BOTH endpoints are accessible."""
    store, engine = env
    nodes = _seed_mixed_graph(engine)

    # Default ("all") and unverified_bot see ONLY public nodes and the public->public edge
    for role_arg in (None, "all", "unverified_bot", "support_agent"):
        g = store.to_networkx() if role_arg is None else store.to_networkx(caller_role=role_arg)
        assert set(g.nodes) == {nodes["pub_base"].id, nodes["pub_new"].id, nodes["pub_cross"].id}
        assert nodes["rest_1"].id not in g.nodes
        assert nodes["rest_child"].id not in g.nodes
        assert nodes["admin_node"].id not in g.nodes
        # Only pub_new -> pub_base SUPERSEDES edge has both endpoints public
        assert set(g.edges) == {(nodes["pub_new"].id, nodes["pub_base"].id)}
        serialized = repr(list(g.nodes(data=True)) + list(g.edges(data=True)))
        assert "500000" not in serialized
        assert "TOP_SECRET_KEY" not in serialized
        assert "vip_999" not in serialized
        assert "exec_vault" not in serialized

    # compliance_auditor sees public + compliance_auditor nodes/edges, NEVER admin-only
    g_auditor = store.to_networkx(caller_role="compliance_auditor")
    assert set(g_auditor.nodes) == {
        nodes["pub_base"].id,
        nodes["pub_new"].id,
        nodes["pub_cross"].id,
        nodes["rest_1"].id,
        nodes["rest_child"].id,
    }
    assert nodes["admin_node"].id not in g_auditor.nodes
    assert (nodes["admin_node"].id, nodes["rest_1"].id) not in g_auditor.edges
    assert (nodes["rest_child"].id, nodes["rest_1"].id) in g_auditor.edges
    assert (nodes["pub_cross"].id, nodes["rest_1"].id) in g_auditor.edges

    # Admin sees all 6 nodes and all 5 edges
    g_admin = store.to_networkx(caller_role="admin")
    assert len(g_admin.nodes) == 6
    assert len(g_admin.edges) == 5


def test_get_all_edges_and_get_edges_for_node_enforce_both_endpoints(env):
    """Edge queries require access to BOTH endpoints and never leak cross-node edges."""
    store, engine = env
    nodes = _seed_mixed_graph(engine)

    # Default / unauthorized role: only public->public edge is returned
    pub_edges = store.get_all_edges()
    assert len(pub_edges) == 1
    assert pub_edges[0].source_node_id == nodes["pub_new"].id
    assert pub_edges[0].target_node_id == nodes["pub_base"].id

    # Querying edges on pub_cross (which depends on rest_1) must NOT expose rest_1 to unverified_bot
    assert store.get_edges_for_node(nodes["pub_cross"].id, caller_role="unverified_bot") == []
    # Querying edges on pub_new must show only pub_new->pub_base, hiding rest_1->pub_new
    pub_new_edges = store.get_edges_for_node(nodes["pub_new"].id, caller_role="all")
    assert len(pub_new_edges) == 1
    assert pub_new_edges[0].target_node_id == nodes["pub_base"].id

    # Querying restricted node directly by unauthorized caller returns []
    assert store.get_edges_for_node(nodes["rest_1"].id, caller_role="support_agent") == []
    assert store.get_edges_for_node(nodes["admin_node"].id, caller_role="compliance_auditor") == []

    # compliance_auditor sees edges between accessible nodes, excluding admin_node->rest_1
    auditor_edges = store.get_edges_for_node(nodes["rest_1"].id, caller_role="compliance_auditor")
    auditor_pairs = {(e.source_node_id, e.target_node_id) for e in auditor_edges}
    assert (nodes["rest_1"].id, nodes["pub_new"].id) in auditor_pairs
    assert (nodes["rest_child"].id, nodes["rest_1"].id) in auditor_pairs
    assert (nodes["pub_cross"].id, nodes["rest_1"].id) in auditor_pairs
    assert (nodes["admin_node"].id, nodes["rest_1"].id) not in auditor_pairs

    # Admin sees all 5 edges
    assert len(store.get_all_edges(caller_role="admin")) == 5
    assert len(store.get_edges_for_node(nodes["rest_1"].id, caller_role="admin")) == 4


def test_audit_write_time_redaction_for_nodes_edges_and_engine_events(env):
    """Restricted node values, entity/attr names, edge reasons, and IDs are redacted in audit_log."""
    store, engine = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 3, tzinfo=timezone.utc)

    # Restricted contested pair + higher-authority confirmation + duplicate source
    r1 = engine.ingest(
        content="VIP 777 private code is ALPHA_99.",
        entity="vip_777",
        attribute="private_code",
        value="ALPHA_99",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    # Same-source duplicate on restricted node
    engine.ingest(
        content="VIP 777 private code is ALPHA_99.",
        entity="vip_777",
        attribute="private_code",
        value="ALPHA_99",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    # Equal-authority conflict -> CONTEST
    engine.ingest(
        content="VIP 777 private code is BETA_88.",
        entity="vip_777",
        attribute="private_code",
        value="BETA_88",
        allowed_roles=["compliance_auditor"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    # Same-source repeat while CONTESTED
    engine.ingest(
        content="VIP 777 private code is ALPHA_99.",
        entity="vip_777",
        attribute="private_code",
        value="ALPHA_99",
        allowed_roles=["compliance_auditor"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    # Higher-authority confirmation resolves CONTESTED
    resolved = engine.ingest(
        content="VIP 777 private code is ALPHA_99.",
        entity="vip_777",
        attribute="private_code",
        value="ALPHA_99",
        allowed_roles=["compliance_auditor"],
        valid_from=t3,
        provenance=SourceProvenance(source_id="hsm_core", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    # Inspect raw audit log entries as admin
    admin_logs = store.get_audit_log(limit=100, caller_role="admin")
    assert len(admin_logs) > 0
    combined_details = "\n".join(entry["detail"] for entry in admin_logs)

    for secret_fragment in ("ALPHA_99", "BETA_88", "vip_777", "private_code", r1.primary_node.id):
        assert secret_fragment not in combined_details

    # Confirm public nodes still record descriptive audit details
    engine.ingest(
        content="Server Z uses Python 3.12.",
        entity="server_z",
        attribute="python_version",
        value="3.12",
        allowed_roles=["all"],
        provenance=SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    latest = store.get_audit_log(limit=1, caller_role="all")
    assert len(latest) == 1
    assert "server_z.python_version=3.12" in latest[0]["detail"]
    assert resolved.primary_node.id not in latest[0]["detail"]


def test_get_audit_log_rbac_filtering_limit_cross_edges_and_system_records(env):
    """get_audit_log() filters before applying limit, hides cross-node edge logs, and preserves system logs."""
    store, engine = env
    nodes = _seed_mixed_graph(engine)

    # Trigger an unauthorized resolution attempt (node_id=None system audit log)
    with pytest.raises(PermissionError):
        engine.resolve_contested(nodes["pub_new"].id, reviewer_id="unknown_user")

    # Positional compatibility: get_audit_log(5) uses default caller_role="all"
    positional_logs = store.get_audit_log(5)
    assert len(positional_logs) <= 5

    # Filtering MUST occur BEFORE applying limit:
    # The newest memories in _seed_mixed_graph are rest_child, admin_node, and pub_cross (cross-node edge),
    # followed by older pub_new and pub_base. Even with limit=2, unverified_bot still gets 2 accessible entries.
    bot_limited = store.get_audit_log(limit=2, caller_role="unverified_bot")
    assert len(bot_limited) == 2

    # Unverified bot must never see restricted/admin node IDs or ADD_EDGE for cross-node edges
    bot_all = store.get_audit_log(limit=100, caller_role="unverified_bot")
    bot_node_ids = {entry["node_id"] for entry in bot_all}
    assert nodes["rest_1"].id not in bot_node_ids
    assert nodes["rest_child"].id not in bot_node_ids
    assert nodes["admin_node"].id not in bot_node_ids

    # Cross-node edge (pub_cross -> rest_1) has node_id=pub_cross.id, so it MUST NOT appear in non-admin audit logs
    bot_add_edges = [e for e in bot_all if e["action"] == "ADD_EDGE"]
    assert len(bot_add_edges) == 1
    assert nodes["pub_new"].id in bot_add_edges[0]["detail"]
    assert nodes["pub_base"].id in bot_add_edges[0]["detail"]

    # System record (node_id=None) with no restricted identifiers remains visible
    assert any(e["action"] == "UNAUTHORIZED_RESOLVE" and e["node_id"] is None for e in bot_all)

    # A node_id=None record containing [REDACTED] must remain hidden from non-admin
    store.log_audit("SYSTEM_REDACTED_TEST", None, "Internal [REDACTED] event")
    assert not any(
        e["action"] == "SYSTEM_REDACTED_TEST"
        for e in store.get_audit_log(limit=100, caller_role="compliance_auditor")
    )
    assert any(
        e["action"] == "SYSTEM_REDACTED_TEST"
        for e in store.get_audit_log(limit=100, caller_role="admin")
    )

    # compliance_auditor sees public + compliance_auditor node entries, NEVER admin_node or redacted ADD_EDGE
    auditor_logs = store.get_audit_log(limit=100, caller_role="compliance_auditor")
    auditor_node_ids = {e["node_id"] for e in auditor_logs}
    assert nodes["rest_1"].id in auditor_node_ids
    assert nodes["admin_node"].id not in auditor_node_ids
    assert all(
        "[REDACTED] -[" not in e["detail"]
        for e in auditor_logs
        if e["action"] == "ADD_EDGE"
    )

    # Admin sees all records including admin_node and redacted ADD_EDGE entries
    admin_logs = store.get_audit_log(limit=100, caller_role="admin")
    admin_node_ids = {e["node_id"] for e in admin_logs}
    assert nodes["admin_node"].id in admin_node_ids
    assert any(e["action"] == "ADD_EDGE" and "[REDACTED]" in e["detail"] for e in admin_logs)


def test_resolve_contested_write_time_redaction_and_rbac(env):
    """resolve_contested() redacts restricted IDs/details at write time and enforces audit RBAC."""
    store, engine = env

    n_a = engine.ingest(
        content="VIP 888 tier is gold.",
        entity="vip_888",
        attribute="tier",
        value="gold",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    n_b = engine.ingest(
        content="VIP 888 tier is silver.",
        entity="vip_888",
        attribute="tier",
        value="silver",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    engine.resolve_contested(n_b.id, reviewer_id="auditor_1")

    # Unauthorized role cannot see the RESOLVE_CONTESTED entry
    bot_resolves = [
        e for e in store.get_audit_log(limit=100, caller_role="unverified_bot")
        if e["action"] == "RESOLVE_CONTESTED"
    ]
    assert bot_resolves == []

    # Admin and authorized auditor see the action, but raw loser/winner IDs are redacted in detail
    auditor_resolves = [
        e for e in store.get_audit_log(limit=100, caller_role="compliance_auditor")
        if e["action"] == "RESOLVE_CONTESTED"
    ]
    assert len(auditor_resolves) == 1
    assert n_a.id not in auditor_resolves[0]["detail"]
    assert n_b.id not in auditor_resolves[0]["detail"]
    assert "[REDACTED]" in auditor_resolves[0]["detail"]

    admin_resolves = [
        e for e in store.get_audit_log(limit=100, caller_role="admin")
        if e["action"] == "RESOLVE_CONTESTED"
    ]
    assert len(admin_resolves) == 1
    assert n_a.id not in admin_resolves[0]["detail"]
    assert n_b.id not in admin_resolves[0]["detail"]
    assert "[REDACTED]" in admin_resolves[0]["detail"]


def test_mixed_role_resolve_contested_hides_from_partial_roles_and_allows_admin(env):
    """Multi-node RESOLVE_CONTESTED with differing allowed_roles is hidden from all non-admins."""
    store, engine = env

    # Case 1: Two distinct non-admin roles (role_a vs role_b)
    n_a = engine.ingest(
        content="Case 101 flag is HOLD.",
        entity="case_101",
        attribute="flag",
        value="HOLD",
        allowed_roles=["role_a"],
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    n_b = engine.ingest(
        content="Case 101 flag is CLEAR.",
        entity="case_101",
        attribute="flag",
        value="CLEAR",
        allowed_roles=["role_b"],
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    # Non-admin auditor without access to role_a/role_b cannot resolve this mixed-role conflict
    with pytest.raises(PermissionError):
        engine.resolve_contested(n_a.id, reviewer_id="auditor_1")

    engine.resolve_contested(n_a.id, reviewer_id="admin_1")

    for non_admin in ("all", "unverified_bot", "role_a", "role_b", "compliance_auditor"):
        assert [
            e for e in store.get_audit_log(limit=100, caller_role=non_admin)
            if e["action"] == "RESOLVE_CONTESTED"
        ] == []

    admin_resolves = [
        e for e in store.get_audit_log(limit=100, caller_role="admin")
        if e["action"] == "RESOLVE_CONTESTED"
    ]
    assert len(admin_resolves) == 1
    assert admin_resolves[0]["node_id"] is None
    assert "[REDACTED]" in admin_resolves[0]["detail"]
    for secret in (n_a.id, n_b.id, "case_101", "HOLD", "CLEAR"):
        assert secret not in admin_resolves[0]["detail"]


def test_mixed_role_resolve_contested_with_admin_only_node_hides_from_non_admins(env):
    """If any involved node is admin-only ([]), non-admins authorized for another node must not see the event."""
    store, engine = env

    n_aud = engine.ingest(
        content="Account 202 status is review.",
        entity="acct_202",
        attribute="status",
        value="review",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    n_adm = engine.ingest(
        content="Account 202 status is frozen.",
        entity="acct_202",
        attribute="status",
        value="frozen",
        allowed_roles=[],
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node

    engine.resolve_contested(n_aud.id, reviewer_id="admin_1")

    for non_admin in ("all", "compliance_auditor", "unverified_bot"):
        assert [
            e for e in store.get_audit_log(limit=100, caller_role=non_admin)
            if e["action"] == "RESOLVE_CONTESTED"
        ] == []

    admin_resolves = [
        e for e in store.get_audit_log(limit=100, caller_role="admin")
        if e["action"] == "RESOLVE_CONTESTED"
    ]
    assert len(admin_resolves) == 1
    assert admin_resolves[0]["node_id"] is None
    assert "[REDACTED]" in admin_resolves[0]["detail"]
    for secret in (n_aud.id, n_adm.id, "acct_202", "review", "frozen"):
        assert secret not in admin_resolves[0]["detail"]


def test_resolve_contested_by_authority_mixed_and_uniform_rbac(env):
    """RESOLVE_CONTESTED_BY_AUTHORITY hides mixed-role events from non-admins and preserves uniform-role auditor access."""
    store, engine = env
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
    t3 = datetime(2026, 11, 3, tzinfo=timezone.utc)

    # 1. Mixed-role contested pair including admin-only ([])
    m1 = engine.ingest(
        content="Vault 303 code is X1.",
        entity="vault_303",
        attribute="code",
        value="X1",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    m2 = engine.ingest(
        content="Vault 303 code is Y2.",
        entity="vault_303",
        attribute="code",
        value="Y2",
        allowed_roles=[],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    ).primary_node
    m_win = engine.ingest(
        content="Vault 303 code is X1.",
        entity="vault_303",
        attribute="code",
        value="X1",
        allowed_roles=["compliance_auditor"],
        valid_from=t3,
        provenance=SourceProvenance(source_id="hsm_core", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    ).primary_node

    for non_admin in ("all", "compliance_auditor", "unverified_bot"):
        assert [
            e for e in store.get_audit_log(limit=100, caller_role=non_admin)
            if e["action"] == "RESOLVE_CONTESTED_BY_AUTHORITY"
        ] == []

    admin_auth = [
        e for e in store.get_audit_log(limit=100, caller_role="admin")
        if e["action"] == "RESOLVE_CONTESTED_BY_AUTHORITY"
    ]
    assert len(admin_auth) == 1
    assert admin_auth[0]["node_id"] is None
    assert "[REDACTED]" in admin_auth[0]["detail"]
    for secret in (m1.id, m2.id, m_win.id, "vault_303", "X1", "Y2"):
        assert secret not in admin_auth[0]["detail"]

    # 2. Uniform restricted role (["compliance_auditor"] across all involved nodes) remains visible to compliance_auditor
    engine.ingest(
        content="Client 404 risk is LOW.",
        entity="client_404",
        attribute="risk",
        value="LOW",
        allowed_roles=["compliance_auditor"],
        valid_from=t1,
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="Client 404 risk is HIGH.",
        entity="client_404",
        attribute="risk",
        value="HIGH",
        allowed_roles=["compliance_auditor"],
        valid_from=t2,
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="Client 404 risk is HIGH.",
        entity="client_404",
        attribute="risk",
        value="HIGH",
        allowed_roles=["compliance_auditor"],
        valid_from=t3,
        provenance=SourceProvenance(source_id="kyc_core", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    # Unauthorized non-admin still sees neither event
    assert [
        e for e in store.get_audit_log(limit=100, caller_role="unverified_bot")
        if e["action"] == "RESOLVE_CONTESTED_BY_AUTHORITY"
    ] == []
    # Authorized auditor sees ONLY the uniform-role event (never the mixed-role one)
    auditor_auth = [
        e for e in store.get_audit_log(limit=100, caller_role="compliance_auditor")
        if e["action"] == "RESOLVE_CONTESTED_BY_AUTHORITY"
    ]
    assert len(auditor_auth) == 1
    assert "[REDACTED]" in auditor_auth[0]["detail"]
    assert "kyc_core" in auditor_auth[0]["detail"]
    assert "client_404" not in auditor_auth[0]["detail"]
    assert "HIGH" not in auditor_auth[0]["detail"]
    # Admin sees both events
    assert len([
        e for e in store.get_audit_log(limit=100, caller_role="admin")
        if e["action"] == "RESOLVE_CONTESTED_BY_AUTHORITY"
    ]) == 2


def test_add_edge_audit_explicitly_rejects_redacted_for_non_admins(env):
    """Non-admin callers must never see any ADD_EDGE audit row containing [REDACTED]."""
    store, _ = env
    store.log_audit("ADD_EDGE", None, "[REDACTED] -[DEPENDS_ON]-> [REDACTED]: [REDACTED]")
    assert not any(
        e["action"] == "ADD_EDGE"
        for e in store.get_audit_log(limit=100, caller_role="compliance_auditor")
    )
    assert any(
        e["action"] == "ADD_EDGE"
        for e in store.get_audit_log(limit=100, caller_role="admin")
    )
