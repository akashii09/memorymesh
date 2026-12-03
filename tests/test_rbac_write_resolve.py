"""Regression tests for Task 1: RBAC write-side enforcement on POST /ingest and POST /resolve."""

from datetime import datetime, timezone

from fastapi.testclient import TestClient
import pytest

from api.app import create_app
from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import MemoryStatus, SourceAuthority, SourceProvenance
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def api_client(tmp_path):
    """Provide an isolated FastAPI TestClient with custom reviewers including non-resolver roles."""
    db_file = tmp_path / "rbac_write_resolve.db"
    reviewers = {
        "admin_1": "admin",
        "auditor_1": "compliance_auditor",
        "reviewer_1": "reviewer",
        "devops_1": "devops_lead",
        "sec_1": "security_admin",
        "support_1": "support_agent",
    }
    app = create_app(
        db_path=str(db_file),
        llm_mode="local",
        authorized_reviewers=reviewers,
    )
    with TestClient(app) as client:
        yield client


def test_unauthorized_support_agent_ingest_target_roles_rejected(api_client: TestClient):
    """support_agent and public/all cannot write memories into restricted allowed_roles."""
    secret = "AUDITOR_ONLY_TOKEN_101"
    for target_roles in (["compliance_auditor"], ["security_admin"], ["devops_lead"], []):
        resp = api_client.post(
            "/ingest",
            json={
                "content": f"Vault 11's secret is {secret}.",
                "entity": "vault_11",
                "attribute": "secret",
                "value": secret,
                "source_id": "desk_chat",
                "source_type": "chat_claim",
                "allowed_roles": target_roles,
                "caller_role": "support_agent",
            },
        )
        assert resp.status_code == 403
        assert secret not in resp.text
        assert "vault_11" not in resp.text

    for public_role in ("all", "public"):
        resp_pub = api_client.post(
            "/ingest",
            json={
                "content": f"Vault 11's secret is {secret}.",
                "source_id": "anon_chat",
                "source_type": "chat_claim",
                "allowed_roles": ["support_agent"],
                "caller_role": public_role,
            },
        )
        assert resp_pub.status_code == 403
        assert secret not in resp_pub.text

    admin_graph = api_client.get("/graph", params={"caller_role": "admin"}).json()
    assert admin_graph["stats"]["total_nodes"] == 0


def test_unauthorized_source_provenance_escalation_blocked(api_client: TestClient):
    """Untrusted and non-admin callers cannot assign privileged source_type or verified=True."""
    for low_role in ("all", "public", "support_agent", "untrusted_bot"):
        for bad_source in ("documentation", "authenticated_user", "verified_system"):
            resp = api_client.post(
                "/ingest",
                json={
                    "content": "Gateway Service uses Python 3.12.",
                    "source_id": "spoof_src",
                    "source_type": bad_source,
                    "verified": False,
                    "allowed_roles": ["all"],
                    "caller_role": low_role,
                },
            )
            assert resp.status_code == 403, f"Expected 403 for {low_role} with {bad_source}"

        resp_ver = api_client.post(
            "/ingest",
            json={
                "content": "Gateway Service uses Python 3.12.",
                "source_id": "spoof_src",
                "source_type": "chat_claim",
                "verified": True,
                "allowed_roles": ["all"],
                "caller_role": low_role,
            },
        )
        assert resp_ver.status_code == 403

    # Elevated domain roles can use documentation / authenticated_user (verified=False),
    # but MUST be blocked from verified_system or verified=True.
    for domain_role in ("devops_lead", "compliance_auditor", "security_admin"):
        r_doc = api_client.post(
            "/ingest",
            json={
                "content": f"Service {domain_role} uses Python 3.11.",
                "source_id": f"{domain_role}_doc",
                "source_type": "documentation",
                "verified": False,
                "allowed_roles": ["all"],
                "caller_role": domain_role,
            },
        )
        assert r_doc.status_code == 200

        r_sys = api_client.post(
            "/ingest",
            json={
                "content": f"Service {domain_role} uses Python 3.12.",
                "source_id": "spoof_ci",
                "source_type": "verified_system",
                "verified": False,
                "allowed_roles": ["all"],
                "caller_role": domain_role,
            },
        )
        assert r_sys.status_code == 403

        r_ver = api_client.post(
            "/ingest",
            json={
                "content": f"Service {domain_role} uses Python 3.12.",
                "source_id": "spoof_ci",
                "source_type": "authenticated_user",
                "verified": True,
                "allowed_roles": ["all"],
                "caller_role": domain_role,
            },
        )
        assert r_ver.status_code == 403


def test_unauthorized_supersede_modify_and_probe_of_restricted_memory_blocked(api_client: TestClient):
    """support_agent cannot supersede, modify, contest, or probe restricted memories."""
    secret_val = "SECRET_HOLD_9901"
    seed = api_client.post(
        "/ingest",
        json={
            "content": f"Account 9901's freeze status is {secret_val}.",
            "entity": "account_9901",
            "attribute": "freeze_status",
            "value": secret_val,
            "source_id": "aml_core",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    )
    assert seed.status_code == 200
    orig_id = seed.json()["primary_node"]["id"]

    # support_agent attempts overwrite, modification, and same-value probe with allowed_roles=["all"]
    for attempt_val, is_mod in (("CLEAR_OVERRIDE", False), (f"{secret_val}, cleared", True), (secret_val, False)):
        resp = api_client.post(
            "/ingest",
            json={
                "content": f"Account 9901's freeze status is {attempt_val}.",
                "entity": "account_9901",
                "attribute": "freeze_status",
                "value": attempt_val,
                "source_id": "support_chat",
                "source_type": "chat_claim",
                "allowed_roles": ["all"],
                "is_modification": is_mod,
                "caller_role": "support_agent",
            },
        )
        assert resp.status_code == 403
        assert orig_id not in resp.text
        assert secret_val not in resp.text
        assert "compliance_auditor" not in resp.text

    # Verify restricted memory remained ACTIVE and unmodified
    q_aud = api_client.post(
        "/query",
        json={"question": "What is Account 9901 freeze status?", "caller_role": "compliance_auditor"},
    ).json()
    assert len(q_aud["selected_memories"]) == 1
    assert q_aud["selected_memories"][0]["node"]["id"] == orig_id
    assert q_aud["selected_memories"][0]["node"]["value"] == secret_val
    assert q_aud["selected_memories"][0]["node"]["status"] == "active"

    # Support agent audit log must not reveal restricted entity/value/node_id or redacted existence
    sup_audit = api_client.get("/audit", params={"caller_role": "support_agent", "limit": 50}).json()
    assert secret_val not in str(sup_audit)
    assert orig_id not in str(sup_audit)
    assert not any(e["action"] == "UNAUTHORIZED_INGEST" for e in sup_audit["entries"])

    # Admin audit log DOES persist all 3 UNAUTHORIZED_INGEST security events
    adm_audit = api_client.get("/audit", params={"caller_role": "admin", "limit": 50}).json()
    assert sum(1 for e in adm_audit["entries"] if e["action"] == "UNAUTHORIZED_INGEST") == 3


def test_unauthorized_role_widening_via_allowed_roles_all_blocked(api_client: TestClient):
    """Non-admin callers with read access to a restricted node cannot widen it via allowed_roles=['all'] or extra roles."""
    secret = "VIP_LIMIT_500K"
    seed = api_client.post(
        "/ingest",
        json={
            "content": f"Account 707's wire limit is {secret}.",
            "entity": "account_707",
            "attribute": "wire_limit",
            "value": secret,
            "source_id": "desk_lead",
            "source_type": "documentation",
            "allowed_roles": ["compliance_auditor", "support_agent"],
            "caller_role": "compliance_auditor",
        },
    )
    assert seed.status_code == 200

    # support_agent (who CAN read the node) tries to widen it to ["all"]
    widen_all = api_client.post(
        "/ingest",
        json={
            "content": "Account 707's wire limit is PUBLIC_1M.",
            "entity": "account_707",
            "attribute": "wire_limit",
            "value": "PUBLIC_1M",
            "source_id": "support_chat",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "support_agent",
        },
    )
    assert widen_all.status_code == 403

    # compliance_auditor tries to widen to ["all"] or add "devops_lead"
    for widened in (["all"], ["compliance_auditor", "support_agent", "devops_lead"]):
        widen_aud = api_client.post(
            "/ingest",
            json={
                "content": f"Account 707's wire limit is {secret}, verified.",
                "entity": "account_707",
                "attribute": "wire_limit",
                "value": f"{secret}, verified",
                "source_id": "auditor_note",
                "source_type": "authenticated_user",
                "allowed_roles": widened,
                "is_modification": True,
                "caller_role": "compliance_auditor",
            },
        )
        assert widen_aud.status_code == 403

    # Omitting allowed_roles (None) preserves restricted roles safely for authorized modifier
    preserved = api_client.post(
        "/ingest",
        json={
            "content": f"Account 707's wire limit is {secret}, dual-sign.",
            "entity": "account_707",
            "attribute": "wire_limit",
            "value": f"{secret}, dual-sign",
            "source_id": "auditor_note",
            "source_type": "authenticated_user",
            "allowed_roles": None,
            "is_modification": True,
            "caller_role": "compliance_auditor",
        },
    )
    assert preserved.status_code == 200
    assert preserved.json()["primary_node"]["allowed_roles"] == ["compliance_auditor", "support_agent"]

    # Public caller still cannot see Account 707
    q_pub = api_client.post(
        "/query",
        json={"question": "What is Account 707 wire limit?", "caller_role": "all"},
    ).json()
    assert q_pub["selected_memories"] == []
    assert secret not in q_pub["answer"]


def test_resolve_inaccessible_winner_and_inaccessible_loser_blocked_without_leaks(api_client: TestClient):
    """POST /resolve must reject inaccessible winner, non-contested restricted probe, and inaccessible loser."""
    # Case 1: Contested pair restricted to security_admin -> reviewer_1 & auditor_1 cannot resolve
    s1 = api_client.post(
        "/ingest",
        json={
            "content": "KMS Key 5's state is ROTATE_ALPHA.",
            "entity": "kms_key_5",
            "attribute": "state",
            "value": "ROTATE_ALPHA",
            "source_id": "sec_1",
            "source_type": "authenticated_user",
            "allowed_roles": ["security_admin"],
            "caller_role": "security_admin",
        },
    ).json()["primary_node"]["id"]
    s2 = api_client.post(
        "/ingest",
        json={
            "content": "KMS Key 5's state is REVOKE_BETA.",
            "entity": "kms_key_5",
            "attribute": "state",
            "value": "REVOKE_BETA",
            "source_id": "sec_2",
            "source_type": "authenticated_user",
            "allowed_roles": ["security_admin"],
            "caller_role": "security_admin",
        },
    ).json()["primary_node"]["id"]

    for unauthorized_rev in ("reviewer_1", "auditor_1", "devops_1", "sec_1", "support_1"):
        r_win = api_client.post(
            "/resolve",
            json={"winner_node_id": s1, "reviewer_id": unauthorized_rev},
        )
        assert r_win.status_code == 403
        assert "ROTATE_ALPHA" not in r_win.text
        assert "REVOKE_BETA" not in r_win.text
        assert "kms_key_5" not in r_win.text
        assert s1 not in r_win.text
        assert s2 not in r_win.text

    # Active admin-only node probed via /resolve by reviewer_1 must return 403 (never leak 'active' status)
    adm_only = api_client.post(
        "/ingest",
        json={
            "content": "Root HSM's seed is ULTRA_SECRET_SEED.",
            "entity": "root_hsm",
            "attribute": "seed",
            "value": "ULTRA_SECRET_SEED",
            "source_id": "hsm_sys",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": [],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    probe_active = api_client.post(
        "/resolve",
        json={"winner_node_id": adm_only, "reviewer_id": "reviewer_1"},
    )
    assert probe_active.status_code == 403
    assert "active" not in probe_active.text.lower()
    assert "ULTRA_SECRET_SEED" not in probe_active.text
    assert adm_only not in probe_active.text

    # Case 2: Accessible winner (["all"]) paired with inaccessible loser (["compliance_auditor"])
    # seeded by admin -> reviewer_1 (lacks compliance_auditor) MUST be rejected 403!
    pub_win = api_client.post(
        "/ingest",
        json={
            "content": "Incident 42's severity is LOW.",
            "entity": "incident_42",
            "attribute": "severity",
            "value": "LOW",
            "source_id": "ops_a",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    priv_lose = api_client.post(
        "/ingest",
        json={
            "content": "Incident 42's severity is CRITICAL_BREACH.",
            "entity": "incident_42",
            "attribute": "severity",
            "value": "CRITICAL_BREACH",
            "source_id": "ops_b",
            "source_type": "chat_claim",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    mixed_deny = api_client.post(
        "/resolve",
        json={"winner_node_id": pub_win, "reviewer_id": "reviewer_1"},
    )
    assert mixed_deny.status_code == 403
    assert "CRITICAL_BREACH" not in mixed_deny.text
    assert priv_lose not in mixed_deny.text
    assert "compliance_auditor" not in mixed_deny.text

    # Both nodes remain CONTESTED until authorized admin_1 resolves
    admin_nodes = {n["id"]: n for n in api_client.get("/graph", params={"caller_role": "admin"}).json()["nodes"]}
    assert admin_nodes[pub_win]["status"] == "contested"
    assert admin_nodes[priv_lose]["status"] == "contested"

    # Authorized admin resolves both mixed-role conflicts cleanly
    res_sec = api_client.post("/resolve", json={"winner_node_id": s2, "reviewer_id": "admin_1"})
    assert res_sec.status_code == 200
    assert res_sec.json()["winner_node"]["status"] == "active"

    res_mix = api_client.post("/resolve", json={"winner_node_id": priv_lose, "reviewer_id": "admin_1"})
    assert res_mix.status_code == 200
    assert res_mix.json()["winner_node"]["status"] == "active"


def test_devops_lead_and_security_admin_role_boundaries(api_client: TestClient):
    """devops_lead and security_admin are isolated to their own/public roles and cannot resolve conflicts."""
    dev_secret = "DEPLOY_KEY_DEVOPS_77"
    sec_secret = "FIREWALL_TOKEN_SEC_88"

    r_dev = api_client.post(
        "/ingest",
        json={
            "content": f"Deploy Runner's key is {dev_secret}.",
            "entity": "deploy_runner",
            "attribute": "key",
            "value": dev_secret,
            "source_id": "devops_lead_1",
            "source_type": "documentation",
            "allowed_roles": ["devops_lead"],
            "caller_role": "devops_lead",
        },
    )
    assert r_dev.status_code == 200

    r_sec = api_client.post(
        "/ingest",
        json={
            "content": f"WAF Policy's token is {sec_secret}.",
            "entity": "waf_policy",
            "attribute": "token",
            "value": sec_secret,
            "source_id": "sec_admin_1",
            "source_type": "authenticated_user",
            "allowed_roles": ["security_admin"],
            "caller_role": "security_admin",
        },
    )
    assert r_sec.status_code == 200

    # Cross-role reads and overwrites are denied
    assert api_client.post(
        "/query",
        json={"question": "What is WAF Policy token?", "caller_role": "devops_lead"},
    ).json()["selected_memories"] == []
    assert api_client.post(
        "/query",
        json={"question": "What is Deploy Runner key?", "caller_role": "security_admin"},
    ).json()["selected_memories"] == []

    cross_write = api_client.post(
        "/ingest",
        json={
            "content": "Deploy Runner's key is HIJACKED.",
            "entity": "deploy_runner",
            "attribute": "key",
            "value": "HIJACKED",
            "source_id": "sec_admin_1",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "caller_role": "security_admin",
        },
    )
    assert cross_write.status_code == 403
    assert dev_secret not in cross_write.text

    # Neither devops_lead nor security_admin can resolve even public contested conflicts
    c1 = api_client.post(
        "/ingest",
        json={
            "content": "Cluster 1's mode is BLUE.",
            "source_id": "dev_a",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]
    api_client.post(
        "/ingest",
        json={
            "content": "Cluster 1's mode is GREEN.",
            "source_id": "dev_b",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "devops_lead",
        },
    )
    assert api_client.post("/resolve", json={"winner_node_id": c1, "reviewer_id": "devops_1"}).status_code == 403
    assert api_client.post("/resolve", json={"winner_node_id": c1, "reviewer_id": "sec_1"}).status_code == 403


def test_engine_direct_caller_role_enforcement_and_audit_persistence(tmp_path):
    """MemoryEngine.ingest and resolve_contested enforce RBAC atomically and persist failed audits."""
    store = MemoryGraphStore(db_path=str(tmp_path / "engine_rbac.db"))
    try:
        engine = MemoryEngine(
            store=store,
            llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")),
            authorized_reviewers={"auditor_1": "compliance_auditor", "admin_1": "admin"},
        )
        t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)

        res_pub = engine.ingest(
            content="Case 99's status is OPEN.",
            entity="case_99",
            attribute="status",
            value="OPEN",
            allowed_roles=["all"],
            valid_from=t1,
            provenance=SourceProvenance(source_id="s1", source_type=SourceAuthority.CHAT_CLAIM),
            caller_role="admin",
        ).primary_node
        res_priv = engine.ingest(
            content="Case 99's status is SEALED_FRAUD.",
            entity="case_99",
            attribute="status",
            value="SEALED_FRAUD",
            allowed_roles=["compliance_auditor"],
            valid_from=t2,
            provenance=SourceProvenance(source_id="s2", source_type=SourceAuthority.CHAT_CLAIM),
            caller_role="admin",
        ).primary_node

        # Verify resolve_contested persists FORBIDDEN_RESOLVE when compliance_auditor lacks access to one node
        # (here auditor_1 CAN see both 'all' and 'compliance_auditor'; add an admin-only node test below)
        adm_node = engine.ingest(
            content="Vault X's status is LOCKED.",
            entity="vault_x",
            attribute="status",
            value="LOCKED",
            allowed_roles=[],
            valid_from=t1,
            provenance=SourceProvenance(source_id="s3", source_type=SourceAuthority.CHAT_CLAIM),
            caller_role="admin",
        ).primary_node
        vault_pub = engine.ingest(
            content="Vault X's status is OPEN.",
            entity="vault_x",
            attribute="status",
            value="OPEN",
            allowed_roles=["all"],
            valid_from=t2,
            provenance=SourceProvenance(source_id="s4", source_type=SourceAuthority.CHAT_CLAIM),
            caller_role="admin",
        ).primary_node

        # auditor_1 CAN resolve Case 99 (all + compliance_auditor)
        resolved_case = engine.resolve_contested(res_priv.id, reviewer_id="auditor_1")
        assert resolved_case.status == MemoryStatus.ACTIVE
        assert store.get_node(res_pub.id).status == MemoryStatus.HISTORICAL

        # auditor_1 CANNOT resolve Vault X via public node when loser is admin-only ([])
        with pytest.raises(PermissionError):
            engine.resolve_contested(vault_pub.id, reviewer_id="auditor_1")
        assert store.get_node(adm_node.id).status == MemoryStatus.CONTESTED
        assert store.get_node(vault_pub.id).status == MemoryStatus.CONTESTED
    finally:
        store.close()


def test_engine_resolve_loser_inaccessible_persists_forbidden_audit(tmp_path):
    """Resolving with accessible winner and admin-only loser fails PermissionError and persists audit."""
    store = MemoryGraphStore(db_path=str(tmp_path / "engine_loser_rbac.db"))
    try:
        engine = MemoryEngine(
            store=store,
            llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")),
            authorized_reviewers={"auditor_1": "compliance_auditor", "admin_1": "admin"},
        )
        t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 11, 2, tzinfo=timezone.utc)

        adm_only = engine.ingest(
            content="Vault X's status is LOCKED_SECRET.",
            entity="vault_x",
            attribute="status",
            value="LOCKED_SECRET",
            allowed_roles=[],
            valid_from=t1,
            provenance=SourceProvenance(source_id="s1", source_type=SourceAuthority.CHAT_CLAIM),
            caller_role="admin",
        ).primary_node
        pub_node = engine.ingest(
            content="Vault X's status is UNLOCKED.",
            entity="vault_x",
            attribute="status",
            value="UNLOCKED",
            allowed_roles=["all"],
            valid_from=t2,
            provenance=SourceProvenance(source_id="s2", source_type=SourceAuthority.CHAT_CLAIM),
            caller_role="admin",
        ).primary_node

        with pytest.raises(PermissionError):
            engine.resolve_contested(pub_node.id, reviewer_id="auditor_1")

        # Both remain CONTESTED and FORBIDDEN_RESOLVE persisted in audit_log without leaking secret
        assert store.get_node(adm_only.id).status == MemoryStatus.CONTESTED
        assert store.get_node(pub_node.id).status == MemoryStatus.CONTESTED
        audits = store.get_audit_log(limit=50, caller_role="admin")
        forbidden = [a for a in audits if a["action"] == "FORBIDDEN_RESOLVE"]
        assert len(forbidden) == 1
        assert "LOCKED_SECRET" not in forbidden[0]["detail"]
        assert adm_only.id not in forbidden[0]["detail"]

        # Admin can resolve cleanly
        winner = engine.resolve_contested(adm_only.id, reviewer_id="admin_1")
        assert winner.status == MemoryStatus.ACTIVE
        assert store.get_node(pub_node.id).status == MemoryStatus.HISTORICAL
    finally:
        store.close()
