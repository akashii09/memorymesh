"""
End-to-End Functional Test Suite for MemoryMesh (Isolated Temporary Databases Only).

Stage 1: Full lifecycle and conflict workflows across REST endpoints and SQLite persistence.
"""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def test_stage1_e2e_full_lifecycle_supersede_cascade_verify_timetravel_and_stats_consistency(
    tmp_path: Path,
):
    """Verify full lifecycle: /health -> /ingest -> SUPERSEDE + cascade -> /stats & /graph -> /query & time-travel -> /verify -> /audit."""
    db_file = tmp_path / "stage1_lifecycle.db"
    client = TestClient(create_app(db_path=str(db_file), llm_mode="local"))

    # 1. Health, empty stats, and read-only benchmark report check
    health = client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["llm_provider"] == "local"
    assert h_json["db_name"] == "stage1_lifecycle.db"
    assert h_json["benchmark_report_available"] is True

    bench = client.get("/benchmarks/report")
    assert bench.status_code == 200
    b_json = bench.json()
    assert b_json["tracks"]["structured"]["evaluated_scenario_count"] == 100
    assert b_json["tracks"]["raw_nl"]["evaluated_scenario_count"] == 86
    assert b_json["tracks"]["raw_nl"]["not_supported_scenario_count"] == 14

    empty_stats = client.get("/stats", params={"caller_role": "all"}).json()
    assert empty_stats["total_memories"] == 0
    assert empty_stats["total_edges"] == 0

    t1 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t1_dep = datetime(2026, 10, 1, 9, 5, tzinfo=timezone.utc)
    t_hist = datetime(2026, 10, 15, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)

    # 2. Initial Gateway Service memory (documentation)
    gw_old = client.post(
        "/ingest",
        json={
            "content": "Gateway Service uses Python 3.10.",
            "entity": "gateway_service",
            "attribute": "python_version",
            "value": "3.10",
            "source_id": "ops_wiki",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "valid_from": _iso(t1),
            "caller_role": "devops_lead",
        },
    )
    assert gw_old.status_code == 200
    gw_old_body = gw_old.json()
    assert gw_old_body["action"] == "add_new"
    gw_old_id = gw_old_body["primary_node"]["id"]

    # 3. Dependent Auth Sidecar memory (verified_system -> admin)
    sidecar = client.post(
        "/ingest",
        json={
            "content": "Auth Sidecar's base runtime is python:3.10-slim.",
            "entity": "auth_sidecar",
            "attribute": "base_runtime",
            "value": "python:3.10-slim",
            "source_id": "build_svc",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "depends_on_ids": [gw_old_id],
            "valid_from": _iso(t1_dep),
            "caller_role": "admin",
        },
    )
    assert sidecar.status_code == 200
    sidecar_body = sidecar.json()
    assert sidecar_body["action"] == "add_new"
    sidecar_id = sidecar_body["primary_node"]["id"]

    # 4. Higher-authority upgrade supersedes Gateway 3.10 and cascades NEEDS_REVIEW to Auth Sidecar
    gw_new = client.post(
        "/ingest",
        json={
            "content": "Gateway Service migrated to Python 3.12.",
            "entity": "gateway_service",
            "attribute": "python_version",
            "value": "3.12",
            "source_id": "ci_webhook",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "valid_from": _iso(t2),
            "caller_role": "admin",
        },
    )
    assert gw_new.status_code == 200
    gw_new_body = gw_new.json()
    assert gw_new_body["action"] == "supersede"
    gw_new_id = gw_new_body["primary_node"]["id"]
    assert any(sidecar_id in alert and "NEEDS_REVIEW" in alert for alert in gw_new_body["cascade_alerts"])

    # 5. Cross-endpoint consistency across /stats and /graph (including filters)
    stats = client.get("/stats", params={"caller_role": "all"}).json()
    assert stats["total_memories"] == 3
    assert stats["active_memories"] == 1
    assert stats["historical_memories"] == 1
    assert stats["needs_review_memories"] == 1
    assert stats["contested_memories"] == 0
    assert stats["rejected_memories"] == 0
    assert stats["total_edges"] == 2

    graph_all = client.get("/graph", params={"caller_role": "all"}).json()
    assert graph_all["stats"]["total_nodes"] == stats["total_memories"] == 3
    assert graph_all["stats"]["total_edges"] == stats["total_edges"] == 2
    by_id = {n["id"]: n for n in graph_all["nodes"]}
    assert by_id[gw_old_id]["status"] == "historical"
    assert by_id[gw_new_id]["status"] == "active"
    assert by_id[sidecar_id]["status"] == "needs_review"

    graph_rev = client.get(
        "/graph", params={"caller_role": "all", "status": "needs_review"}
    ).json()
    assert [n["id"] for n in graph_rev["nodes"]] == [sidecar_id]

    graph_sup = client.get(
        "/graph", params={"caller_role": "all", "edge_type": "SUPERSEDES"}
    ).json()
    assert len(graph_sup["edges"]) == 1
    assert graph_sup["edges"][0]["source_node_id"] == gw_new_id
    assert graph_sup["edges"][0]["target_node_id"] == gw_old_id

    # 6. Current query vs point-in-time historical query vs dependent warning query
    q_curr = client.post(
        "/query",
        json={"question": "What Python version does Gateway Service use?", "caller_role": "all"},
    ).json()
    selected_curr_ids = [m["node"]["id"] for m in q_curr["selected_memories"]]
    assert selected_curr_ids == [gw_new_id]
    assert q_curr["selected_memories"][0]["node"]["value"] == "3.12"
    assert gw_old_id not in selected_curr_ids
    # Entity-aware retrieval excludes unrelated Auth Sidecar on an exact Gateway Service query
    assert sidecar_id not in selected_curr_ids
    assert any(
        e["node_id"] == gw_old_id and e["reason"] == "historical_outdated"
        for e in q_curr["excluded_memories"]
    )

    q_hist = client.post(
        "/query",
        json={
            "question": "What Python version does Gateway Service use?",
            "caller_role": "all",
            "as_of": _iso(t_hist),
        },
    ).json()
    selected_hist_ids = [m["node"]["id"] for m in q_hist["selected_memories"]]
    assert selected_hist_ids == [gw_old_id]
    assert q_hist["selected_memories"][0]["node"]["value"] == "3.10"
    assert gw_new_id not in selected_hist_ids
    assert sidecar_id not in selected_hist_ids
    assert any(
        e["node_id"] == gw_new_id and e["reason"] == "not_yet_valid"
        for e in q_hist["excluded_memories"]
    )

    q_dep = client.post(
        "/query",
        json={"question": "What is Auth Sidecar's base runtime?", "caller_role": "all"},
    ).json()
    assert [m["node"]["id"] for m in q_dep["selected_memories"]] == [sidecar_id]
    assert any("NEEDS_REVIEW" in w for w in q_dep["warnings"])
    assert "NEEDS_REVIEW" in q_dep["answer"]

    # 7. Verify downstream node back to ACTIVE via /nodes/{node_id}/verify
    ver = client.post(
        f"/nodes/{sidecar_id}/verify",
        json={"reviewer_id": "auditor_1"},
    )
    assert ver.status_code == 200
    assert ver.json()["node"]["status"] == "active"

    stats_after_verify = client.get("/stats", params={"caller_role": "all"}).json()
    assert stats_after_verify["active_memories"] == 2
    assert stats_after_verify["needs_review_memories"] == 0

    audits = client.get("/audit", params={"caller_role": "all", "limit": 50}).json()["entries"]
    assert any(a["action"] == "VERIFY_NODE" and a["node_id"] == sidecar_id for a in audits)

    # 8. Inspect actual SQLite rows directly (read-only) to confirm persisted DB state matches APIs
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    db_statuses = dict(conn.execute("SELECT id, status FROM memory_nodes").fetchall())
    old_valid_to = conn.execute(
        "SELECT valid_to FROM memory_nodes WHERE id = ?", (gw_old_id,)
    ).fetchone()[0]
    conn.close()
    assert db_statuses == {gw_old_id: "historical", sidecar_id: "active", gw_new_id: "active"}
    assert datetime.fromisoformat(old_valid_to) == t2


def test_stage1_e2e_conflict_lifecycle_dedup_corroboration_lower_reject_and_resolve(
    tmp_path: Path,
):
    """Verify dedup, corroboration boost, lower-authority reject, equal-authority CONTEST, and /resolve timeline."""
    db_file = tmp_path / "stage1_conflicts.db"
    client = TestClient(create_app(db_path=str(db_file)))

    t1 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t_mid = datetime(2026, 10, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 15, 9, 0, tzinfo=timezone.utc)
    t_after = datetime(2026, 10, 20, 0, 0, tzinfo=timezone.utc)

    # 1. Deduplication & distinct-source corroboration on api_gw.rate_limit
    first = client.post(
        "/ingest",
        json={
            "content": "API Gateway rate limit is 100 rpm.",
            "entity": "api_gw",
            "attribute": "rate_limit",
            "value": "100 rpm",
            "source_id": "ops_doc_1",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "valid_from": _iso(t1),
            "caller_role": "devops_lead",
        },
    ).json()
    base_id = first["primary_node"]["id"]
    assert first["action"] == "add_new"

    dup = client.post(
        "/ingest",
        json={
            "content": "API Gateway rate limit is  100   rpm.",
            "entity": "api_gw",
            "attribute": "rate_limit",
            "value": " 100   rpm ",
            "source_id": "ops_doc_1",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "devops_lead",
        },
    ).json()
    assert dup["action"] == "merge"
    assert dup["primary_node"]["id"] == base_id
    assert dup["primary_node"]["confidence"] == 0.75
    assert dup["primary_node"]["corroboration_count"] == 1

    corr = client.post(
        "/ingest",
        json={
            "content": "API Gateway rate limit is 100 rpm.",
            "entity": "api_gw",
            "attribute": "rate_limit",
            "value": "100 rpm",
            "source_id": "sre_runbook_2",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "devops_lead",
        },
    ).json()
    assert corr["action"] == "merge"
    assert corr["primary_node"]["id"] == base_id
    assert corr["primary_node"]["corroboration_count"] == 2
    assert corr["primary_node"]["confidence"] == 0.77

    # 2. Lower-authority contradiction must be REJECTED without overwriting 100 rpm
    low_rej = client.post(
        "/ingest",
        json={
            "content": "API Gateway rate limit is 999 rpm.",
            "entity": "api_gw",
            "attribute": "rate_limit",
            "value": "999 rpm",
            "source_id": "random_chat",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "support_agent",
        },
    ).json()
    assert low_rej["action"] == "reject"
    assert low_rej["primary_node"]["status"] == "rejected"
    assert low_rej["edges_created"][0]["edge_type"] == "CONTRADICTS"

    stats_mid = client.get("/stats", params={"caller_role": "all"}).json()
    assert stats_mid["total_memories"] == 2
    assert stats_mid["active_memories"] == 1
    assert stats_mid["rejected_memories"] == 1
    assert stats_mid["duplicates_eliminated"] == 2
    assert stats_mid["duplicate_breakdown"] == {
        "same_source_dedups": 1,
        "contest_duplicates_ignored": 0,
        "corroboration_merges": 1,
    }

    # 3. Equal-authority conflict creates CONTESTED dispute preserved for human review
    c1 = client.post(
        "/ingest",
        json={
            "content": "Region EU failover mode is ACTIVE_PASSIVE.",
            "entity": "region_eu",
            "attribute": "failover_mode",
            "value": "ACTIVE_PASSIVE",
            "source_id": "sre_alice",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "valid_from": _iso(t1),
            "caller_role": "devops_lead",
        },
    ).json()
    c2 = client.post(
        "/ingest",
        json={
            "content": "Region EU failover mode is ACTIVE_ACTIVE.",
            "entity": "region_eu",
            "attribute": "failover_mode",
            "value": "ACTIVE_ACTIVE",
            "source_id": "sre_bob",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "valid_from": _iso(t2),
            "caller_role": "devops_lead",
        },
    ).json()
    c1_id = c1["primary_node"]["id"]
    c2_id = c2["primary_node"]["id"]
    assert c2["action"] == "contest"
    assert "human review required" in c2["explanation"].lower()

    conflicts = client.get("/conflicts", params={"caller_role": "compliance_auditor"}).json()
    assert conflicts["count"] == 1
    grp = conflicts["conflicts"][0]
    assert grp["entity"] == "region_eu"
    assert grp["attribute"] == "failover_mode"
    assert grp["claim_count"] == 2
    assert grp["resolvable_by_role"] is True
    assert {c["node_id"] for c in grp["claims"]} == {c1_id, c2_id}

    q_contested = client.post(
        "/query",
        json={"question": "What is Region EU failover mode?", "caller_role": "all"},
    ).json()
    assert q_contested["selected_memories"] == []
    assert any("Conflict Alert" in w for w in q_contested["warnings"])

    # 4. Resolve contested conflict via POST /resolve
    resolved = client.post(
        "/resolve",
        json={"winner_node_id": c2_id, "reviewer_id": "auditor_1"},
    )
    assert resolved.status_code == 200
    r_body = resolved.json()
    assert r_body["winner_node"]["id"] == c2_id
    assert r_body["winner_node"]["status"] == "active"
    assert [l["id"] for l in r_body["loser_nodes"]] == [c1_id]
    assert r_body["loser_nodes"][0]["status"] == "historical"
    assert datetime.fromisoformat(r_body["loser_nodes"][0]["valid_to"]) == t2

    # Conflict queue empties, retrieval works cleanly for both current and historical times
    assert client.get("/conflicts", params={"caller_role": "admin"}).json()["count"] == 0

    q_now = client.post(
        "/query",
        json={"question": "What is Region EU failover mode?", "caller_role": "all"},
    ).json()
    assert [m["node"]["id"] for m in q_now["selected_memories"]] == [c2_id]
    assert q_now["selected_memories"][0]["node"]["value"] == "ACTIVE_ACTIVE"
    assert not any("Conflict Alert" in w for w in q_now["warnings"])

    q_between = client.post(
        "/query",
        json={
            "question": "What is Region EU failover mode?",
            "caller_role": "all",
            "as_of": _iso(t_after),
        },
    ).json()
    assert [m["node"]["id"] for m in q_between["selected_memories"]] == [c2_id]

    q_past = client.post(
        "/query",
        json={
            "question": "What is Region EU failover mode?",
            "caller_role": "all",
            "as_of": _iso(t_mid),
        },
    ).json()
    assert [m["node"]["id"] for m in q_past["selected_memories"]] == [c1_id]

    audits = client.get("/audit", params={"caller_role": "admin", "limit": 50}).json()["entries"]
    assert any(
        a["action"] == "RESOLVE_CONTESTED" and c2_id in a["detail"] and c1_id in a["detail"]
        for a in audits
    )
    assert any(a["action"] == "DEDUP_SAME_SOURCE" and a["node_id"] == base_id for a in audits)
    assert any(a["action"] == "CORROBORATE_MERGE" and a["node_id"] == base_id for a in audits)


def test_stage1_e2e_guided_demo_sequence_cross_endpoint_consistency(tmp_path: Path):
    """Replicate the exact 5-claim Guided Demo flow against a clean temp DB and verify totals."""
    db_file = tmp_path / "stage1_guided_demo.db"
    client = TestClient(create_app(db_path=str(db_file)))

    n1 = client.post(
        "/ingest",
        json={
            "content": "Gateway Service uses Python 3.10.",
            "source_id": "ops_wiki",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).json()
    n2 = client.post(
        "/ingest",
        json={
            "content": "Auth Sidecar's base runtime is python:3.10-slim.",
            "source_id": "build_svc",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "depends_on_ids": [n1["primary_node"]["id"]],
            "caller_role": "admin",
        },
    ).json()
    n3 = client.post(
        "/ingest",
        json={
            "content": "Gateway Service migrated to Python 3.12.",
            "source_id": "ci_webhook",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).json()
    n4 = client.post(
        "/ingest",
        json={
            "content": "Account 9901's freeze status is HOLD_FRAUD.",
            "source_id": "auditor_alpha",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    ).json()
    n5 = client.post(
        "/ingest",
        json={
            "content": "Account 9901's freeze status is CLEAR_NORMAL.",
            "source_id": "auditor_beta",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    ).json()

    assert n3["action"] == "supersede"
    assert n5["action"] == "contest"

    # Admin sees all 5 nodes & 1 restricted conflict; public sees 3 public nodes & 0 conflicts
    s_admin = client.get("/stats", params={"caller_role": "admin"}).json()
    assert s_admin["total_memories"] == 5
    assert s_admin["active_memories"] == 1
    assert s_admin["historical_memories"] == 1
    assert s_admin["needs_review_memories"] == 1
    assert s_admin["contested_memories"] == 2
    assert s_admin["contested_groups"] == 1

    s_public = client.get("/stats", params={"caller_role": "all"}).json()
    assert s_public["total_memories"] == 3
    assert s_public["contested_memories"] == 0
    assert s_public["contested_groups"] == 0

    # Verify idempotency guard detection matches frontend alreadySeeded rule
    g_public = client.get("/graph", params={"caller_role": "all"}).json()
    assert any(n["entity"] == "gateway_service" and n["value"] == "3.12" for n in g_public["nodes"])
    assert len(g_public["nodes"]) == 3
    assert n2["primary_node"]["id"] in {n["id"] for n in g_public["nodes"]}
    assert n4["primary_node"]["id"] not in {n["id"] for n in g_public["nodes"]}


# ==============================================================================
# Stage 2: RBAC and Zero-Leakage Matrix (All 6 Roles + Separate public/all Check)
# ==============================================================================

def test_stage2_rbac_matrix_all_roles_read_query_stats_graph_conflicts_audit(tmp_path: Path):
    """Test all roles (public, all, support_agent, devops_lead, compliance_auditor, security_admin, admin) across all read APIs."""
    db_file = tmp_path / "stage2_rbac_read_matrix.db"
    client = TestClient(create_app(db_path=str(db_file)))

    def ingest_as_admin(**kwargs):
        resp = client.post("/ingest", json={**kwargs, "caller_role": "admin"})
        assert resp.status_code == 200, resp.text
        return resp.json()["primary_node"]["id"]

    # Seed clearly distinguishable records for every role tier
    pub_id = ingest_as_admin(
        content="Vault Gateway status is PUBLIC_BANNER_OK.",
        entity="pub_service",
        attribute="status",
        value="PUBLIC_BANNER_OK",
        source_id="ops_pub",
        source_type="documentation",
        allowed_roles=["all"],
    )
    sup_id = ingest_as_admin(
        content="Vault Support Desk token is SUPPORT_ONLY_SECRET_11.",
        entity="sup_service",
        attribute="token",
        value="SUPPORT_ONLY_SECRET_11",
        source_id="sup_sys",
        source_type="authenticated_user",
        allowed_roles=["support_agent"],
    )
    dev_id = ingest_as_admin(
        content="Vault Deploy Pipeline key is DEVOPS_ONLY_SECRET_22.",
        entity="dev_service",
        attribute="deploy_key",
        value="DEVOPS_ONLY_SECRET_22",
        source_id="ci_sys",
        source_type="verified_system",
        verified=True,
        allowed_roles=["devops_lead"],
    )
    comp_id = ingest_as_admin(
        content="Vault Audit Ledger flag is COMPLIANCE_ONLY_SECRET_33.",
        entity="comp_service",
        attribute="audit_flag",
        value="COMPLIANCE_ONLY_SECRET_33",
        source_id="aud_sys",
        source_type="verified_system",
        verified=True,
        allowed_roles=["compliance_auditor"],
    )
    sec_id = ingest_as_admin(
        content="Vault HSM Root Secret is SECADMIN_ONLY_SECRET_44.",
        entity="sec_service",
        attribute="hsm_secret",
        value="SECADMIN_ONLY_SECRET_44",
        source_id="sec_sys",
        source_type="verified_system",
        verified=True,
        allowed_roles=["security_admin"],
    )
    adm_id = ingest_as_admin(
        content="Vault Master Override is ADMIN_ONLY_SECRET_55.",
        entity="adm_service",
        attribute="master_override",
        value="ADMIN_ONLY_SECRET_55",
        source_id="root_sys",
        source_type="verified_system",
        verified=True,
        allowed_roles=[],
    )

    # Cross-role dependency edge: compliance node depends on public node (must be hidden from non-compliance/non-admin)
    comp_dep_id = ingest_as_admin(
        content="Vault Compliance Binding requires COMPLIANCE_DEP_SECRET_66.",
        entity="comp_binding",
        attribute="binding",
        value="COMPLIANCE_DEP_SECRET_66",
        source_id="aud_sys",
        source_type="authenticated_user",
        allowed_roles=["compliance_auditor"],
        depends_on_ids=[pub_id],
    )

    # Restricted CONTESTED conflict for compliance_auditor
    comp_c1 = ingest_as_admin(
        content="Vault Escrow Hold is AUDIT_SECRET_ALPHA.",
        entity="comp_dispute",
        attribute="escrow_hold",
        value="AUDIT_SECRET_ALPHA",
        source_id="aud_a",
        source_type="authenticated_user",
        allowed_roles=["compliance_auditor"],
    )
    comp_c2 = ingest_as_admin(
        content="Vault Escrow Hold is AUDIT_SECRET_BETA.",
        entity="comp_dispute",
        attribute="escrow_hold",
        value="AUDIT_SECRET_BETA",
        source_id="aud_b",
        source_type="authenticated_user",
        allowed_roles=["compliance_auditor"],
    )

    # Restricted CONTESTED conflict for security_admin
    sec_c1 = ingest_as_admin(
        content="Vault Firewall Lockdown is SEC_SECRET_OMEGA.",
        entity="sec_dispute",
        attribute="lockdown",
        value="SEC_SECRET_OMEGA",
        source_id="sec_a",
        source_type="authenticated_user",
        allowed_roles=["security_admin"],
    )
    sec_c2 = ingest_as_admin(
        content="Vault Firewall Lockdown is SEC_SECRET_GAMMA.",
        entity="sec_dispute",
        attribute="lockdown",
        value="SEC_SECRET_GAMMA",
        source_id="sec_b",
        source_type="authenticated_user",
        allowed_roles=["security_admin"],
    )

    # Confirm all 11 records actually exist in SQLite DB
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    assert conn.execute("SELECT count(*) FROM memory_nodes").fetchone()[0] == 11
    conn.close()

    all_records = {
        "PUBLIC_BANNER_OK": pub_id,
        "SUPPORT_ONLY_SECRET_11": sup_id,
        "DEVOPS_ONLY_SECRET_22": dev_id,
        "COMPLIANCE_ONLY_SECRET_33": comp_id,
        "SECADMIN_ONLY_SECRET_44": sec_id,
        "ADMIN_ONLY_SECRET_55": adm_id,
        "COMPLIANCE_DEP_SECRET_66": comp_dep_id,
        "AUDIT_SECRET_ALPHA": comp_c1,
        "AUDIT_SECRET_BETA": comp_c2,
        "SEC_SECRET_OMEGA": sec_c1,
        "SEC_SECRET_GAMMA": sec_c2,
    }

    role_expectations = {
        "public": {
            "visible_ids": {pub_id},
            "expected_total": 1,
            "expected_conflicts": 0,
            "expected_edges": 0,
            "probe_queries": [
                "What is Vault Support Desk token?",
                "What is Vault Deploy Pipeline key?",
                "What is Vault Audit Ledger flag?",
                "What is Vault HSM Root Secret?",
                "What is Vault Master Override?",
            ],
        },
        "all": {
            "visible_ids": {pub_id},
            "expected_total": 1,
            "expected_conflicts": 0,
            "expected_edges": 0,
            "probe_queries": [
                "What is Vault Support Desk token?",
                "What is Vault Deploy Pipeline key?",
                "What is Vault Audit Ledger flag?",
                "What is Vault HSM Root Secret?",
                "What is Vault Master Override?",
            ],
        },
        "support_agent": {
            "visible_ids": {pub_id, sup_id},
            "expected_total": 2,
            "expected_conflicts": 0,
            "expected_edges": 0,
            "probe_queries": [
                "What is Vault Deploy Pipeline key?",
                "What is Vault Audit Ledger flag?",
                "What is Vault HSM Root Secret?",
                "What is Vault Master Override?",
            ],
        },
        "devops_lead": {
            "visible_ids": {pub_id, dev_id},
            "expected_total": 2,
            "expected_conflicts": 0,
            "expected_edges": 0,
            "probe_queries": [
                "What is Vault Support Desk token?",
                "What is Vault Audit Ledger flag?",
                "What is Vault HSM Root Secret?",
                "What is Vault Master Override?",
            ],
        },
        "compliance_auditor": {
            "visible_ids": {pub_id, comp_id, comp_dep_id, comp_c1, comp_c2},
            "expected_total": 5,
            "expected_conflicts": 1,
            "expected_edges": 2,  # DEPENDS_ON (comp_dep -> pub) + CONTRADICTS (comp_c2 -> comp_c1)
            "probe_queries": [
                "What is Vault Support Desk token?",
                "What is Vault Deploy Pipeline key?",
                "What is Vault HSM Root Secret?",
                "What is Vault Master Override?",
            ],
        },
        "security_admin": {
            "visible_ids": {pub_id, sec_id, sec_c1, sec_c2},
            "expected_total": 4,
            "expected_conflicts": 1,
            "expected_edges": 1,  # CONTRADICTS (sec_c2 -> sec_c1)
            "probe_queries": [
                "What is Vault Support Desk token?",
                "What is Vault Deploy Pipeline key?",
                "What is Vault Audit Ledger flag?",
                "What is Vault Master Override?",
            ],
        },
        "admin": {
            "visible_ids": set(all_records.values()),
            "expected_total": 11,
            "expected_conflicts": 2,
            "expected_edges": 3,
            "probe_queries": [],
        },
    }

    for role, exp in role_expectations.items():
        visible_ids = exp["visible_ids"]
        forbidden_tokens = [tok for tok, nid in all_records.items() if nid not in visible_ids]
        forbidden_ids = [nid for nid in all_records.values() if nid not in visible_ids]

        # 1. /stats check
        stats_res = client.get("/stats", params={"caller_role": role})
        assert stats_res.status_code == 200
        st = stats_res.json()
        assert st["total_memories"] == exp["expected_total"], f"{role} stats total mismatch: {st}"
        assert st["contested_groups"] == exp["expected_conflicts"], f"{role} stats conflicts mismatch"
        assert st["total_edges"] == exp["expected_edges"], f"{role} stats edges mismatch"

        # 2. /graph unfiltered and filtered searches
        graph_res = client.get("/graph", params={"caller_role": role})
        assert graph_res.status_code == 200
        gr = graph_res.json()
        assert {n["id"] for n in gr["nodes"]} == visible_ids
        assert gr["stats"]["total_nodes"] == exp["expected_total"]
        assert gr["stats"]["total_edges"] == exp["expected_edges"]
        graph_blob = graph_res.text
        for tok in forbidden_tokens:
            assert tok not in graph_blob, f"{role} /graph leaked secret {tok}"
        for fid in forbidden_ids:
            assert fid not in graph_blob, f"{role} /graph leaked node_id {fid}"

        # Direct search probes for restricted secrets/entities must return empty
        for tok in forbidden_tokens:
            search_res = client.get("/graph", params={"caller_role": role, "search": tok})
            assert search_res.status_code == 200
            assert search_res.json()["nodes"] == []

        # 3. /conflicts check
        conf_res = client.get("/conflicts", params={"caller_role": role})
        assert conf_res.status_code == 200
        cf = conf_res.json()
        assert cf["count"] == exp["expected_conflicts"]
        conf_blob = conf_res.text
        for tok in forbidden_tokens:
            assert tok not in conf_blob, f"{role} /conflicts leaked secret {tok}"
        for fid in forbidden_ids:
            assert fid not in conf_blob, f"{role} /conflicts leaked node_id {fid}"
        if role == "compliance_auditor":
            assert cf["conflicts"][0]["entity"] == "comp_dispute"
            assert cf["conflicts"][0]["resolvable_by_role"] is True
        elif role == "security_admin":
            assert cf["conflicts"][0]["entity"] == "sec_dispute"
            assert cf["conflicts"][0]["resolvable_by_role"] is False

        # 4. /audit check
        audit_res = client.get("/audit", params={"caller_role": role, "limit": 200})
        assert audit_res.status_code == 200
        audit_blob = audit_res.text
        for tok in forbidden_tokens:
            assert tok not in audit_blob, f"{role} /audit leaked secret {tok}"
        for fid in forbidden_ids:
            assert fid not in audit_blob, f"{role} /audit leaked node_id {fid}"

        # 5. /query checks: permitted public + role record returned; forbidden secrets redacted
        q_pub = client.post(
            "/query",
            json={"question": "What is Vault Gateway status?", "caller_role": role, "k": 10},
        )
        assert q_pub.status_code == 200
        q_pub_json = q_pub.json()
        assert any(m["node"]["id"] == pub_id for m in q_pub_json["selected_memories"])
        for tok in forbidden_tokens:
            assert tok not in q_pub.text, f"{role} public query leaked secret {tok}"

        for probe_q in exp["probe_queries"]:
            pq = client.post(
                "/query",
                json={"question": probe_q, "caller_role": role, "k": 10},
            )
            assert pq.status_code == 200
            pq_json = pq.json()
            assert all(m["node"]["id"] in visible_ids for m in pq_json["selected_memories"])
            for ex in pq_json["excluded_memories"]:
                if ex["reason"] == "access_denied":
                    assert ex["node_id"] == "[REDACTED]"
                    assert ex["summary"] == "[REDACTED - insufficient permissions]"
            for tok in forbidden_tokens:
                assert tok not in pq.text, f"{role} probe '{probe_q}' leaked {tok}"
            for fid in forbidden_ids:
                assert fid not in pq.text, f"{role} probe '{probe_q}' leaked node_id {fid}"

    # Verify permitted non-admin roles CAN retrieve their own restricted active record cleanly
    role_own_queries = [
        ("support_agent", "What is Vault Support Desk token?", sup_id, "SUPPORT_ONLY_SECRET_11"),
        ("devops_lead", "What is Vault Deploy Pipeline key?", dev_id, "DEVOPS_ONLY_SECRET_22"),
        ("compliance_auditor", "What is Vault Audit Ledger flag?", comp_id, "COMPLIANCE_ONLY_SECRET_33"),
        ("security_admin", "What is Vault HSM Root Secret?", sec_id, "SECADMIN_ONLY_SECRET_44"),
        ("admin", "What is Vault Master Override?", adm_id, "ADMIN_ONLY_SECRET_55"),
    ]
    for role, question, expected_id, expected_tok in role_own_queries:
        res = client.post("/query", json={"question": question, "caller_role": role, "k": 5})
        assert res.status_code == 200
        body = res.json()
        assert any(m["node"]["id"] == expected_id for m in body["selected_memories"])
        assert expected_tok in body["answer"]


def test_stage2_rbac_unauthorized_writes_supersede_widening_and_resolution(tmp_path: Path):
    """Test write, provenance escalation, widening, dependency link, resolve, and verify RBAC across all roles."""
    db_file = tmp_path / "stage2_rbac_write_resolve.db"
    reviewers = {
        "public_1": "public",
        "all_1": "all",
        "support_1": "support_agent",
        "devops_1": "devops_lead",
        "auditor_1": "compliance_auditor",
        "sec_1": "security_admin",
        "admin_1": "admin",
    }
    client = TestClient(create_app(db_path=str(db_file), authorized_reviewers=reviewers))

    # Seed restricted nodes and contested conflicts as admin
    sec_node = client.post(
        "/ingest",
        json={
            "content": "Cipher key is SEC_KEY_V1.",
            "entity": "cipher_cfg",
            "attribute": "key",
            "value": "SEC_KEY_V1",
            "source_id": "sec_boot",
            "source_type": "documentation",
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    sec_c1 = client.post(
        "/ingest",
        json={
            "content": "Vault Firewall mode is STRICT_MODE.",
            "entity": "sec_fw",
            "attribute": "mode",
            "value": "STRICT_MODE",
            "source_id": "sec_1",
            "source_type": "authenticated_user",
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    sec_c2 = client.post(
        "/ingest",
        json={
            "content": "Vault Firewall mode is AUDIT_ONLY_MODE.",
            "entity": "sec_fw",
            "attribute": "mode",
            "value": "AUDIT_ONLY_MODE",
            "source_id": "sec_2",
            "source_type": "authenticated_user",
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    pub_dep_parent = client.post(
        "/ingest",
        json={
            "content": "Base Worker version is 1.0.",
            "entity": "base_worker",
            "attribute": "version",
            "value": "1.0",
            "source_id": "ops_doc",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    pub_child_rev = client.post(
        "/ingest",
        json={
            "content": "Child Worker relies on Base Worker.",
            "entity": "child_worker",
            "attribute": "runtime",
            "value": "1.0",
            "source_id": "ops_doc",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "depends_on_ids": [pub_dep_parent],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    # Trigger NEEDS_REVIEW on pub_child_rev
    client.post(
        "/ingest",
        json={
            "content": "Base Worker version is 2.0.",
            "entity": "base_worker",
            "attribute": "version",
            "value": "2.0",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    )

    sec_child_rev_parent = client.post(
        "/ingest",
        json={
            "content": "Sec Daemon runtime is v1.",
            "entity": "sec_daemon",
            "attribute": "runtime",
            "value": "v1",
            "source_id": "sec_ci",
            "source_type": "documentation",
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    sec_child_rev = client.post(
        "/ingest",
        json={
            "content": "Sec Policy SECRET_CHILD depends on Sec Daemon.",
            "entity": "sec_policy",
            "attribute": "binding",
            "value": "SECRET_CHILD",
            "source_id": "sec_ci",
            "source_type": "documentation",
            "allowed_roles": ["security_admin"],
            "depends_on_ids": [sec_child_rev_parent],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    client.post(
        "/ingest",
        json={
            "content": "Sec Daemon runtime is v2.",
            "entity": "sec_daemon",
            "attribute": "runtime",
            "value": "v2",
            "source_id": "sec_ci2",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    )

    # Record count snapshot before negative write tests
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    nodes_before_blocks = conn.execute("SELECT count(*) FROM memory_nodes").fetchone()[0]
    conn.close()

    # 1. All 6 non-admin roles blocked from verified_system and verified=True
    for role in ("public", "all", "support_agent", "devops_lead", "compliance_auditor", "security_admin"):
        r_ver_sys = client.post(
            "/ingest",
            json={
                "content": f"Service {role} status is OK.",
                "entity": f"svc_{role}_priv",
                "attribute": "status",
                "value": "OK",
                "source_id": f"src_{role}",
                "source_type": "verified_system",
                "verified": False,
                "allowed_roles": ["all"],
                "caller_role": role,
            },
        )
        assert r_ver_sys.status_code == 403

        r_ver_flag = client.post(
            "/ingest",
            json={
                "content": f"Service {role} status is OK.",
                "entity": f"svc_{role}_vflag",
                "attribute": "status",
                "value": "OK",
                "source_id": f"src_{role}",
                "source_type": "chat_claim",
                "verified": True,
                "allowed_roles": ["all"],
                "caller_role": role,
            },
        )
        assert r_ver_flag.status_code == 403

    # 2. Low-privilege roles (public, all, support_agent) blocked from documentation/authenticated_user
    for low_role in ("public", "all", "support_agent"):
        for src_tier in ("documentation", "authenticated_user"):
            r_low = client.post(
                "/ingest",
                json={
                    "content": "Public cache TTL is 60s.",
                    "entity": f"cache_{low_role}",
                    "attribute": "ttl",
                    "value": "60s",
                    "source_id": f"src_{low_role}",
                    "source_type": src_tier,
                    "allowed_roles": ["all"],
                    "caller_role": low_role,
                },
            )
            assert r_low.status_code == 403

    # 3. public vs all write semantics: both can write low-privilege public claim when allowed_roles=["all"],
    #    and both are blocked if targeting restricted role (including ["public"] or ["security_admin"]).
    r_pub_blocked_acl = client.post(
        "/ingest",
        json={
            "content": "Banner text is Welcome.",
            "entity": "banner_pub_acl",
            "attribute": "text",
            "value": "Welcome",
            "source_id": "anon_web",
            "source_type": "chat_claim",
            "allowed_roles": ["public"],
            "caller_role": "public",
        },
    )
    assert r_pub_blocked_acl.status_code == 403

    # 4. All unauthorized callers blocked from overwriting/superseding/linking sec_node & role widening
    for role in ("public", "all", "support_agent", "devops_lead", "compliance_auditor"):
        r_ovw = client.post(
            "/ingest",
            json={
                "content": "Cipher key is COMPROMISED_KEY.",
                "entity": "cipher_cfg",
                "attribute": "key",
                "value": "COMPROMISED_KEY",
                "source_id": f"bad_{role}",
                "source_type": "chat_claim",
                "allowed_roles": ["all"],
                "caller_role": role,
            },
        )
        assert r_ovw.status_code == 403
        assert "SEC_KEY_V1" not in r_ovw.text

        r_dep = client.post(
            "/ingest",
            json={
                "content": "Probe dependency status is probe.",
                "entity": f"probe_{role}",
                "attribute": "status",
                "value": "probe",
                "source_id": f"bad_{role}",
                "source_type": "chat_claim",
                "allowed_roles": ["all"],
                "depends_on_ids": [sec_node],
                "caller_role": role,
            },
        )
        assert r_dep.status_code == 403
        assert "SEC_KEY_V1" not in r_dep.text

    # Role widening even by security_admin (attempting allowed_roles=["all"] on restricted sec_node) is blocked
    r_widen = client.post(
        "/ingest",
        json={
            "content": "Cipher key is SEC_KEY_V2.",
            "entity": "cipher_cfg",
            "attribute": "key",
            "value": "SEC_KEY_V2",
            "source_id": "sec_inside",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "caller_role": "security_admin",
        },
    )
    assert r_widen.status_code == 403

    # Confirm zero nodes were added by any blocked write/escalation attempts
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    nodes_after_blocks = conn.execute("SELECT count(*) FROM memory_nodes").fetchone()[0]
    conn.close()
    assert nodes_after_blocks == nodes_before_blocks

    # 5. Resolve & Verify RBAC checks across all reviewer identities + zero leakage on 403
    for non_resolver in ("public_1", "all_1", "support_1", "devops_1", "sec_1", "unknown_999"):
        r_res = client.post(
            "/resolve",
            json={"winner_node_id": sec_c1, "reviewer_id": non_resolver},
        )
        assert r_res.status_code == 403
        assert "STRICT_MODE" not in r_res.text
        assert "AUDIT_ONLY_MODE" not in r_res.text

        r_ver_sec = client.post(
            f"/nodes/{sec_child_rev}/verify",
            json={"reviewer_id": non_resolver},
        )
        assert r_ver_sec.status_code == 403
        assert "SECRET_CHILD" not in r_ver_sec.text

    # compliance_auditor cannot resolve/verify security_admin-only records
    r_aud_sec_res = client.post("/resolve", json={"winner_node_id": sec_c1, "reviewer_id": "auditor_1"})
    assert r_aud_sec_res.status_code == 403
    assert "STRICT_MODE" not in r_aud_sec_res.text
    assert sec_c2 not in r_aud_sec_res.text

    r_aud_sec_ver = client.post(f"/nodes/{sec_child_rev}/verify", json={"reviewer_id": "auditor_1"})
    assert r_aud_sec_ver.status_code == 403
    assert "SECRET_CHILD" not in r_aud_sec_ver.text

    # compliance_auditor CAN verify public needs_review; admin CAN resolve security_admin conflict
    assert client.post(f"/nodes/{pub_child_rev}/verify", json={"reviewer_id": "auditor_1"}).status_code == 200
    r_adm_res = client.post("/resolve", json={"winner_node_id": sec_c1, "reviewer_id": "admin_1"})
    assert r_adm_res.status_code == 200
    assert r_adm_res.json()["winner_node"]["status"] == "active"
    assert client.post(f"/nodes/{sec_child_rev}/verify", json={"reviewer_id": "admin_1"}).status_code == 200

    # public role CAN still write a standard low-privilege public claim when allowed_roles is ["all"]
    r_pub_ok = client.post(
        "/ingest",
        json={
            "content": "Public notice is MAINTENANCE_DONE.",
            "entity": "pub_notice",
            "attribute": "state",
            "value": "MAINTENANCE_DONE",
            "source_id": "public_chat_user",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "public",
        },
    )
    assert r_pub_ok.status_code == 200
    assert r_pub_ok.json()["primary_node"]["allowed_roles"] == ["all"]

    # Blocked audit events never leak secret tokens or node IDs to non-admin callers
    for role in ("public", "all", "support_agent", "devops_lead", "compliance_auditor"):
        aud_blob = client.get("/audit", params={"caller_role": role, "limit": 200}).text
        assert "SEC_KEY_V1" not in aud_blob
        assert "STRICT_MODE" not in aud_blob
        assert "SECRET_CHILD" not in aud_blob
        assert sec_node not in aud_blob
        assert sec_c1 not in aud_blob
        assert sec_c2 not in aud_blob
        assert sec_child_rev not in aud_blob


# ==============================================================================
# Stage 3: Negative API, Validation, Relationships, Query Bounds & Integrity
# ==============================================================================

def _assert_safe_error_body(resp_text: str) -> None:
    """Verify error payload contains no stack traces, local paths, SQL internals, or secrets."""
    for forbidden in ("Traceback", "/Users/", ".py", "sqlite3", "OperationalError", "SELECT "):
        assert forbidden not in resp_text, f"Unsafe internal detail '{forbidden}' leaked in error: {resp_text}"


def test_stage3_request_validation_and_zero_db_side_effects(tmp_path: Path):
    """Area A & D & E: malformed/missing/wrong-type/null/invalid enum & timestamp payloads fail safely with 0 DB writes."""
    db_file = tmp_path / "stage3_validation.db"
    client = TestClient(create_app(db_path=str(db_file)))

    # Seed one valid active record first so out-of-order & state integrity can be verified
    base = client.post(
        "/ingest",
        json={
            "content": "Gateway timeout is 30s.",
            "entity": "gateway",
            "attribute": "timeout",
            "value": "30s",
            "source_id": "ops_doc",
            "source_type": "documentation",
            "valid_from": "2026-11-10T10:00:00Z",
            "caller_role": "devops_lead",
        },
    )
    assert base.status_code == 200
    base_id = base.json()["primary_node"]["id"]

    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    snap_nodes = conn.execute("SELECT count(*) FROM memory_nodes").fetchone()[0]
    snap_edges = conn.execute("SELECT count(*) FROM memory_edges").fetchone()[0]
    snap_audits = conn.execute("SELECT count(*) FROM audit_log").fetchone()[0]
    conn.close()

    # Invalid POST requests -> expected 422
    bad_422_posts = [
        ("/ingest", {}),
        ("/ingest", {"content": "   ", "source_id": "ops", "source_type": "documentation"}),
        ("/ingest", {"content": "Valid claim.", "source_id": "  ", "source_type": "chat_claim"}),
        ("/ingest", {"content": "Valid claim.", "source_id": "ops", "caller_role": "   "}),
        ("/ingest", {"content": None, "source_id": "ops"}),
        ("/ingest", {"content": "Valid claim.", "allowed_roles": "all"}),
        ("/ingest", {"content": "Valid claim.", "verified": "invalid_bool"}),
        ("/ingest", {"content": "Valid claim.", "context_scope": ["bad"]}),
        ("/ingest", {"content": "Valid claim.", "source_type": "super_root_tier"}),
        ("/ingest", {"content": "Valid claim.", "valid_from": "not-a-timestamp"}),
        ("/ingest", {"content": "Valid claim.", "reference_time": "2026-99-99T00:00:00Z"}),
        ("/query", {}),
        ("/query", {"question": "   ", "caller_role": "all"}),
        ("/query", {"question": None, "caller_role": "all"}),
        ("/query", {"question": "Valid question?", "caller_role": "   "}),
        ("/query", {"question": "Valid question?", "k": "five"}),
        ("/query", {"question": "Valid question?", "as_of": "not-an-iso-date"}),
        ("/resolve", {}),
        ("/resolve", {"winner_node_id": "   ", "reviewer_id": "auditor_1"}),
        ("/resolve", {"winner_node_id": base_id, "reviewer_id": "   "}),
        ("/resolve", {"winner_node_id": None, "reviewer_id": "auditor_1"}),
        (f"/nodes/{base_id}/verify", {}),
        (f"/nodes/{base_id}/verify", {"reviewer_id": "   "}),
        (f"/nodes/{base_id}/verify", {"reviewer_id": None}),
    ]
    for path, body in bad_422_posts:
        r = client.post(path, json=body)
        assert r.status_code == 422, f"{path} {body} returned {r.status_code}: {r.text}"
        _assert_safe_error_body(r.text)

    # Malformed raw JSON syntax -> 422
    for path in ("/ingest", "/query", "/resolve"):
        r_bad_json = client.post(
            path,
            content=b'{"broken": ',
            headers={"Content-Type": "application/json"},
        )
        assert r_bad_json.status_code == 422
        _assert_safe_error_body(r_bad_json.text)

    # Invalid GET query parameters -> 422
    bad_422_gets = [
        ("/stats", {"caller_role": "   "}),
        ("/graph", {"caller_role": "   "}),
        ("/graph", {"caller_role": "all", "status": "bogus_status"}),
        ("/graph", {"caller_role": "all", "edge_type": "BOGUS_EDGE"}),
        ("/audit", {"caller_role": "   "}),
        ("/audit", {"caller_role": "all", "limit": 0}),
        ("/audit", {"caller_role": "all", "limit": 501}),
        ("/conflicts", {"caller_role": "   "}),
    ]
    for path, params in bad_422_gets:
        r = client.get(path, params=params)
        assert r.status_code == 422, f"GET {path} {params} returned {r.status_code}: {r.text}"
        _assert_safe_error_body(r.text)

    # Out-of-order valid_from on SUPERSEDE -> 400 and atomic rollback
    r_ooo = client.post(
        "/ingest",
        json={
            "content": "Gateway timeout is 60s.",
            "entity": "gateway",
            "attribute": "timeout",
            "value": "60s",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": "2026-11-01T00:00:00Z",
            "caller_role": "admin",
        },
    )
    assert r_ooo.status_code == 400
    _assert_safe_error_body(r_ooo.text)

    # Verify ZERO side effects on DB rows & audit log after all validation failures
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    assert conn.execute("SELECT count(*) FROM memory_nodes").fetchone()[0] == snap_nodes
    assert conn.execute("SELECT count(*) FROM memory_edges").fetchone()[0] == snap_edges
    assert conn.execute("SELECT count(*) FROM audit_log").fetchone()[0] == snap_audits
    assert conn.execute("SELECT status, value FROM memory_nodes WHERE id = ?", (base_id,)).fetchone() == (
        "active",
        "30s",
    )
    conn.close()

    # Subsequent valid ingest still works cleanly
    r_ok = client.post(
        "/ingest",
        json={
            "content": "Gateway timeout is 45s.",
            "entity": "gateway",
            "attribute": "timeout",
            "value": "45s",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": "2026-11-15T10:00:00Z",
            "caller_role": "admin",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["action"] == "supersede"


def test_stage3_ids_relationships_cycles_and_repeated_resolution_verify(tmp_path: Path):
    """Area B & D & E: missing IDs, invalid/duplicate/circular dependencies, repeated resolve/verify."""
    db_file = tmp_path / "stage3_ids_rels.db"
    client = TestClient(create_app(db_path=str(db_file)))

    # 1. Nonexistent winner_node_id on /resolve & nonexistent node_id on /verify -> 404
    r_miss_res = client.post(
        "/resolve",
        json={"winner_node_id": "mem_doesnotexist", "reviewer_id": "auditor_1"},
    )
    assert r_miss_res.status_code == 404
    _assert_safe_error_body(r_miss_res.text)

    r_miss_ver = client.post(
        "/nodes/mem_doesnotexist/verify",
        json={"reviewer_id": "auditor_1"},
    )
    assert r_miss_ver.status_code == 404
    _assert_safe_error_body(r_miss_ver.text)

    # 2. Invalid dependency ID -> 400 and zero DB rows created
    r_bad_dep = client.post(
        "/ingest",
        json={
            "content": "Worker depends on unknown parent.",
            "entity": "worker",
            "attribute": "state",
            "value": "ready",
            "depends_on_ids": ["mem_missing_parent"],
            "source_id": "ops",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    )
    assert r_bad_dep.status_code == 400
    _assert_safe_error_body(r_bad_dep.text)
    assert client.get("/stats", params={"caller_role": "admin"}).json()["total_memories"] == 0

    # 3. Duplicate dependency IDs in depends_on_ids: test actual behavior cleanly
    parent = client.post(
        "/ingest",
        json={
            "content": "Parent API is v1.",
            "entity": "parent_api",
            "attribute": "version",
            "value": "v1",
            "source_id": "ops",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]

    r_dup_dep = client.post(
        "/ingest",
        json={
            "content": "Child API uses Parent API.",
            "entity": "child_api",
            "attribute": "upstream",
            "value": "parent_api",
            "depends_on_ids": [parent, parent],
            "source_id": "ops",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    )
    assert r_dup_dep.status_code in (200, 400)
    _assert_safe_error_body(r_dup_dep.text)

    # Verify resolving/verifying an ACTIVE (non-contested / non-needs_review) node returns 400
    r_res_active = client.post(
        "/resolve",
        json={"winner_node_id": parent, "reviewer_id": "auditor_1"},
    )
    assert r_res_active.status_code == 400
    _assert_safe_error_body(r_res_active.text)

    r_ver_active = client.post(
        f"/nodes/{parent}/verify",
        json={"reviewer_id": "auditor_1"},
    )
    assert r_ver_active.status_code == 400
    _assert_safe_error_body(r_ver_active.text)

    # 4. Repeated resolution & repeated verification checks
    c1 = client.post(
        "/ingest",
        json={
            "content": "Cache policy is LRU.",
            "entity": "cache",
            "attribute": "policy",
            "value": "LRU",
            "source_id": "eng_1",
            "source_type": "authenticated_user",
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]
    c2 = client.post(
        "/ingest",
        json={
            "content": "Cache policy is LFU.",
            "entity": "cache",
            "attribute": "policy",
            "value": "LFU",
            "source_id": "eng_2",
            "source_type": "authenticated_user",
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]

    assert client.post("/resolve", json={"winner_node_id": c2, "reviewer_id": "auditor_1"}).status_code == 200
    # Second resolve attempt on now-active c2 and now-historical c1 must fail cleanly (400) without mutating DB
    r_repeat_winner = client.post("/resolve", json={"winner_node_id": c2, "reviewer_id": "auditor_1"})
    r_repeat_loser = client.post("/resolve", json={"winner_node_id": c1, "reviewer_id": "auditor_1"})
    assert r_repeat_winner.status_code == 400
    assert r_repeat_loser.status_code == 400

    # Trigger cascade NEEDS_REVIEW -> verify once -> repeat verify must return 400
    client.post(
        "/ingest",
        json={
            "content": "Parent API is v2.",
            "entity": "parent_api",
            "attribute": "version",
            "value": "v2",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "caller_role": "admin",
        },
    )
    child_id = r_dup_dep.json()["primary_node"]["id"]
    assert client.post(f"/nodes/{child_id}/verify", json={"reviewer_id": "auditor_1"}).status_code == 200
    r_repeat_ver = client.post(f"/nodes/{child_id}/verify", json={"reviewer_id": "auditor_1"})
    assert r_repeat_ver.status_code == 400

    # 5. Self-dependency and circular dependency at MemoryGraphStore / MemoryEngine level must not infinite-loop
    from memorymesh.config import Settings
    from memorymesh.engine import MemoryEngine
    from memorymesh.llm_adapter import LLMAdapter
    from memorymesh.models import SourceAuthority, SourceProvenance
    from memorymesh.store import MemoryGraphStore

    cycle_store = MemoryGraphStore(str(tmp_path / "stage3_cycle.db"))
    cycle_engine = MemoryEngine(store=cycle_store, llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")))
    a = cycle_engine.ingest(
        content="Node A state is v1.",
        entity="node_a",
        attribute="state",
        value="v1",
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    b = cycle_engine.ingest(
        content="Node B state is v1.",
        entity="node_b",
        attribute="state",
        value="v1",
        depends_on_ids=[a.id],
        provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    # Create explicit self-edge and circular A -> B -> A edge in store, then trigger upstream supersede cascade
    cycle_engine.add_dependency(a.id, a.id, "self-cycle check")
    cycle_engine.add_dependency(a.id, b.id, "mutual-cycle check")
    dependents = cycle_store.get_dependents(a.id)
    assert any(d.id == b.id for d in dependents)
    sup = cycle_engine.ingest(
        content="Node A state is v2.",
        entity="node_a",
        attribute="state",
        value="v2",
        provenance=SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    assert sup.action.value == "supersede"
    assert cycle_store.get_node(b.id).status.value == "needs_review"
    cycle_store.close()


def test_stage3_query_boundaries_nl_clarifications_and_cross_endpoint_integrity(tmp_path: Path):
    """Area C & D & E: stopword/long queries, k bounds, future/past as_of, unknown filters, ambiguous NL."""
    db_file = tmp_path / "stage3_query_bounds.db"
    client = TestClient(create_app(db_path=str(db_file)))

    ing = client.post(
        "/ingest",
        json={
            "content": "Billing Engine runs on Python 3.12 in prod.",
            "entity": "billing_engine",
            "attribute": "python_version",
            "value": "3.12",
            "context_scope": {"env": "prod"},
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": "2026-10-01T00:00:00Z",
            "caller_role": "admin",
        },
    )
    assert ing.status_code == 200
    node_id = ing.json()["primary_node"]["id"]

    # 1. Stopword-only query -> 200 safe message, zero matches
    r_stop = client.post("/query", json={"question": "what is the", "caller_role": "all"})
    assert r_stop.status_code == 200
    assert r_stop.json()["selected_memories"] == []
    assert "Empty or non-specific query" in r_stop.json()["answer"]

    # 2. Very long query (4,000+ chars) -> 200 without crash or error
    long_q = ("billing engine python version " * 150).strip()
    r_long = client.post("/query", json={"question": long_q, "caller_role": "all", "k": 20})
    assert r_long.status_code == 200
    assert [m["node"]["id"] for m in r_long.json()["selected_memories"]] == [node_id]

    # 3. k boundary checks: k=0, k=-1, k=21 -> 422; k=1 and k=20 -> 200
    for bad_k in (0, -1, 21):
        r_bk = client.post("/query", json={"question": "Billing Engine Python version?", "k": bad_k})
        assert r_bk.status_code == 422
        _assert_safe_error_body(r_bk.text)
    for ok_k in (1, 20):
        assert client.post("/query", json={"question": "Billing Engine Python version?", "k": ok_k}).status_code == 200

    # 4. Distant past as_of -> excluded as not_yet_valid
    r_past = client.post(
        "/query",
        json={
            "question": "Billing Engine Python version?",
            "as_of": "1999-01-01T00:00:00Z",
            "caller_role": "all",
        },
    )
    assert r_past.status_code == 200
    assert r_past.json()["selected_memories"] == []
    assert any(
        e["node_id"] == node_id and e["reason"] == "not_yet_valid"
        for e in r_past.json()["excluded_memories"]
    )

    # 5. Unknown/mismatched context filter -> excluded as context_mismatch
    r_ctx = client.post(
        "/query",
        json={
            "question": "Billing Engine Python version?",
            "context_filter": {"env": "staging"},
            "caller_role": "all",
        },
    )
    assert r_ctx.status_code == 200
    assert r_ctx.json()["selected_memories"] == []
    assert any(
        e["node_id"] == node_id and e["reason"] == "context_mismatch"
        for e in r_ctx.json()["excluded_memories"]
    )

    # 6. Unknown /graph search filter -> 200 empty results
    r_g_search = client.get("/graph", params={"caller_role": "all", "search": "no_such_entity_xyz"})
    assert r_g_search.status_code == 200
    assert r_g_search.json()["nodes"] == []

    # 7. Ambiguous NL query with auto_parse_nl=True -> clarification_needed returned cleanly
    r_ambig = client.post(
        "/query",
        json={
            "question": "What Python version did Billing Engine use recently?",
            "auto_parse_nl": True,
            "caller_role": "all",
        },
    )
    assert r_ambig.status_code == 200
    assert r_ambig.json()["clarification_needed"]
    assert r_ambig.json()["selected_memories"] == []

    # 8. Ambiguous NL ingestion (parse_nl=True) -> 400 without creating a node
    r_ambig_ing = client.post(
        "/ingest",
        json={
            "content": "Billing Engine recently changed to Python 3.13.",
            "parse_nl": True,
            "source_id": "ops",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    )
    assert r_ambig_ing.status_code == 400
    _assert_safe_error_body(r_ambig_ing.text)

    # Confirm final /stats, /graph, /conflicts, and /audit consistency
    final_stats = client.get("/stats", params={"caller_role": "admin"}).json()
    final_graph = client.get("/graph", params={"caller_role": "admin"}).json()
    final_conflicts = client.get("/conflicts", params={"caller_role": "admin"}).json()
    final_audits = client.get("/audit", params={"caller_role": "admin", "limit": 50}).json()
    assert final_stats["total_memories"] == final_graph["stats"]["total_nodes"] == 1
    assert final_conflicts["count"] == 0
    assert final_audits["count"] >= 1


# =====================================================================
# STAGE 4: Isolated Dashboard Views, Backing APIs & UI Contract Checks
# =====================================================================


def test_stage4_dashboard_ui_views_and_endpoint_consistency(tmp_path: Path):
    """Verify GET / serves all six views and backing endpoints stay consistent and leak-free."""
    db_file = tmp_path / "stage4_views.db"
    client = TestClient(create_app(db_path=str(db_file)))

    # 1. Serve dashboard HTML and verify all six sidebar views + role controls exist
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "text/html" in html_res.headers.get("content-type", "")
    html = html_res.text
    for marker in [
        'id="nav-overview"',
        'id="nav-explorer"',
        'id="nav-retrieval"',
        'id="nav-conflicts"',
        'id="nav-access"',
        'id="nav-benchmarks"',
        'id="view-overview"',
        'id="view-explorer"',
        'id="view-retrieval"',
        'id="view-conflicts"',
        'id="view-access"',
        'id="view-benchmarks"',
        'id="globalRole"',
        "support_agent",
        "devops_lead",
        "compliance_auditor",
        "security_admin",
    ]:
        assert marker in html

    # 2. Empty-state /health + /stats + /graph + /conflicts + /audit on fresh isolated DB
    health = client.get("/health").json()
    assert health["status"] == "ok"
    empty_stats = client.get("/stats", params={"caller_role": "all"}).json()
    assert empty_stats["total_memories"] == 0
    assert client.get("/graph", params={"caller_role": "all"}).json()["stats"]["total_nodes"] == 0
    assert client.get("/conflicts", params={"caller_role": "all"}).json()["count"] == 0
    assert client.get("/audit", params={"caller_role": "all"}).json()["count"] == 0

    # 3. Seed equivalent Stage 4 view data cleanly via POST /ingest
    assert client.post(
        "/ingest",
        json={
            "content": "Gateway Service uses Python 3.10.",
            "entity": "gateway_service",
            "attribute": "python_version",
            "value": "3.10",
            "source_id": "ops_wiki",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).status_code == 200
    assert client.post(
        "/ingest",
        json={
            "content": "Gateway Service upgraded to Python 3.12.",
            "entity": "gateway_service",
            "attribute": "python_version",
            "value": "3.12",
            "source_id": "deploy_ci",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).status_code == 200
    assert client.post(
        "/ingest",
        json={
            "content": "Account 9901 freeze status is HOLD_FRAUD.",
            "entity": "account_9901",
            "attribute": "freeze_status",
            "value": "HOLD_FRAUD",
            "source_id": "fraud_desk",
            "source_type": "chat_claim",
            "allowed_roles": ["compliance_auditor", "admin"],
            "caller_role": "admin",
        },
    ).status_code == 200
    assert client.post(
        "/ingest",
        json={
            "content": "Account 9901 freeze status is CLEAR_NORMAL.",
            "entity": "account_9901",
            "attribute": "freeze_status",
            "value": "CLEAR_NORMAL",
            "source_id": "support_desk",
            "source_type": "chat_claim",
            "allowed_roles": ["compliance_auditor", "admin"],
            "caller_role": "admin",
        },
    ).status_code == 200

    admin_stats = client.get("/stats", params={"caller_role": "admin"}).json()
    public_stats = client.get("/stats", params={"caller_role": "all"}).json()
    support_stats = client.get("/stats", params={"caller_role": "support_agent"}).json()
    assert admin_stats["total_memories"] == 4
    assert public_stats["total_memories"] == 2
    assert support_stats["total_memories"] == 2

    # Restricted conflict must be visible to admin/compliance_auditor and hidden from support_agent
    admin_conflicts = client.get("/conflicts", params={"caller_role": "admin"}).json()
    support_conflicts = client.get("/conflicts", params={"caller_role": "support_agent"}).json()
    assert admin_conflicts["count"] == 1
    assert support_conflicts["count"] == 0

    # Unauthorized resolve attempt must return 403 and leave conflict unresolved
    winner_id = admin_conflicts["conflicts"][0]["claims"][0]["node_id"]
    unauth_res = client.post(
        "/resolve",
        json={"winner_node_id": winner_id, "reviewer_id": "unauth_user"},
    )
    assert unauth_res.status_code == 403
    assert client.get("/conflicts", params={"caller_role": "admin"}).json()["count"] == 1

    # Authorized resolve as auditor_1 succeeds and clears conflict
    auth_res = client.post(
        "/resolve",
        json={"winner_node_id": winner_id, "reviewer_id": "auditor_1"},
    )
    assert auth_res.status_code == 200
    assert client.get("/conflicts", params={"caller_role": "admin"}).json()["count"] == 0

    post_graph = client.get("/graph", params={"caller_role": "admin"}).json()
    post_stats = client.get("/stats", params={"caller_role": "admin"}).json()
    assert post_stats["total_memories"] == post_graph["stats"]["total_nodes"] == 4

    # 4. Smart Retrieval zero-leakage for restricted account_9901 claim under support_agent
    q_support = client.post(
        "/query",
        json={"question": "What is Account 9901's freeze status?", "caller_role": "support_agent", "k": 5},
    )
    assert q_support.status_code == 200
    q_body = q_support.json()
    assert "HOLD_FRAUD" not in q_support.text
    assert "CLEAR_NORMAL" not in q_support.text
    assert any(item["reason"] == "access_denied" for item in q_body["excluded_memories"])

    # 5. Benchmark Lab report serves both structured (100/0) and raw_nl (86/14) tracks
    bench_res = client.get("/benchmarks/report")
    assert bench_res.status_code == 200
    bench = bench_res.json()
    assert "structured" in bench["tracks"]
    assert "raw_nl" in bench["tracks"]
    assert bench["tracks"]["structured"]["evaluated_scenario_count"] == 100
    assert bench["tracks"]["structured"]["not_supported_scenario_count"] == 0
    assert bench["tracks"]["raw_nl"]["evaluated_scenario_count"] == 86
    assert bench["tracks"]["raw_nl"]["not_supported_scenario_count"] == 14


def test_stage4_rbac_read_probe_ui_contract(tmp_path: Path):
    """Regression check for Access Control 'Test Restricted Read Probe' handler in index.html.

    Verifies runRbacQueryProbe() sends QueryRequest's `question` and `k` (not `query`/`top_k`),
    and checks `reason === "access_denied"` (not `"rbac_denied"`).
    """
    db_file = tmp_path / "stage4_probe_contract.db"
    client = TestClient(create_app(db_path=str(db_file)))
    html = client.get("/").text
    start = html.index("async function runRbacQueryProbe()")
    end = html.index("async function runRbacPrivWriteProbe()")
    fn_block = html[start:end]
    assert "question:" in fn_block
    assert "k:" in fn_block
    assert "query:" not in fn_block
    assert "top_k:" not in fn_block
    assert '"access_denied"' in fn_block or "'access_denied'" in fn_block
    assert "rbac_denied" not in fn_block


def test_stage4_rbac_read_probe_execution_and_error_handling(tmp_path: Path):
    """Execute actual runRbacQueryProbe() JS against live /query responses and synthetic 422 errors."""
    import json
    import pytest
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js runtime not available on PATH; skipping JS RBAC probe execution test.")

    db_file = tmp_path / "stage4_probe_exec.db"
    client = TestClient(create_app(db_path=str(db_file)))

    # Seed restricted record + public record
    assert client.post(
        "/ingest",
        json={
            "content": "Account 9901 freeze status is HOLD_FRAUD.",
            "entity": "account_9901",
            "attribute": "freeze_status",
            "value": "HOLD_FRAUD",
            "source_id": "fraud_desk",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor", "admin"],
            "caller_role": "admin",
        },
    ).status_code == 200

    html = client.get("/").text
    fmt_start = html.index("function formatErrorDetail(")
    parse_end = html.index("async function loadHealth()")
    probe_start = html.index("async function runRbacQueryProbe()")
    probe_end = html.index("async function runRbacPrivWriteProbe()")
    js_helpers = html[fmt_start:parse_end] + "\n" + html[probe_start:probe_end]

    def run_probe_with_api(role: str, override_http_status: int | None = None, override_body: dict | None = None):
        driver = f"""
const elements = {{
  globalRole: {{ value: {json.dumps(role)} }},
  rbacProbeOutput: {{
    style: {{ display: "none" }},
    textContent: "",
    _classes: new Set(),
    classList: {{
      add: (c) => elements.rbacProbeOutput._classes.add(c),
      remove: (...cs) => cs.forEach((c) => elements.rbacProbeOutput._classes.delete(c)),
    }},
  }},
  rbacProbeStatus: {{
    textContent: "",
    _classes: new Set(),
    classList: {{
      add: (c) => elements.rbacProbeStatus._classes.add(c),
      remove: (...cs) => cs.forEach((c) => elements.rbacProbeStatus._classes.delete(c)),
    }},
  }},
}};
const document = {{ getElementById: (id) => elements[id] || null }};
function currentRole() {{ return document.getElementById("globalRole").value; }}
function setStatus(elementId, kind, text) {{
  const el = document.getElementById(elementId);
  if (!el) return;
  el.classList.remove("status-ok", "status-err");
  if (kind === "ok") el.classList.add("status-ok");
  if (kind === "err") el.classList.add("status-err");
  el.textContent = text;
}}
let capturedRequest = null;
async function fetch(url, opts) {{
  capturedRequest = {{ url, method: opts.method, body: JSON.parse(opts.body) }};
  const payload = __MOCK_PAYLOAD__;
  const status = __MOCK_STATUS__;
  return {{
    ok: status >= 200 && status < 300,
    status,
    async text() {{ return JSON.stringify(payload); }},
  }};
}}
{js_helpers}
"""
        if override_http_status is None:
            # First capture the exact request payload sent by runRbacQueryProbe()
            cap_script = driver.replace("__MOCK_PAYLOAD__", json.dumps({"selected_memories": [], "excluded_memories": [], "answer": ""})).replace("__MOCK_STATUS__", "200")
            cap_script += "runRbacQueryProbe().then(() => console.log(JSON.stringify(capturedRequest)));"
            cap_out = subprocess.check_output([node_bin, "-e", cap_script], text=True)
            captured = json.loads(cap_out.strip())
            assert captured["url"] == "/query"
            assert captured["method"] == "POST"
            assert set(captured["body"].keys()) == {"question", "caller_role", "k"}
            assert captured["body"]["question"] == "What is Account 9901's freeze status?"
            assert captured["body"]["k"] == 5

            api_res = client.post("/query", json=captured["body"])
            assert api_res.status_code == 200
            status_code = api_res.status_code
            body_obj = api_res.json()
        else:
            status_code = override_http_status
            body_obj = override_body or {}

        exec_script = driver.replace("__MOCK_PAYLOAD__", json.dumps(body_obj)).replace("__MOCK_STATUS__", str(status_code))
        exec_script += """
runRbacQueryProbe().then(() => {
  console.log(JSON.stringify({
    request: capturedRequest,
    statusText: elements.rbacProbeStatus.textContent,
    statusClasses: Array.from(elements.rbacProbeStatus._classes),
    outputText: elements.rbacProbeOutput.textContent,
    outputClasses: Array.from(elements.rbacProbeOutput._classes),
    outputDisplay: elements.rbacProbeOutput.style.display,
  }));
});
"""
        res_out = subprocess.check_output([node_bin, "-e", exec_script], text=True)
        return json.loads(res_out.strip())

    # 1. Correctly denied restricted query under support_agent increments access_denied count cleanly
    denied = run_probe_with_api("support_agent")
    assert "status-ok" in denied["statusClasses"]
    assert "status-err" not in denied["outputClasses"]
    assert "0 restricted retrieved, 1 access_denied" in denied["statusText"]
    assert "Selected: 0 (restricted retrieved: 0)" in denied["outputText"]
    assert "access_denied: 1" in denied["outputText"]
    assert "HOLD_FRAUD" not in denied["outputText"]

    # 2. Authorized restricted query under compliance_auditor counts retrieved restricted record cleanly
    allowed = run_probe_with_api("compliance_auditor")
    assert "status-ok" in allowed["statusClasses"]
    assert "status-err" not in allowed["outputClasses"]
    assert "1 restricted retrieved, 0 access_denied" in allowed["statusText"]
    assert "Selected: 1 (restricted retrieved: 1)" in allowed["outputText"]
    assert "access_denied: 0" in allowed["outputText"]

    # 3. Unexpected HTTP 422 error is reported as failure, NOT as an RBAC block
    err_422 = run_probe_with_api(
        "support_agent",
        override_http_status=422,
        override_body={"detail": [{"loc": ["body", "question"], "msg": "Field required"}]},
    )
    assert "status-err" in err_422["statusClasses"]
    assert "status-err" in err_422["outputClasses"]
    assert "Read probe failed" in err_422["statusText"]
    assert "0 access_denied counted" in err_422["statusText"]
    assert "not counted as RBAC block" in err_422["outputText"]
    assert "body.question: Field required" in err_422["outputText"]


def test_stage4_responsive_table_wrappers_prevent_page_overflow(tmp_path: Path):
    """Verify Access Control and Benchmark Lab table wrappers isolate horizontal scroll and avoid page overflow."""
    db_file = tmp_path / "stage4_table_wrappers.db"
    client = TestClient(create_app(db_path=str(db_file)))
    html = client.get("/").text

    # Table containers must use the internal .table-scroll wrapper and preserve IDs
    assert '<div id="rbacMatrixWrap" class="scroll table-scroll"></div>' in html
    assert '<div id="benchTableWrap" class="scroll table-scroll" style="max-height:460px;"></div>' in html
    assert '<div id="benchProvenanceWrap" class="table-scroll" style="margin-top:14px;"></div>' in html
    assert 'class="row bench-compare-row"' in html

    # Internal horizontal scroll styling must be defined with max-width: 100% and grid min-width: 0 guards
    css = html[html.index("<style>") : html.index("</style>")]
    assert ".table-scroll" in css
    assert "overflow-x: auto;" in css
    assert "max-width: 100%;" in css
    assert "#rbacMatrixWrap table" in css
    assert "#benchTableWrap table" in css
    assert "#benchProvenanceWrap table" in css
    assert ".bench-compare-row" in css
    assert "@media (max-width: 1120px)" in css
    assert "minmax(min(420px, 100%), 1fr)" in css
    assert "minmax(min(380px, 100%), 1fr)" in css
    assert "min-width: 0;" in css


def test_stage4_guided_demo_and_retrieval_defaults_match_gateway_service(tmp_path: Path):
    """Verify Guided Demo seeded entity matches Smart Retrieval default & Gateway presets."""
    db_file = tmp_path / "stage4_guided_demo_defaults.db"
    client = TestClient(create_app(db_path=str(db_file), llm_mode="local"))
    html = client.get("/").text

    # Default #qText and Gateway / Time-Travel presets must query Gateway Service (matching runGuidedDemo)
    assert '<input id="qText" value="What Python version does Gateway Service use?" />' in html
    assert "Gateway Service uses Python 3.10." in html
    assert "Gateway Service migrated to Python 3.12." in html
    preset_start = html.index("function applyQueryPreset(presetKey)")
    preset_end = html.index("function switchView(")
    preset_block = html[preset_start:preset_end]
    assert 'qText.value = "What Python version does Gateway Service use?"' in preset_block
    assert "Payment Gateway" not in preset_block

    # Seed exact 5 claims created by runGuidedDemo()
    base = client.post(
        "/ingest",
        json={
            "content": "Gateway Service uses Python 3.10.",
            "source_id": "ops_wiki",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    )
    assert base.status_code == 200
    base_id = base.json()["primary_node"]["id"]

    assert client.post(
        "/ingest",
        json={
            "content": "Auth Sidecar's base runtime is python:3.10-slim.",
            "source_id": "build_svc",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "depends_on_ids": [base_id],
            "caller_role": "admin",
        },
    ).status_code == 200

    assert client.post(
        "/ingest",
        json={
            "content": "Gateway Service migrated to Python 3.12.",
            "source_id": "ci_webhook",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).status_code == 200

    assert client.post(
        "/ingest",
        json={
            "content": "Account 9901's freeze status is HOLD_FRAUD.",
            "source_id": "auditor_alpha",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    ).status_code == 200

    assert client.post(
        "/ingest",
        json={
            "content": "Account 9901's freeze status is CLEAR_NORMAL.",
            "source_id": "auditor_beta",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    ).status_code == 200

    # Querying the aligned default question returns ONLY gateway_service = 3.12
    q_gw = client.post(
        "/query",
        json={"question": "What Python version does Gateway Service use?", "caller_role": "all", "k": 5},
    )
    assert q_gw.status_code == 200
    gw_body = q_gw.json()
    assert [(m["node"]["entity"], m["node"]["value"]) for m in gw_body["selected_memories"]] == [
        ("gateway_service", "3.12")
    ]
    assert "3.12" in gw_body["answer"]

    # Auth Sidecar NEEDS_REVIEW warning and Account 9901 conflict remain preserved
    q_sidecar = client.post(
        "/query",
        json={"question": "What is Auth Sidecar's base runtime?", "caller_role": "all", "k": 5},
    ).json()
    assert any("NEEDS_REVIEW" in w for w in q_sidecar["warnings"])
    assert client.get("/conflicts", params={"caller_role": "compliance_auditor"}).json()["count"] == 1
