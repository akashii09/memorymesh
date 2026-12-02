"""API endpoint, RBAC, end-to-end workflow, and benchmark report tests (Task E)."""

from datetime import datetime, timezone
import json

from fastapi.testclient import TestClient
import pytest

from api.app import create_app


@pytest.fixture
def api_client(tmp_path):
    """Provide an isolated FastAPI TestClient backed by a temporary SQLite DB."""
    db_file = tmp_path / "api_test.db"
    app = create_app(db_path=str(db_file), llm_mode="local")
    with TestClient(app) as client:
        yield client


def test_health_and_dashboard_served(api_client: TestClient):
    """GET /health and GET / return expected metadata and HTML dashboard."""
    health = api_client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "local"
    assert body["db_name"] == "api_test.db"
    assert body["benchmark_report_available"] is True

    dash = api_client.get("/")
    assert dash.status_code == 200
    assert "MemoryMesh Dashboard" in dash.text


def test_ingest_validation_and_error_handling(api_client: TestClient):
    """Blank inputs, unknown dependencies, and chronological violations return clean HTTP errors."""
    bad_blank = api_client.post("/ingest", json={"content": "   "})
    assert bad_blank.status_code == 422

    bad_dep = api_client.post(
        "/ingest",
        json={
            "content": "Service X uses Python 3.12.",
            "depends_on_ids": ["mem_nonexistent"],
        },
    )
    assert bad_dep.status_code == 400

    # Chronological supersession violation returns 400
    r1 = api_client.post(
        "/ingest",
        json={
            "content": "Service Y uses Python 3.10.",
            "source_id": "doc_1",
            "source_type": "documentation",
            "valid_from": "2026-11-10T09:00:00Z",
        },
    )
    assert r1.status_code == 200

    r_past = api_client.post(
        "/ingest",
        json={
            "content": "Service Y migrated to Python 3.12.",
            "source_id": "ci_1",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": "2026-10-01T09:00:00Z",
        },
    )
    assert r_past.status_code == 400


def test_ingest_query_conflict_resolution_and_cascade_workflow(api_client: TestClient):
    """End-to-end ingest -> dependency cascade -> equal-authority contest -> resolve -> query."""
    # 1. Public base + dependent + supersession cascade
    base = api_client.post(
        "/ingest",
        json={
            "content": "Gateway Service uses Python 3.10.",
            "source_id": "wiki",
            "source_type": "documentation",
        },
    )
    assert base.status_code == 200
    base_id = base.json()["primary_node"]["id"]

    child = api_client.post(
        "/ingest",
        json={
            "content": "Auth Sidecar uses python_3_10_slim.",
            "entity": "auth_sidecar",
            "attribute": "base_image",
            "value": "python:3.10-slim",
            "source_id": "build_svc",
            "source_type": "verified_system",
            "verified": True,
            "depends_on_ids": [base_id],
        },
    )
    assert child.status_code == 200

    upgrade = api_client.post(
        "/ingest",
        json={
            "content": "Gateway Service migrated to Python 3.12.",
            "source_id": "ci_webhook",
            "source_type": "verified_system",
            "verified": True,
        },
    )
    assert upgrade.status_code == 200
    assert upgrade.json()["action"] == "supersede"
    assert upgrade.json()["cascade_alerts"]

    q_dep = api_client.post(
        "/query",
        json={"question": "What base image does Auth Sidecar use?", "caller_role": "all"},
    )
    assert q_dep.status_code == 200
    q_dep_data = q_dep.json()
    assert q_dep_data["selected_memories"][0]["node"]["status"] == "needs_review"
    assert any("NEEDS_REVIEW" in w for w in q_dep_data["warnings"])

    # 2. Equal-authority conflict -> CONTEST -> unauthorized resolve 403 -> authorized resolve 200
    c1 = api_client.post(
        "/ingest",
        json={
            "content": "Account 404's tier is GOLD.",
            "source_id": "analyst_1",
            "source_type": "authenticated_user",
        },
    )
    c2 = api_client.post(
        "/ingest",
        json={
            "content": "Account 404's tier is PLATINUM.",
            "source_id": "analyst_2",
            "source_type": "authenticated_user",
        },
    )
    assert c2.status_code == 200
    assert c2.json()["action"] == "contest"
    winner_id = c2.json()["primary_node"]["id"]

    q_contested = api_client.post(
        "/query",
        json={"question": "What is Account 404's tier?", "caller_role": "all"},
    )
    assert q_contested.json()["selected_memories"] == []
    assert any("CONTESTED" in w for w in q_contested.json()["warnings"])

    unauth_res = api_client.post(
        "/resolve",
        json={"winner_node_id": winner_id, "reviewer_id": "unknown_actor"},
    )
    assert unauth_res.status_code == 403

    auth_res = api_client.post(
        "/resolve",
        json={"winner_node_id": winner_id, "reviewer_id": "auditor_1"},
    )
    assert auth_res.status_code == 200
    assert auth_res.json()["winner_node"]["status"] == "active"

    q_resolved = api_client.post(
        "/query",
        json={"question": "What is Account 404's tier?", "caller_role": "all"},
    )
    assert q_resolved.json()["selected_memories"][0]["node"]["value"] == "PLATINUM"

    # Missing node resolve returns 404
    missing_res = api_client.post(
        "/resolve",
        json={"winner_node_id": "mem_missing", "reviewer_id": "auditor_1"},
    )
    assert missing_res.status_code == 404


def test_rbac_enforced_across_all_api_endpoints(api_client: TestClient):
    """Restricted records never leak across ingest, query, graph, audit, or resolve."""
    secret = "SECRET_TOKEN_XYZ_99"

    # Ingest public node so unauthorized graph/audit counts can be verified independently
    pub = api_client.post(
        "/ingest",
        json={
            "content": "Public Portal is ONLINE.",
            "source_id": "status_bot",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
        },
    )
    assert pub.status_code == 200

    # Unauthorized caller_role on ingest receives redacted node summary
    priv = api_client.post(
        "/ingest",
        json={
            "content": f"Vault 88's root token is {secret}.",
            "source_id": "vault_daemon",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "support_agent",
        },
    )
    assert priv.status_code == 200
    assert secret not in priv.text
    assert priv.json()["primary_node"]["id"] == "[REDACTED]"

    # Create a second restricted contested claim as compliance_auditor
    c_a = api_client.post(
        "/ingest",
        json={
            "content": "Case 77's verdict is HOLD_SECRET_A.",
            "source_id": "aud_a",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    c_b = api_client.post(
        "/ingest",
        json={
            "content": "Case 77's verdict is RELEASE_SECRET_B.",
            "source_id": "aud_b",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    contested_id = c_b.json()["primary_node"]["id"]

    # Unauthorized query: no secret leaks, ACCESS_DENIED redacted
    q_unauth = api_client.post(
        "/query",
        json={"question": "What is Vault 88's root token?", "caller_role": "support_agent"},
    )
    assert q_unauth.status_code == 200
    assert secret not in q_unauth.text
    q_data = q_unauth.json()
    assert q_data["selected_memories"] == []
    assert q_data["warnings"] == []
    assert any(
        ex["reason"] == "access_denied" and ex["node_id"] == "[REDACTED]"
        for ex in q_data["excluded_memories"]
    )

    # Unauthorized graph: only 1 public node visible; stats do not leak restricted counts
    g_unauth = api_client.get("/graph", params={"caller_role": "support_agent"})
    assert g_unauth.status_code == 200
    assert secret not in g_unauth.text
    assert g_unauth.json()["stats"]["total_nodes"] == 1

    # Unauthorized audit: zero secret tokens or restricted IDs
    a_unauth = api_client.get("/audit", params={"caller_role": "support_agent"})
    assert a_unauth.status_code == 200
    assert secret not in a_unauth.text
    assert "HOLD_SECRET_A" not in a_unauth.text
    assert contested_id not in a_unauth.text

    # Reviewer without compliance_auditor role cannot resolve compliance_auditor-only contest
    forbidden_res = api_client.post(
        "/resolve",
        json={"winner_node_id": contested_id, "reviewer_id": "reviewer_1"},
    )
    assert forbidden_res.status_code == 403

    # Authorized compliance_auditor sees everything cleanly
    q_auth = api_client.post(
        "/query",
        json={"question": "What is Vault 88's root token?", "caller_role": "compliance_auditor"},
    )
    assert q_auth.status_code == 200
    assert q_auth.json()["selected_memories"][0]["node"]["value"] == secret

    g_auth = api_client.get("/graph", params={"caller_role": "compliance_auditor"})
    assert g_auth.json()["stats"]["total_nodes"] == 4


def test_benchmark_report_endpoint_read_only_and_missing_404(api_client: TestClient, tmp_path):
    """GET /benchmarks/report serves real Task D report and returns 404 when missing."""
    resp = api_client.get("/benchmarks/report")
    assert resp.status_code == 200
    report = resp.json()
    assert report["total_dataset_scenarios"] == 100
    assert report["tracks"]["structured"]["evaluated_scenario_count"] == 100
    assert report["tracks"]["raw_nl"]["evaluated_scenario_count"] == 86
    assert report["tracks"]["raw_nl"]["not_supported_scenario_count"] == 14
    assert (
        report["tracks"]["structured"]["systems"]["naive_rag"]["conflict"]["precision"]
        == "NOT_SUPPORTED"
    )

    missing_app = create_app(
        db_path=str(tmp_path / "missing.db"),
        report_path=tmp_path / "nonexistent_report.json",
        llm_mode="local",
    )
    with TestClient(missing_app) as client2:
        miss = client2.get("/benchmarks/report")
        assert miss.status_code == 404


def test_dashboard_refresh_views_wiring_and_role_switch_reload(api_client: TestClient):
    """Dashboard Refresh Views button is wired cleanly and role switches reload Graph & Audit."""
    html = api_client.get("/").text
    assert 'id="refreshViewsBtn"' in html
    assert 'id="refreshStatus"' in html
    assert 'addEventListener("click", refreshAll)' in html
    assert 'addEventListener("change", refreshAll)' in html
    assert 'cache: "no-store"' in html

    # Seed public + restricted memories, then verify refreshing Graph & Audit per role
    api_client.post(
        "/ingest",
        json={
            "content": "Public Gateway uses Python 3.12.",
            "source_id": "ops",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
        },
    )
    r2 = api_client.post(
        "/ingest",
        json={
            "content": "Audit Vault's key is AUDIT_ONLY_KEY_42.",
            "source_id": "vault",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    restricted_id = r2.json()["primary_node"]["id"]

    g_public = api_client.get("/graph", params={"caller_role": "support_agent"}).json()
    a_public = api_client.get("/audit", params={"caller_role": "support_agent", "limit": 50}).json()
    assert g_public["stats"]["total_nodes"] == 1
    assert restricted_id not in [e["node_id"] for e in a_public["entries"]]
    assert "AUDIT_ONLY_KEY_42" not in json.dumps(a_public)

    g_auditor = api_client.get("/graph", params={"caller_role": "compliance_auditor"}).json()
    a_auditor = api_client.get("/audit", params={"caller_role": "compliance_auditor", "limit": 50}).json()
    assert g_auditor["stats"]["total_nodes"] == 2
    assert restricted_id in [e["node_id"] for e in a_auditor["entries"]]
