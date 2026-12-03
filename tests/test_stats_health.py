"""Tests for Task 3: Dynamic Memory Health Dashboard (GET /stats, duplicate counting, RBAC, verify)."""

import re
import shutil
import subprocess

from fastapi.testclient import TestClient
import pytest

from api.app import create_app


@pytest.fixture
def api_client(tmp_path):
    """Provide an isolated FastAPI TestClient with authorized and non-resolver reviewers."""
    db_file = tmp_path / "stats_health.db"
    reviewers = {
        "admin_1": "admin",
        "auditor_1": "compliance_auditor",
        "reviewer_1": "reviewer",
        "support_1": "support_agent",
    }
    app = create_app(
        db_path=str(db_file),
        llm_mode="local",
        authorized_reviewers=reviewers,
    )
    with TestClient(app) as client:
        yield client


def test_stats_empty_database(api_client: TestClient):
    """Empty database returns zero counts cleanly with zero errors."""
    for role in ("all", "support_agent", "compliance_auditor", "admin"):
        resp = api_client.get("/stats", params={"caller_role": role})
        assert resp.status_code == 200
        data = resp.json()
        assert data["caller_role"] == role
        assert data["total_memories"] == 0
        assert data["active_memories"] == 0
        assert data["historical_memories"] == 0
        assert data["contested_memories"] == 0
        assert data["rejected_memories"] == 0
        assert data["needs_review_memories"] == 0
        assert data["contested_groups"] == 0
        assert data["average_confidence"] == 0.0
        assert data["average_active_confidence"] == 0.0
        assert data["duplicates_eliminated"] == 0
        assert data["duplicate_breakdown"] == {
            "same_source_dedups": 0,
            "contest_duplicates_ignored": 0,
            "corroboration_merges": 0,
        }


def test_stats_dynamic_calculations_and_no_duplicate_double_counting(api_client: TestClient):
    """
    Verify all 7 metrics dynamically and ensure duplicate counting counts only
    in-place dedup/merge events without double counting UPDATE_NODE or upgrades.
    """
    # 1. Base documentation memory (conf = 0.75)
    r1 = api_client.post(
        "/ingest",
        json={
            "content": "Payment API uses Python 3.10.",
            "entity": "payment_api",
            "attribute": "python_version",
            "value": "3.10",
            "source_id": "wiki_1",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    ).json()
    base_id = r1["primary_node"]["id"]

    # 2. Same-source repeat -> DEDUP_SAME_SOURCE (+1)
    api_client.post(
        "/ingest",
        json={
            "content": "Payment API uses Python 3.10.",
            "entity": "payment_api",
            "attribute": "python_version",
            "value": "3.10",
            "source_id": "wiki_1",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    )

    # 3. Distinct-source equal-authority corroboration -> CORROBORATE_MERGE (+1, conf 0.75 -> 0.77)
    api_client.post(
        "/ingest",
        json={
            "content": "Payment API uses Python 3.10.",
            "entity": "payment_api",
            "attribute": "python_version",
            "value": "3.10",
            "source_id": "wiki_2",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    )

    # 4. Dependent memory on base_id
    api_client.post(
        "/ingest",
        json={
            "content": "Payment Worker's image is py310.",
            "entity": "payment_worker",
            "attribute": "image",
            "value": "py310",
            "source_id": "build_svc",
            "source_type": "verified_system",
            "verified": True,
            "depends_on_ids": [base_id],
            "caller_role": "admin",
        },
    )

    # 5. Higher-authority SUPERSEDE -> payment_api becomes HISTORICAL, payment_worker becomes NEEDS_REVIEW
    # Must NOT increment duplicates_eliminated!
    api_client.post(
        "/ingest",
        json={
            "content": "Payment API migrated to Python 3.12.",
            "entity": "payment_api",
            "attribute": "python_version",
            "value": "3.12",
            "source_id": "ci_webhook",
            "source_type": "verified_system",
            "verified": True,
            "caller_role": "admin",
        },
    )

    # 6. Higher-authority confirmation of same value on a new claim (creates new ACTIVE + HISTORICAL old)
    # Must NOT count as an eliminated duplicate since both nodes are stored!
    api_client.post(
        "/ingest",
        json={
            "content": "Cache API's port is 6379.",
            "entity": "cache_api",
            "attribute": "port",
            "value": "6379",
            "source_id": "chat_1",
            "source_type": "chat_claim",
            "caller_role": "support_agent",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Cache API's port is 6379.",
            "entity": "cache_api",
            "attribute": "port",
            "value": "6379",
            "source_id": "k8s_sync",
            "source_type": "verified_system",
            "verified": True,
            "caller_role": "admin",
        },
    )

    # 7. Low-authority REJECT on cache_api
    api_client.post(
        "/ingest",
        json={
            "content": "Cache API's port is 9999.",
            "entity": "cache_api",
            "attribute": "port",
            "value": "9999",
            "source_id": "rumor_1",
            "source_type": "unverified_external",
            "caller_role": "all",
        },
    )

    # 8. Contested conflict + same-source duplicate ignored (+1 contest_duplicates_ignored)
    api_client.post(
        "/ingest",
        json={
            "content": "Queue API's mode is FIFO.",
            "entity": "queue_api",
            "attribute": "mode",
            "value": "FIFO",
            "source_id": "eng_a",
            "source_type": "authenticated_user",
            "caller_role": "devops_lead",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Queue API's mode is LIFO.",
            "entity": "queue_api",
            "attribute": "mode",
            "value": "LIFO",
            "source_id": "eng_b",
            "source_type": "authenticated_user",
            "caller_role": "devops_lead",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Queue API's mode is FIFO.",
            "entity": "queue_api",
            "attribute": "mode",
            "value": "FIFO",
            "source_id": "eng_a",
            "source_type": "authenticated_user",
            "caller_role": "devops_lead",
        },
    )

    stats = api_client.get("/stats", params={"caller_role": "all"}).json()
    # Stored nodes:
    # - payment_api 3.10 (historical, conf 0.77)
    # - payment_worker (needs_review, conf 0.99)
    # - payment_api 3.12 (active, conf 0.99)
    # - cache_api chat (historical, conf 0.50)
    # - cache_api k8s (active, conf 0.99)
    # - cache_api rumor (rejected, conf 0.25)
    # - queue_api FIFO (contested, conf 0.85)
    # - queue_api LIFO (contested, conf 0.85)
    assert stats["total_memories"] == 8
    assert stats["active_memories"] == 2
    assert stats["historical_memories"] == 2
    assert stats["needs_review_memories"] == 1
    assert stats["rejected_memories"] == 1
    assert stats["contested_memories"] == 2
    assert stats["contested_groups"] == 1

    expected_avg = round((0.77 + 0.99 + 0.99 + 0.50 + 0.99 + 0.25 + 0.85 + 0.85) / 8, 4)
    assert stats["average_confidence"] == pytest.approx(expected_avg)
    assert stats["average_active_confidence"] == pytest.approx(0.99)

    # Exactly 3 duplicates eliminated (1 same-source + 1 corroboration merge + 1 contest duplicate ignored)
    assert stats["duplicates_eliminated"] == 3
    assert stats["duplicate_breakdown"] == {
        "same_source_dedups": 1,
        "contest_duplicates_ignored": 1,
        "corroboration_merges": 1,
    }


def test_stats_rbac_filtering_hides_restricted_counts_and_duplicates(api_client: TestClient):
    """Unauthorized callers never see restricted memories, confidence, or duplicates in /stats."""
    # Public node (conf 0.99)
    api_client.post(
        "/ingest",
        json={
            "content": "Public API is HEALTHY.",
            "source_id": "monitor",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    )

    # Restricted compliance_auditor contested pair + same-source dedup
    api_client.post(
        "/ingest",
        json={
            "content": "Vault 500's status is HOLD.",
            "entity": "vault_500",
            "attribute": "status",
            "value": "HOLD",
            "source_id": "aud_1",
            "source_type": "chat_claim",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Vault 500's status is HOLD.",
            "entity": "vault_500",
            "attribute": "status",
            "value": "HOLD",
            "source_id": "aud_1",
            "source_type": "chat_claim",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Vault 500's status is RELEASE.",
            "entity": "vault_500",
            "attribute": "status",
            "value": "RELEASE",
            "source_id": "aud_2",
            "source_type": "chat_claim",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )

    # Admin-only ([]) node + corroboration merge
    api_client.post(
        "/ingest",
        json={
            "content": "Root Key's rotation is MONTHLY.",
            "entity": "root_key",
            "attribute": "rotation",
            "value": "MONTHLY",
            "source_id": "hsm_a",
            "source_type": "chat_claim",
            "allowed_roles": [],
            "caller_role": "admin",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Root Key's rotation is MONTHLY.",
            "entity": "root_key",
            "attribute": "rotation",
            "value": "MONTHLY",
            "source_id": "hsm_b",
            "source_type": "chat_claim",
            "allowed_roles": [],
            "caller_role": "admin",
        },
    )

    # support_agent and devops_lead see ONLY the 1 public node and 0 duplicates
    for role in ("all", "support_agent", "devops_lead", "security_admin"):
        st = api_client.get("/stats", params={"caller_role": role}).json()
        assert st["total_memories"] == 1
        assert st["active_memories"] == 1
        assert st["contested_memories"] == 0
        assert st["contested_groups"] == 0
        assert st["duplicates_eliminated"] == 0
        assert st["average_confidence"] == pytest.approx(0.99)

    # compliance_auditor sees public + vault_500 (3 total, 2 contested, 1 dup), NOT admin-only root_key
    aud_st = api_client.get("/stats", params={"caller_role": "compliance_auditor"}).json()
    assert aud_st["total_memories"] == 3
    assert aud_st["active_memories"] == 1
    assert aud_st["contested_memories"] == 2
    assert aud_st["contested_groups"] == 1
    assert aud_st["duplicates_eliminated"] == 1

    # admin sees all 4 nodes and both duplicates (1 same-source + 1 corroboration merge)
    adm_st = api_client.get("/stats", params={"caller_role": "admin"}).json()
    assert adm_st["total_memories"] == 4
    assert adm_st["active_memories"] == 2
    assert adm_st["contested_memories"] == 2
    assert adm_st["duplicates_eliminated"] == 2


def test_stats_update_after_ingest_resolve_and_verify_mutations(api_client: TestClient):
    """Metrics update immediately after ingestion, conflict resolution, and NEEDS_REVIEW verification."""
    # Seed base + dependent -> supersede (creates NEEDS_REVIEW)
    base = api_client.post(
        "/ingest",
        json={
            "content": "Gateway uses Python 3.10.",
            "source_id": "wiki",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]
    dep_id = api_client.post(
        "/ingest",
        json={
            "content": "Sidecar's runtime is py310.",
            "entity": "sidecar",
            "attribute": "runtime",
            "value": "py310",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "depends_on_ids": [base],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    api_client.post(
        "/ingest",
        json={
            "content": "Gateway migrated to Python 3.12.",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "caller_role": "admin",
        },
    )

    s1 = api_client.get("/stats", params={"caller_role": "all"}).json()
    assert s1["total_memories"] == 3
    assert s1["active_memories"] == 1
    assert s1["historical_memories"] == 1
    assert s1["needs_review_memories"] == 1

    # Unauthorized verify fails 403; non-needs_review node fails 400
    assert api_client.post(f"/nodes/{dep_id}/verify", json={"reviewer_id": "support_1"}).status_code == 403
    assert api_client.post(f"/nodes/{base}/verify", json={"reviewer_id": "auditor_1"}).status_code == 400

    # Authorized verify flips NEEDS_REVIEW -> ACTIVE and updates stats
    ver = api_client.post(f"/nodes/{dep_id}/verify", json={"reviewer_id": "auditor_1"})
    assert ver.status_code == 200
    assert ver.json()["node"]["status"] == "active"

    s2 = api_client.get("/stats", params={"caller_role": "all"}).json()
    assert s2["active_memories"] == 2
    assert s2["needs_review_memories"] == 0

    # Create contested conflict and resolve -> contested drops 2->0, active +1, historical +1
    c1 = api_client.post(
        "/ingest",
        json={
            "content": "Service X's tier is GOLD.",
            "source_id": "a1",
            "source_type": "authenticated_user",
            "caller_role": "compliance_auditor",
        },
    ).json()["primary_node"]["id"]
    api_client.post(
        "/ingest",
        json={
            "content": "Service X's tier is SILVER.",
            "source_id": "a2",
            "source_type": "authenticated_user",
            "caller_role": "compliance_auditor",
        },
    )
    s3 = api_client.get("/stats", params={"caller_role": "all"}).json()
    assert s3["contested_memories"] == 2
    assert s3["contested_groups"] == 1

    api_client.post("/resolve", json={"winner_node_id": c1, "reviewer_id": "auditor_1"})
    s4 = api_client.get("/stats", params={"caller_role": "all"}).json()
    assert s4["contested_memories"] == 0
    assert s4["contested_groups"] == 0
    assert s4["active_memories"] == 3
    assert s4["historical_memories"] == 2


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for JS Memory Health UI tests")
def test_dashboard_memory_health_ui_and_refresh_js(api_client: TestClient):
    """Verify Memory Health cards render empty state, live stats, role switches, and verifyNode refresh."""
    html = api_client.get("/").text
    script_match = re.search(r"<script>(.*)</script>", html, re.S)
    assert script_match is not None
    dashboard_js = script_match.group(1)

    harness = r"""
const assert = require("assert");
const vm = require("vm");

function makeEl(id, initialValue = "") {
  const classes = new Set();
  const listeners = {};
  return {
    id,
    value: initialValue,
    checked: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    style: {},
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      contains: (c) => classes.has(c),
    },
    addEventListener: (ev, fn) => {
      (listeners[ev] = listeners[ev] || []).push(fn);
    },
    trigger: async (ev) => {
      for (const fn of (listeners[ev] || [])) await fn();
    },
  };
}

const elements = {
  globalRole: makeEl("globalRole", "all"),
  resWinnerId: makeEl("resWinnerId", ""),
  resReviewerId: makeEl("resReviewerId", "auditor_1"),
  qK: makeEl("qK", "5"),
};

let currentStats = {
  caller_role: "all",
  total_memories: 0,
  active_memories: 0,
  historical_memories: 0,
  contested_memories: 0,
  rejected_memories: 0,
  needs_review_memories: 0,
  unverified_provenance_memories: 0,
  contested_groups: 0,
  average_confidence: 0.0,
  average_active_confidence: 0.0,
  duplicates_eliminated: 0,
  duplicate_breakdown: { same_source_dedups: 0, contest_duplicates_ignored: 0, corroboration_merges: 0 },
  total_edges: 0,
};

const jsonResp = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
});

const requestedStatsRoles = [];
async function fakeFetch(url, opts = {}) {
  if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
  if (url.startsWith("/stats")) {
    requestedStatsRoles.push(url);
    return jsonResp(200, currentStats);
  }
  if (url.startsWith("/conflicts")) return jsonResp(200, { caller_role: "all", count: 0, conflicts: [] });
  if (url.startsWith("/graph")) return jsonResp(200, { nodes: [{ id: "mem_rev", entity: "sidecar", attribute: "runtime", value: "py310", content: "Sidecar py310", status: "needs_review", confidence: 0.99, allowed_roles: ["all"] }], edges: [], stats: { total_nodes: 1, total_edges: 0 } });
  if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
  if (url === "/nodes/mem_rev/verify") {
    currentStats = {
      ...currentStats,
      active_memories: currentStats.active_memories + 1,
      needs_review_memories: 0,
    };
    return jsonResp(200, { status: "verified", node: { id: "mem_rev", status: "active" } });
  }
  if (url === "/benchmarks/report") return jsonResp(404, { detail: "missing" });
  return jsonResp(200, {});
}

const ctx = vm.createContext({
  document: { getElementById: (id) => elements[id] || (elements[id] = makeEl(id)) },
  fetch: fakeFetch,
  alert: () => {},
  encodeURIComponent,
  JSON,
  Number,
  String,
  Array,
  Object,
  Date,
  Promise,
  Error,
  setTimeout,
});
vm.runInContext(process.argv[1], ctx);

(async () => {
  await new Promise((r) => setTimeout(r, 20));
  // Empty state renders cleanly
  assert.ok(elements.memoryHealthEmpty.textContent.includes("No accessible memories recorded"));
  assert.ok(elements.memoryHealthGrid.innerHTML.includes("Total Memories"));
  assert.ok(elements.memoryHealthGrid.innerHTML.includes("—"));
  assert.ok(elements.graphNodes.innerHTML.includes("Mark Verified"));

  // Populated stats after role change
  currentStats = {
    caller_role: "compliance_auditor",
    total_memories: 10,
    active_memories: 5,
    historical_memories: 2,
    contested_memories: 2,
    rejected_memories: 0,
    needs_review_memories: 1,
    unverified_provenance_memories: 3,
    contested_groups: 1,
    average_confidence: 0.84,
    average_active_confidence: 0.92,
    duplicates_eliminated: 4,
    duplicate_breakdown: { same_source_dedups: 2, contest_duplicates_ignored: 1, corroboration_merges: 1 },
    total_edges: 6,
  };
  elements.globalRole.value = "compliance_auditor";
  await elements.globalRole.trigger("change");
  assert.ok(requestedStatsRoles.some((u) => u === "/stats?caller_role=compliance_auditor"));
  assert.strictEqual(elements.memoryHealthEmpty.textContent, "");
  assert.ok(elements.memoryHealthGrid.innerHTML.includes("0.84"));
  assert.ok(elements.memoryHealthGrid.innerHTML.includes("2 same-src | 1 merged | 1 contested"));

  // Verify node triggers refreshAll and updates Memory Health cards
  await ctx.verifyNode("mem_rev");
  assert.ok(elements.refreshStatus.textContent.includes("Verified mem_rev -> active"));
  assert.ok(elements.memoryHealthGrid.innerHTML.includes(">6<"));

  console.log("MEMORY_HEALTH_UI_PASSED");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        ["node", "-e", harness, dashboard_js],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Memory Health UI test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "MEMORY_HEALTH_UI_PASSED" in proc.stdout
