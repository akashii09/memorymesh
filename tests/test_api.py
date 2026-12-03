"""API endpoint, RBAC, end-to-end workflow, and benchmark report tests (Task E)."""

from datetime import datetime, timezone
import json
import re
import shutil
import subprocess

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
            "caller_role": "devops_lead",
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
            "caller_role": "admin",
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
            "caller_role": "devops_lead",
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
            "caller_role": "admin",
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
            "caller_role": "admin",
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
            "caller_role": "compliance_auditor",
        },
    )
    c2 = api_client.post(
        "/ingest",
        json={
            "content": "Account 404's tier is PLATINUM.",
            "source_id": "analyst_2",
            "source_type": "authenticated_user",
            "caller_role": "compliance_auditor",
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
            "caller_role": "admin",
        },
    )
    assert pub.status_code == 200

    # Unauthorized caller_role on ingest (restricted target + privileged provenance) is rejected 403
    unauth_priv = api_client.post(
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
    assert unauth_priv.status_code == 403
    assert secret not in unauth_priv.text

    # Authorized admin ingests the restricted verified_system secret cleanly
    priv = api_client.post(
        "/ingest",
        json={
            "content": f"Vault 88's root token is {secret}.",
            "source_id": "vault_daemon",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    )
    assert priv.status_code == 200
    assert priv.json()["primary_node"]["allowed_roles"] == ["compliance_auditor"]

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


def test_dashboard_refresh_views_and_role_switch_reload(api_client: TestClient):
    """Changing caller_role reloads Graph and Audit views strictly scoped to that role."""
    pub = api_client.post(
        "/ingest",
        json={
            "content": "Public Gateway uses Python 3.12.",
            "source_id": "ops",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    )
    assert pub.status_code == 200
    r2 = api_client.post(
        "/ingest",
        json={
            "content": "Audit Vault's key is AUDIT_ONLY_KEY_42.",
            "source_id": "vault",
            "source_type": "authenticated_user",
            "verified": False,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    assert r2.status_code == 200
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


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for JS behavioral tests")
def test_dashboard_js_hardening_behaviors(api_client: TestClient):
    """Execute actual dashboard JS in Node vm to verify locks, error handling, demo idempotency, and refresh."""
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

const defaults = {
  globalRole: "all",
  healthStatus: "",
  refreshViewsBtn: "",
  refreshStatus: "",
  guidedDemoBtn: "",
  ingContent: "Gateway Service uses Python 3.10.",
  ingSourceId: "ops_wiki",
  ingSourceType: "documentation",
  ingRoles: "all",
  ingScope: "",
  ingDeps: "",
  ingFlags: "normal",
  ingParseNl: "",
  ingRefTime: "",
  ingUseNowBtn: "",
  ingestBtn: "",
  ingestStatus: "",
  ingestOutput: "",
  qText: "What Python version does Gateway Service use?",
  qScope: "",
  qAsOf: "",
  qK: "5",
  qAutoParseNl: "",
  qRefTime: "",
  qUseNowBtn: "",
  queryBtn: "",
  queryStatus: "",
  queryClarification: "",
  queryWarnings: "",
  queryAnswer: "",
  querySelected: "",
  queryExcluded: "",
  resWinnerId: "",
  resReviewerId: "auditor_1",
  resolveBtn: "",
  resolveStatus: "",
  resolveOutput: "",
  graphStats: "",
  graphNodes: "",
  graphEdges: "",
  auditCount: "",
  auditTable: "",
  benchNotes: "",
  benchCharts: "",
  benchTableWrap: "",
};

const elements = {};
for (const [k, v] of Object.entries(defaults)) elements[k] = makeEl(k, v);

let fetchImpl = null;
const fetchCalls = [];
function fakeFetch(url, opts = {}) {
  fetchCalls.push({ url, opts });
  return fetchImpl(url, opts);
}

const jsonResp = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
});

let seededDemo = false;
fetchImpl = async (url, opts) => {
  if (url === "/health") {
    return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
  }
  if (url.startsWith("/graph")) {
    return jsonResp(200, {
      nodes: seededDemo ? [{ id: "mem_gw2", entity: "gateway_service", attribute: "python_version", value: "3.12", content: "Gateway Service migrated to Python 3.12.", status: "active", confidence: 0.99, allowed_roles: ["all"] }] : [],
      edges: [],
      stats: { total_nodes: seededDemo ? 1 : 0, total_edges: 0 },
    });
  }
  if (url.startsWith("/audit")) {
    return jsonResp(200, { count: 0, entries: [] });
  }
  if (url === "/benchmarks/report") {
    return jsonResp(404, { detail: "missing" });
  }
  return jsonResp(200, {});
};

let alerted = false;
const ctx = vm.createContext({
  document: { getElementById: (id) => elements[id] || (elements[id] = makeEl(id)) },
  fetch: fakeFetch,
  alert: () => { alerted = true; },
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
  // Wait for initial refreshAll() + loadBenchmarkReport()
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(elements.benchNotes.classList.contains("status-err"), true);
  assert.ok(elements.refreshStatus.textContent.includes("Refreshed (all)"));

  // 1. Double-submit lock on submitIngest + button disable/restore
  fetchCalls.length = 0;
  let releaseIngest;
  fetchImpl = async (url) => {
    if (url === "/ingest") {
      await new Promise((r) => { releaseIngest = r; });
      return jsonResp(200, { action: "add_new", primary_node: { id: "mem_1" } });
    }
    if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
    if (url.startsWith("/graph")) return jsonResp(200, { nodes: [], edges: [], stats: { total_nodes: 0, total_edges: 0 } });
    if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
    return jsonResp(200, {});
  };
  const p1 = elements.ingestBtn.trigger("click");
  const p2 = elements.ingestBtn.trigger("click");
  assert.strictEqual(elements.ingestBtn.disabled, true);
  assert.strictEqual(elements.ingestBtn.textContent, "Ingesting...");
  await new Promise((r) => setTimeout(r, 5));
  releaseIngest();
  await Promise.all([p1, p2]);
  assert.strictEqual(fetchCalls.filter((c) => c.url === "/ingest").length, 1);
  assert.strictEqual(elements.ingestBtn.disabled, false);
  assert.strictEqual(elements.ingestStatus.classList.contains("status-ok"), true);

  // 2. Non-2xx JSON error on submitIngest does not trigger refreshAll and reports error
  fetchCalls.length = 0;
  fetchImpl = async () => jsonResp(400, { detail: "Chronological supersession rejected" });
  await elements.ingestBtn.trigger("click");
  assert.strictEqual(elements.ingestStatus.classList.contains("status-err"), true);
  assert.ok(elements.ingestStatus.textContent.includes("Chronological supersession rejected"));
  assert.strictEqual(fetchCalls.some((c) => c.url.startsWith("/graph")), false);
  assert.strictEqual(elements.ingestBtn.disabled, false);

  // 3. Invalid Context Scope JSON uses inline status instead of alert()
  fetchCalls.length = 0;
  elements.ingScope.value = "{bad json";
  await elements.ingestBtn.trigger("click");
  assert.strictEqual(alerted, false);
  assert.strictEqual(elements.ingestStatus.classList.contains("status-err"), true);
  assert.strictEqual(fetchCalls.length, 0);
  elements.ingScope.value = "";

  // 4. submitQuery 422 array detail formatting & clearing stale tables + double-click guard
  elements.querySelected.innerHTML = "<table>stale</table>";
  elements.queryExcluded.innerHTML = "<table>stale</table>";
  fetchImpl = async () => jsonResp(422, { detail: [{ loc: ["body", "as_of"], msg: "invalid datetime" }] });
  await elements.queryBtn.trigger("click");
  assert.strictEqual(elements.queryStatus.classList.contains("status-err"), true);
  assert.ok(elements.queryStatus.textContent.includes("body.as_of: invalid datetime"));
  assert.strictEqual(elements.queryStatus.textContent.includes("[object Object]"), false);
  assert.strictEqual(elements.querySelected.innerHTML, "");
  assert.strictEqual(elements.queryExcluded.innerHTML, "");
  assert.strictEqual(elements.queryBtn.disabled, false);

  // 5. submitResolve network failure & missing winner_node_id validation
  elements.resWinnerId.value = "";
  fetchCalls.length = 0;
  await elements.resolveBtn.trigger("click");
  assert.strictEqual(elements.resolveStatus.classList.contains("status-err"), true);
  assert.strictEqual(fetchCalls.length, 0);

  elements.resWinnerId.value = "mem_abc";
  fetchImpl = async () => { throw new Error("Network down"); };
  await elements.resolveBtn.trigger("click");
  assert.strictEqual(elements.resolveStatus.classList.contains("status-err"), true);
  assert.ok(elements.resolveStatus.textContent.includes("Network down"));
  assert.strictEqual(elements.resolveBtn.disabled, false);

  // 6. runGuidedDemo double-click lock + repeat-run idempotency
  fetchCalls.length = 0;
  seededDemo = false;
  let seq = 0;
  let releaseFirstDemoStep;
  fetchImpl = async (url, opts) => {
    if (url.startsWith("/graph")) {
      return jsonResp(200, {
        nodes: seededDemo ? [{ id: "mem_gw2", entity: "gateway_service", attribute: "python_version", value: "3.12", content: "Gateway Service migrated to Python 3.12.", status: "active", confidence: 0.99, allowed_roles: ["all"] }] : [],
        edges: [],
        stats: { total_nodes: seededDemo ? 1 : 0, total_edges: 0 },
      });
    }
    if (url === "/ingest") {
      seq += 1;
      if (seq === 1) {
        await new Promise((r) => { releaseFirstDemoStep = r; });
      }
      return jsonResp(200, { action: "add_new", primary_node: { id: "mem_demo_" + seq } });
    }
    if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
    if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
    if (url === "/query") return jsonResp(200, { answer: "OK", selected_memories: [], excluded_memories: [], warnings: [], latency_ms: 0.1 });
    return jsonResp(200, {});
  };
  const d1 = elements.guidedDemoBtn.trigger("click");
  const d2 = elements.guidedDemoBtn.trigger("click");
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(elements.guidedDemoBtn.disabled, true);
  releaseFirstDemoStep();
  await Promise.all([d1, d2]);
  assert.strictEqual(fetchCalls.filter((c) => c.url === "/ingest").length, 5);
  assert.ok(elements.refreshStatus.textContent.includes("Guided demo completed"));
  assert.strictEqual(elements.guidedDemoBtn.disabled, false);

  // Second run sees seeded demo and does ZERO /ingest calls
  fetchCalls.length = 0;
  seededDemo = true;
  await elements.guidedDemoBtn.trigger("click");
  assert.strictEqual(fetchCalls.filter((c) => c.url === "/ingest").length, 0);
  assert.ok(elements.refreshStatus.textContent.includes("already loaded"));

  // 7. Role switching + Refresh Views fetches using selected role with cache: no-store
  fetchCalls.length = 0;
  elements.globalRole.value = "compliance_auditor";
  await elements.globalRole.trigger("change");
  assert.ok(fetchCalls.some((c) => c.url === "/graph?caller_role=compliance_auditor" && c.opts.cache === "no-store"));
  assert.ok(fetchCalls.some((c) => c.url === "/audit?caller_role=compliance_auditor&limit=50" && c.opts.cache === "no-store"));

  fetchCalls.length = 0;
  await elements.refreshViewsBtn.trigger("click");
  assert.ok(fetchCalls.some((c) => c.url === "/graph?caller_role=compliance_auditor"));
  assert.ok(fetchCalls.some((c) => c.url === "/audit?caller_role=compliance_auditor&limit=50"));

  // 8. Opt-in NL toggles default off (no silent reference_time) + explicit Use Current UTC + clarification banner
  fetchCalls.length = 0;
  elements.ingParseNl.checked = false;
  elements.ingRefTime.value = "";
  elements.qAutoParseNl.checked = false;
  elements.qRefTime.value = "";
  fetchImpl = async (url) => {
    if (url === "/ingest") return jsonResp(200, { action: "add_new", primary_node: { id: "mem_std" } });
    if (url === "/query") return jsonResp(200, { answer: "Std", selected_memories: [], excluded_memories: [], warnings: [], latency_ms: 0.1 });
    if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
    if (url.startsWith("/graph")) return jsonResp(200, { nodes: [], edges: [], stats: { total_nodes: 0, total_edges: 0 } });
    if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
    return jsonResp(200, {});
  };
  await elements.ingestBtn.trigger("click");
  await elements.queryBtn.trigger("click");
  const stdIngBody = JSON.parse(fetchCalls.find((c) => c.url === "/ingest").opts.body);
  const stdQBody = JSON.parse(fetchCalls.find((c) => c.url === "/query").opts.body);
  assert.strictEqual("parse_nl" in stdIngBody, false);
  assert.strictEqual("reference_time" in stdIngBody, false);
  assert.strictEqual("auto_parse_nl" in stdQBody, false);
  assert.strictEqual("reference_time" in stdQBody, false);

  await elements.ingUseNowBtn.trigger("click");
  await elements.qUseNowBtn.trigger("click");
  assert.ok(/^\d{4}-\d{2}-\d{2}T/.test(elements.ingRefTime.value));
  assert.ok(/^\d{4}-\d{2}-\d{2}T/.test(elements.qRefTime.value));

  fetchCalls.length = 0;
  elements.ingParseNl.checked = true;
  elements.qAutoParseNl.checked = true;
  fetchImpl = async (url) => {
    if (url === "/ingest") return jsonResp(200, { action: "add_new", primary_node: { id: "mem_nl" } });
    if (url === "/query") {
      return jsonResp(200, {
        answer: "Clarification needed: Vague time",
        selected_memories: [],
        excluded_memories: [],
        warnings: ["Temporal Clarification Needed: Vague time"],
        clarification_needed: "Vague temporal expression 'recently' cannot be mapped.",
        latency_ms: 0.2,
      });
    }
    if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
    if (url.startsWith("/graph")) return jsonResp(200, { nodes: [], edges: [], stats: { total_nodes: 0, total_edges: 0 } });
    if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
    return jsonResp(200, {});
  };
  await elements.ingestBtn.trigger("click");
  await elements.queryBtn.trigger("click");
  const nlIngBody = JSON.parse(fetchCalls.find((c) => c.url === "/ingest").opts.body);
  const nlQBody = JSON.parse(fetchCalls.find((c) => c.url === "/query").opts.body);
  assert.strictEqual(nlIngBody.parse_nl, true);
  assert.strictEqual(nlIngBody.reference_time, elements.ingRefTime.value);
  assert.strictEqual(nlQBody.auto_parse_nl, true);
  assert.strictEqual(nlQBody.reference_time, elements.qRefTime.value);
  assert.ok(elements.queryClarification.innerHTML.includes("Clarification Needed:"));
  assert.ok(elements.queryStatus.textContent.includes("Clarification needed:"));

  console.log("ALL_DASHBOARD_JS_BEHAVIORS_PASSED");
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
    assert proc.returncode == 0, f"JS behavioral harness failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "ALL_DASHBOARD_JS_BEHAVIORS_PASSED" in proc.stdout


def test_opt_in_nl_ingest_and_query_preserving_structured_defaults(api_client: TestClient):
    """
    Phase 3: Old structured requests without NL fields stay unchanged, while opt-in
    parse_nl/auto_parse_nl supports grounded dates, context switching, clarification,
    and RBAC-safe historical_mode.
    """
    # 1. Default structured request without new fields works identically
    default_ing = api_client.post(
        "/ingest",
        json={
            "content": "Legacy Service uses Python 3.10.",
            "source_id": "wiki",
            "source_type": "documentation",
            "caller_role": "devops_lead",
        },
    )
    assert default_ing.status_code == 200
    assert default_ing.json()["action"] == "add_new"

    # 2. Opt-in parse_nl=True rejects ungrounded relative dates and slash-ambiguous scopes cleanly (400)
    ungrounded_ing = api_client.post(
        "/ingest",
        json={
            "content": "Server Z migrated to Python 3.12 last month.",
            "source_id": "ci",
            "source_type": "verified_system",
            "parse_nl": True,
            "caller_role": "admin",
        },
    )
    assert ungrounded_ing.status_code == 400

    ambiguous_scope_ing = api_client.post(
        "/ingest",
        json={
            "content": "Server Z uses Python 3.12 for project Alpha/Beta.",
            "source_id": "ci",
            "source_type": "verified_system",
            "parse_nl": True,
            "reference_time": "2026-12-02T10:00:00Z",
            "caller_role": "admin",
        },
    )
    assert ambiguous_scope_ing.status_code == 400

    # 3. Grounded historical chain + restricted 3.11/3.12 via opt-in parse_nl
    r1 = api_client.post(
        "/ingest",
        json={
            "content": "On 2026-09-01, Core API used Python 3.10.",
            "source_id": "wiki",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "parse_nl": True,
            "caller_role": "devops_lead",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["primary_node"]["valid_from"].startswith("2026-09-01")

    r2 = api_client.post(
        "/ingest",
        json={
            "content": "On 2026-10-15, Core API migrated to Python 3.11.",
            "source_id": "ops",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
            "parse_nl": True,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["action"] == "supersede"

    r3 = api_client.post(
        "/ingest",
        json={
            "content": "Core API migrated to Python 3.12 last month.",
            "source_id": "ci_cd",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
            "parse_nl": True,
            "reference_time": "2026-12-02T10:00:00Z",
        },
    )
    assert r3.status_code == 200
    assert r3.json()["primary_node"]["valid_from"].startswith("2026-11-02")

    # 4. Context coexistence via opt-in parse_nl
    p_alpha = api_client.post(
        "/ingest",
        json={
            "content": "Edge Worker uses Python 3.10 for project Alpha.",
            "source_id": "ci_cd",
            "source_type": "verified_system",
            "parse_nl": True,
            "caller_role": "admin",
        },
    )
    p_beta = api_client.post(
        "/ingest",
        json={
            "content": "Edge Worker uses Python 3.12 for project Beta.",
            "source_id": "ci_cd",
            "source_type": "verified_system",
            "parse_nl": True,
            "caller_role": "admin",
        },
    )
    assert p_alpha.json()["primary_node"]["context_scope"] == {"project": "alpha"}
    assert p_beta.json()["action"] == "coexist"

    # 5. Opt-in query: clarification_needed on ungrounded relative query
    q_clar = api_client.post(
        "/query",
        json={
            "question": "What Python version did Core API use last month?",
            "caller_role": "compliance_auditor",
            "auto_parse_nl": True,
        },
    )
    assert q_clar.status_code == 200
    assert q_clar.json()["clarification_needed"] is not None
    assert q_clar.json()["selected_memories"] == []

    # 6. Opt-in query: historical_mode + RBAC for auditor vs support_agent
    q_hist_aud = api_client.post(
        "/query",
        json={
            "question": "What Python version did Core API previously use?",
            "caller_role": "compliance_auditor",
            "auto_parse_nl": True,
        },
    )
    assert q_hist_aud.status_code == 200
    aud_body = q_hist_aud.json()
    assert {m["node"]["value"] for m in aud_body["selected_memories"]} == {"3.10", "3.11"}
    assert "HISTORICAL memory record(s)" in aud_body["answer"]
    assert any("Current Active Exists" in w for w in aud_body["warnings"])

    q_hist_agent = api_client.post(
        "/query",
        json={
            "question": "What Python version did Core API previously use?",
            "caller_role": "support_agent",
            "auto_parse_nl": True,
        },
    )
    assert q_hist_agent.status_code == 200
    agent_body = q_hist_agent.json()
    assert [m["node"]["value"] for m in agent_body["selected_memories"]] == ["3.10"]
    assert "3.11" not in agent_body["answer"] and "3.12" not in agent_body["answer"]
    assert "Current Active Exists" not in " ".join(agent_body["warnings"])

    # 7. Opt-in context query isolates project Alpha from project Beta
    q_alpha = api_client.post(
        "/query",
        json={
            "question": "What Python version does Edge Worker use for project Alpha?",
            "auto_parse_nl": True,
        },
    )
    assert q_alpha.status_code == 200
    alpha_body = q_alpha.json()
    assert alpha_body["selected_memories"][0]["node"]["entity"] == "edge_worker"
    assert alpha_body["selected_memories"][0]["node"]["value"] == "3.10"
    assert "3.12" not in [m["node"]["value"] for m in alpha_body["selected_memories"]]
    assert any(
        e["reason"] == "context_mismatch" and "3.12" in e["summary"]
        for e in alpha_body["excluded_memories"]
    )
    assert alpha_body["inferred_context_filter"] == {"project": "alpha"}
