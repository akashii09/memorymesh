"""Tests for Task 4: Interactive Visual Memory Graph (API filters, all 6 edge types, RBAC, and SVG UI)."""

import re
import shutil
import subprocess

from fastapi.testclient import TestClient
import pytest

from api.app import create_app


@pytest.fixture
def api_client(tmp_path):
    """Isolated FastAPI TestClient for visual graph integration tests."""
    db_file = tmp_path / "visual_graph.db"
    app = create_app(db_path=str(db_file), llm_mode="local")
    with TestClient(app) as client:
        yield client


def _seed_all_statuses_and_edges(api_client: TestClient) -> dict[str, str]:
    """Ingest real claims producing all 5 statuses and all 6 EdgeTypes."""
    t1 = "2026-10-01T09:00:00Z"
    t2 = "2026-10-10T09:00:00Z"
    t3 = "2026-10-20T09:00:00Z"

    # 1. Base documentation -> SUPERSEDES (by verified_system) + DEPENDS_ON (child -> NEEDS_REVIEW)
    gw_old = api_client.post(
        "/ingest",
        json={
            "content": "Gateway uses Python 3.10.",
            "entity": "gateway",
            "attribute": "python_version",
            "value": "3.10",
            "source_id": "wiki",
            "source_type": "documentation",
            "valid_from": t1,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]

    sidecar = api_client.post(
        "/ingest",
        json={
            "content": "Sidecar's base is py310.",
            "entity": "sidecar",
            "attribute": "base",
            "value": "py310",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "depends_on_ids": [gw_old],
            "valid_from": t1,
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    gw_new = api_client.post(
        "/ingest",
        json={
            "content": "Gateway migrated to Python 3.12.",
            "entity": "gateway",
            "attribute": "python_version",
            "value": "3.12",
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": t2,
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    # 2. Lower-authority REJECT -> REJECTED + CONTRADICTS
    gw_rumor = api_client.post(
        "/ingest",
        json={
            "content": "Gateway uses Python 2.7.",
            "entity": "gateway",
            "attribute": "python_version",
            "value": "2.7",
            "source_id": "rumor",
            "source_type": "unverified_external",
            "valid_from": t3,
            "caller_role": "all",
        },
    ).json()["primary_node"]["id"]

    # 3. Context COEXISTS_WITH
    gw_staging = api_client.post(
        "/ingest",
        json={
            "content": "Gateway uses Python 3.13 in staging.",
            "entity": "gateway",
            "attribute": "python_version",
            "value": "3.13",
            "context_scope": {"env": "staging"},
            "source_id": "ci",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": t3,
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    # 4. MODIFIES (conservative refinement)
    addr_1 = api_client.post(
        "/ingest",
        json={
            "content": "HQ's address is 100 Main St.",
            "entity": "hq",
            "attribute": "address",
            "value": "100 Main St",
            "source_id": "ops_doc",
            "source_type": "documentation",
            "valid_from": t1,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]
    addr_2 = api_client.post(
        "/ingest",
        json={
            "content": "HQ's address is 100 Main St, Suite 4B.",
            "entity": "hq",
            "attribute": "address",
            "value": "100 Main St, Suite 4B",
            "source_id": "ops_doc",
            "source_type": "documentation",
            "valid_from": t2,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]

    # 5. CORROBORATES (higher-authority confirmation of same value)
    api_client.post(
        "/ingest",
        json={
            "content": "Cache's port is 6379.",
            "entity": "cache",
            "attribute": "port",
            "value": "6379",
            "source_id": "chat_1",
            "source_type": "chat_claim",
            "valid_from": t1,
            "caller_role": "support_agent",
        },
    )
    cache_verified = api_client.post(
        "/ingest",
        json={
            "content": "Cache's port is 6379.",
            "entity": "cache",
            "attribute": "port",
            "value": "6379",
            "source_id": "k8s",
            "source_type": "verified_system",
            "verified": True,
            "valid_from": t2,
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    # 6. CONTESTED equal-authority pair
    c1 = api_client.post(
        "/ingest",
        json={
            "content": "Queue's mode is FIFO.",
            "entity": "queue",
            "attribute": "mode",
            "value": "FIFO",
            "source_id": "dev_a",
            "source_type": "authenticated_user",
            "valid_from": t1,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]
    c2 = api_client.post(
        "/ingest",
        json={
            "content": "Queue's mode is LIFO.",
            "entity": "queue",
            "attribute": "mode",
            "value": "LIFO",
            "source_id": "dev_b",
            "source_type": "authenticated_user",
            "valid_from": t2,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]

    return {
        "gw_old": gw_old,
        "sidecar": sidecar,
        "gw_new": gw_new,
        "gw_rumor": gw_rumor,
        "gw_staging": gw_staging,
        "addr_1": addr_1,
        "addr_2": addr_2,
        "cache_verified": cache_verified,
        "c1": c1,
        "c2": c2,
    }


def test_graph_endpoint_exposes_all_statuses_edge_types_and_filters(api_client: TestClient):
    """GET /graph exposes all 5 statuses, all 6 edge types, and supports status/edge_type/search filters."""
    ids = _seed_all_statuses_and_edges(api_client)

    full = api_client.get("/graph", params={"caller_role": "all"})
    assert full.status_code == 200
    body = full.json()

    statuses = {n["status"] for n in body["nodes"]}
    assert statuses == {"active", "historical", "contested", "needs_review", "rejected"}

    edge_types = {e["edge_type"] for e in body["edges"]}
    assert edge_types == {
        "SUPERSEDES",
        "CONTRADICTS",
        "DEPENDS_ON",
        "CORROBORATES",
        "MODIFIES",
        "COEXISTS_WITH",
    }
    assert body["stats"]["edges_by_type"]["SUPERSEDES"] >= 1
    assert body["stats"]["edges_by_type"]["MODIFIES"] >= 1

    # Filter by status
    only_contested = api_client.get("/graph", params={"caller_role": "all", "status": "contested"}).json()
    assert {n["id"] for n in only_contested["nodes"]} == {ids["c1"], ids["c2"]}
    assert all(e["edge_type"] == "CONTRADICTS" for e in only_contested["edges"])

    # Filter by edge_type
    only_mods = api_client.get("/graph", params={"caller_role": "all", "edge_type": "MODIFIES"}).json()
    assert len(only_mods["edges"]) == 1
    assert only_mods["edges"][0]["source_node_id"] == ids["addr_2"]
    assert only_mods["edges"][0]["target_node_id"] == ids["addr_1"]

    # Filter by search
    hq_only = api_client.get("/graph", params={"caller_role": "all", "search": "Suite 4B"}).json()
    assert [n["id"] for n in hq_only["nodes"]] == [ids["addr_2"]]
    assert hq_only["edges"] == []

    # Invalid filter rejects cleanly with 422
    assert api_client.get("/graph", params={"caller_role": "all", "status": "bogus"}).status_code == 422
    assert api_client.get("/graph", params={"caller_role": "all", "edge_type": "BOGUS"}).status_code == 422


def test_graph_rbac_filtering_with_cross_edges_and_filters(api_client: TestClient):
    """Restricted nodes and cross-role edges never leak in /graph even with search/status/edge_type filters."""
    secret = "TOP_SECRET_VAULT_TOKEN_88"
    priv_id = api_client.post(
        "/ingest",
        json={
            "content": f"Vault 99's token is {secret}.",
            "entity": "vault_99",
            "attribute": "token",
            "value": secret,
            "source_id": "hsm",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    # Public node depending on restricted node (cross-node DEPENDS_ON edge)
    pub_id = api_client.post(
        "/ingest",
        json={
            "content": "Public Monitor tracks check.",
            "entity": "public_monitor",
            "attribute": "status",
            "value": "OK",
            "source_id": "ops",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "depends_on_ids": [priv_id],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    for low_role in ("all", "support_agent", "devops_lead", "security_admin"):
        g = api_client.get("/graph", params={"caller_role": low_role})
        assert g.status_code == 200
        assert secret not in g.text
        assert priv_id not in g.text
        assert [n["id"] for n in g.json()["nodes"]] == [pub_id]
        assert g.json()["edges"] == []

        # Searching directly for the secret token reveals nothing
        g_search = api_client.get("/graph", params={"caller_role": low_role, "search": secret})
        assert g_search.json()["nodes"] == []
        assert g_search.json()["edges"] == []

    # Authorized compliance_auditor sees both nodes and the DEPENDS_ON edge
    g_aud = api_client.get("/graph", params={"caller_role": "compliance_auditor"}).json()
    assert {n["id"] for n in g_aud["nodes"]} == {pub_id, priv_id}
    assert len(g_aud["edges"]) == 1
    assert g_aud["edges"][0]["edge_type"] == "DEPENDS_ON"


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for Interactive Graph JS tests")
def test_interactive_visual_graph_ui_rendering_filters_inspector_and_rbac_js(api_client: TestClient):
    """Execute dashboard JS in Node VM to verify SVG graph rendering, filters, search, zoom/fit, inspector, and RBAC."""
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
  const attrs = {};
  return {
    id,
    value: initialValue,
    checked: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    style: {},
    attrs,
    setAttribute: (k, v) => { attrs[k] = v; },
    getAttribute: (k) => attrs[k],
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
  globalRole: makeEl("globalRole", "compliance_auditor"),
  resWinnerId: makeEl("resWinnerId", ""),
  resReviewerId: makeEl("resReviewerId", "auditor_1"),
  qK: makeEl("qK", "5"),
  graphSearch: makeEl("graphSearch", ""),
};

const allNodes = [
  { id: "n_act", content: "Gateway uses Python 3.12.", entity: "gateway", attribute: "python_version", value: "3.12", status: "active", confidence: 0.99, corroboration_count: 2, context_scope: { env: "prod" }, allowed_roles: ["all"], valid_from: "2026-10-10T09:00:00Z", provenance: { source_id: "ci", source_type: "verified_system", verified: true }, decision_reason: "Superseded 3.10" },
  { id: "n_hist", content: "Gateway uses Python 3.10.", entity: "gateway", attribute: "python_version", value: "3.10", status: "historical", confidence: 0.75, corroboration_count: 1, context_scope: { env: "prod" }, allowed_roles: ["all"], valid_from: "2026-10-01T09:00:00Z", valid_to: "2026-10-10T09:00:00Z", provenance: { source_id: "wiki", source_type: "documentation", verified: false }, decision_reason: "Superseded" },
  { id: "n_rev", content: "Sidecar base py310.", entity: "sidecar", attribute: "base", value: "py310", status: "needs_review", confidence: 0.99, corroboration_count: 1, context_scope: {}, allowed_roles: ["all"], valid_from: "2026-10-01T09:00:00Z", provenance: { source_id: "ci", source_type: "verified_system", verified: true }, decision_reason: "Upstream changed" },
  { id: "n_rej", content: "Gateway uses Python 2.7.", entity: "gateway", attribute: "python_version", value: "2.7", status: "rejected", confidence: 0.25, corroboration_count: 1, context_scope: { env: "prod" }, allowed_roles: ["all"], valid_from: "2026-10-12T09:00:00Z", provenance: { source_id: "rumor", source_type: "unverified_external", verified: false }, decision_reason: "Lower authority" },
  { id: "n_con1", content: "Account 9901 is SECRET_HOLD.", entity: "account_9901", attribute: "freeze", value: "SECRET_HOLD", status: "contested", confidence: 0.85, corroboration_count: 1, context_scope: {}, allowed_roles: ["compliance_auditor"], valid_from: "2026-10-15T09:00:00Z", provenance: { source_id: "aud_a", source_type: "authenticated_user", verified: false }, decision_reason: "Contested" },
  { id: "n_con2", content: "Account 9901 is SECRET_CLEAR.", entity: "account_9901", attribute: "freeze", value: "SECRET_CLEAR", status: "contested", confidence: 0.85, corroboration_count: 1, context_scope: {}, allowed_roles: ["compliance_auditor"], valid_from: "2026-10-16T09:00:00Z", provenance: { source_id: "aud_b", source_type: "authenticated_user", verified: false }, decision_reason: "Contested" },
];
const allEdges = [
  { id: "e1", source_node_id: "n_act", target_node_id: "n_hist", edge_type: "SUPERSEDES", reason: "Upgraded" },
  { id: "e2", source_node_id: "n_rev", target_node_id: "n_hist", edge_type: "DEPENDS_ON", reason: "Depends on runtime" },
  { id: "e3", source_node_id: "n_rej", target_node_id: "n_act", edge_type: "CONTRADICTS", reason: "Rejected" },
  { id: "e4", source_node_id: "n_con2", target_node_id: "n_con1", edge_type: "CONTRADICTS", reason: "Equal conflict" },
  { id: "e5", source_node_id: "n_act", target_node_id: "n_hist", edge_type: "CORROBORATES", reason: "Confirmed" },
  { id: "e6", source_node_id: "n_act", target_node_id: "n_hist", edge_type: "MODIFIES", reason: "Refined" },
  { id: "e7", source_node_id: "n_rev", target_node_id: "n_act", edge_type: "COEXISTS_WITH", reason: "Coexists" },
];

const jsonResp = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
});

async function fakeFetch(url) {
  if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
  if (url.startsWith("/stats")) return jsonResp(200, { total_memories: 0 });
  if (url.startsWith("/conflicts")) return jsonResp(200, { caller_role: elements.globalRole.value, count: 0, conflicts: [] });
  if (url.startsWith("/graph")) {
    const role = elements.globalRole.value;
    const nodes = allNodes.filter((n) => n.allowed_roles.includes("all") || n.allowed_roles.includes(role) || role === "admin");
    const ids = new Set(nodes.map((n) => n.id));
    const edges = allEdges.filter((e) => ids.has(e.source_node_id) && ids.has(e.target_node_id));
    return jsonResp(200, { caller_role: role, nodes, edges, stats: { total_nodes: nodes.length, total_edges: edges.length } });
  }
  if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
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

  // 1. All 5 statuses and all 6 edge types rendered in SVG
  const svgHtml = elements.graphSvg.innerHTML;
  for (const nid of ["n_act", "n_hist", "n_rev", "n_rej", "n_con1", "n_con2"]) {
    assert.ok(svgHtml.includes(`data-node-id="${nid}"`), `Missing node ${nid}`);
  }
  for (const et of ["SUPERSEDES", "CONTRADICTS", "DEPENDS_ON", "CORROBORATES", "MODIFIES", "COEXISTS_WITH"]) {
    assert.ok(svgHtml.includes(`data-edge-type="${et}"`), `Missing edge type ${et}`);
  }

  // 2. Selecting a restricted contested node populates full inspector details
  ctx.selectGraphNode("n_con1");
  const insp = elements.graphInspector.innerHTML;
  assert.ok(insp.includes("SECRET_HOLD"));
  assert.ok(insp.includes("account_9901"));
  assert.ok(insp.includes("freeze"));
  assert.ok(insp.includes("0.85"));
  assert.ok(insp.includes("authenticated_user"));
  assert.ok(insp.includes("2026-10-15T09:00:00Z"));
  assert.ok(insp.includes("Select as Conflict Winner"));

  // 3. Status & relationship filters + search work accurately
  ctx.toggleGraphStatus("rejected");
  assert.strictEqual(elements.graphSvg.innerHTML.includes('data-node-id="n_rej"'), false);
  ctx.toggleGraphEdge("MODIFIES");
  assert.strictEqual(elements.graphSvg.innerHTML.includes('data-edge-type="MODIFIES"'), false);

  elements.graphSearch.value = "Sidecar";
  await elements.graphSearch.trigger("input");
  assert.ok(elements.graphSvg.innerHTML.includes('data-node-id="n_rev"'));
  assert.strictEqual(elements.graphSvg.innerHTML.includes('data-node-id="n_act"'), false);

  // 4. Reset, Zoom, and Fit-to-Screen update SVG viewBox cleanly
  ctx.resetGraphFiltersAndLayout();
  const vbReset = elements.graphSvg.attrs.viewBox;
  ctx.zoomGraph(0.8);
  assert.notStrictEqual(elements.graphSvg.attrs.viewBox, vbReset);
  ctx.fitGraphToScreen();
  assert.ok(typeof elements.graphSvg.attrs.viewBox === "string" && elements.graphSvg.attrs.viewBox.split(" ").length === 4);

  // 5. RBAC role switch hides restricted nodes/edges and clears restricted inspector selection
  ctx.selectGraphNode("n_con1");
  assert.ok(elements.graphInspector.innerHTML.includes("SECRET_HOLD"));
  elements.globalRole.value = "support_agent";
  await elements.globalRole.trigger("change");
  assert.strictEqual(elements.graphSvg.innerHTML.includes("SECRET_HOLD"), false);
  assert.strictEqual(elements.graphSvg.innerHTML.includes("n_con1"), false);
  assert.strictEqual(elements.graphInspector.innerHTML.includes("SECRET_HOLD"), false);

  console.log("VISUAL_GRAPH_UI_PASSED");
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
    assert proc.returncode == 0, f"Visual Graph UI JS test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "VISUAL_GRAPH_UI_PASSED" in proc.stdout
