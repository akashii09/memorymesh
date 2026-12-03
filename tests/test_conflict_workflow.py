"""Phase 4 tests for Task 2: Conflict listing, RBAC filtering, resolution lifecycle, and guided demo."""

from datetime import datetime, timezone
import re
import shutil
import subprocess

from fastapi.testclient import TestClient
import pytest

from api.app import create_app


@pytest.fixture
def api_client(tmp_path):
    """Isolated FastAPI TestClient with authorized and non-resolver reviewers."""
    db_file = tmp_path / "conflict_workflow.db"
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


def test_conflict_grouping_and_metadata_fields(api_client: TestClient):
    """GET /conflicts groups competing CONTESTED claims by (entity, attribute, scope) with full metadata."""
    t1 = "2026-11-01T09:00:00Z"
    t2 = "2026-11-05T09:00:00Z"

    # Group 1: prod scope conflict
    r1 = api_client.post(
        "/ingest",
        json={
            "content": "Billing API's timeout is 5s in prod.",
            "entity": "billing_api",
            "attribute": "timeout",
            "value": "5s",
            "context_scope": {"env": "prod"},
            "source_id": "runbook_a",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "valid_from": t1,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]
    r2 = api_client.post(
        "/ingest",
        json={
            "content": "Billing API's timeout is 15s in prod.",
            "entity": "billing_api",
            "attribute": "timeout",
            "value": "15s",
            "context_scope": {"env": "prod"},
            "source_id": "runbook_b",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "valid_from": t2,
            "caller_role": "devops_lead",
        },
    ).json()["primary_node"]["id"]

    # Non-conflicting staging scope should COEXIST, never join Group 1
    api_client.post(
        "/ingest",
        json={
            "content": "Billing API's timeout is 30s in staging.",
            "entity": "billing_api",
            "attribute": "timeout",
            "value": "30s",
            "context_scope": {"env": "staging"},
            "source_id": "runbook_c",
            "source_type": "documentation",
            "allowed_roles": ["all"],
            "valid_from": t2,
            "caller_role": "devops_lead",
        },
    )

    # Group 2: separate entity conflict
    api_client.post(
        "/ingest",
        json={
            "content": "Cache Service's eviction policy is LRU.",
            "entity": "cache_service",
            "attribute": "eviction_policy",
            "value": "LRU",
            "source_id": "ops_1",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "valid_from": t1,
            "caller_role": "devops_lead",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Cache Service's eviction policy is LFU.",
            "entity": "cache_service",
            "attribute": "eviction_policy",
            "value": "LFU",
            "source_id": "ops_2",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "valid_from": t2,
            "caller_role": "devops_lead",
        },
    )

    resp = api_client.get("/conflicts", params={"caller_role": "compliance_auditor"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2

    g_map = {(g["entity"], g["attribute"]): g for g in body["conflicts"]}
    billing_grp = g_map[("billing_api", "timeout")]
    assert billing_grp["context_scope"] == {"env": "prod"}
    assert billing_grp["claim_count"] == 2
    assert billing_grp["resolvable_by_role"] is True
    assert {c["node_id"] for c in billing_grp["claims"]} == {r1, r2}
    assert {c["value"] for c in billing_grp["claims"]} == {"5s", "15s"}
    for claim in billing_grp["claims"]:
        assert claim["source_type"] == "documentation"
        assert claim["authority_weight"] == pytest.approx(0.75)
        assert claim["confidence"] == pytest.approx(0.75)
        assert claim["status"] == "contested"
        assert claim["allowed_roles"] == ["all"]
        assert claim["valid_from"]
    assert len(billing_grp["edges"]) == 1
    assert billing_grp["edges"][0]["edge_type"] == "CONTRADICTS"

    # Non-resolver roles see public conflicts with resolvable_by_role=False
    sup_view = api_client.get("/conflicts", params={"caller_role": "support_agent"}).json()
    assert sup_view["count"] == 2
    assert all(g["resolvable_by_role"] is False for g in sup_view["conflicts"])


def test_conflicts_rbac_filtering_hides_restricted_and_mixed_conflicts(api_client: TestClient):
    """Restricted and mixed-role conflicts never leak to unauthorized callers."""
    # Public conflict
    api_client.post(
        "/ingest",
        json={
            "content": "Portal's banner is BLUE.",
            "source_id": "u1",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "support_agent",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": "Portal's banner is GREEN.",
            "source_id": "u2",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "support_agent",
        },
    )

    # Restricted compliance_auditor conflict
    secret_a = "HOLD_FRAUD_SECRET_A"
    secret_b = "CLEAR_AUDIT_SECRET_B"
    api_client.post(
        "/ingest",
        json={
            "content": f"Account 9901's freeze status is {secret_a}.",
            "entity": "account_9901",
            "attribute": "freeze_status",
            "value": secret_a,
            "source_id": "aud_a",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": f"Account 9901's freeze status is {secret_b}.",
            "entity": "account_9901",
            "attribute": "freeze_status",
            "value": secret_b,
            "source_id": "aud_b",
            "source_type": "authenticated_user",
            "allowed_roles": ["compliance_auditor"],
            "caller_role": "compliance_auditor",
        },
    )

    # Mixed-role conflict (["all"] + ["security_admin"])
    sec_secret = "MIXED_SEC_BREACH_TOKEN"
    api_client.post(
        "/ingest",
        json={
            "content": "Firewall 7's mode is PERMISSIVE.",
            "entity": "firewall_7",
            "attribute": "mode",
            "value": "PERMISSIVE",
            "source_id": "adm_1",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    )
    api_client.post(
        "/ingest",
        json={
            "content": f"Firewall 7's mode is {sec_secret}.",
            "entity": "firewall_7",
            "attribute": "mode",
            "value": sec_secret,
            "source_id": "adm_2",
            "source_type": "chat_claim",
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    )

    # support_agent and devops_lead see ONLY the 1 public conflict
    for low_role in ("all", "support_agent", "devops_lead"):
        res = api_client.get("/conflicts", params={"caller_role": low_role})
        assert res.status_code == 200
        body = res.json()
        assert body["count"] == 1
        assert body["conflicts"][0]["entity"] == "portal"
        assert secret_a not in res.text
        assert secret_b not in res.text
        assert sec_secret not in res.text
        assert "account_9901" not in res.text
        assert "firewall_7" not in res.text

    # compliance_auditor sees public + account_9901, NOT mixed firewall_7
    aud_res = api_client.get("/conflicts", params={"caller_role": "compliance_auditor"})
    assert aud_res.status_code == 200
    assert {g["entity"] for g in aud_res.json()["conflicts"]} == {"portal", "account_9901"}
    assert sec_secret not in aud_res.text

    # security_admin sees public + firewall_7 (both sides accessible), NOT account_9901
    sec_res = api_client.get("/conflicts", params={"caller_role": "security_admin"})
    assert sec_res.status_code == 200
    assert {g["entity"] for g in sec_res.json()["conflicts"]} == {"portal", "firewall_7"}
    assert secret_a not in sec_res.text

    # admin sees all 3 conflict groups
    adm_res = api_client.get("/conflicts", params={"caller_role": "admin"})
    assert adm_res.status_code == 200
    assert adm_res.json()["count"] == 3


def test_full_resolution_lifecycle_statuses_retrieval_graph_and_audit(api_client: TestClient):
    """End-to-end conflict detection -> resolve -> ACTIVE/HISTORICAL -> retrieval -> SUPERSEDES -> audit."""
    t1 = "2026-10-01T09:00:00Z"
    t2 = "2026-10-15T09:00:00Z"

    old_res = api_client.post(
        "/ingest",
        json={
            "content": "Checkout Service's retry policy is 3 retries.",
            "entity": "checkout_service",
            "attribute": "retry_policy",
            "value": "3 retries",
            "source_id": "ops_old",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "valid_from": t1,
            "caller_role": "devops_lead",
        },
    )
    new_res = api_client.post(
        "/ingest",
        json={
            "content": "Checkout Service's retry policy is 5 exponential retries.",
            "entity": "checkout_service",
            "attribute": "retry_policy",
            "value": "5 exponential retries",
            "source_id": "ops_new",
            "source_type": "authenticated_user",
            "allowed_roles": ["all"],
            "valid_from": t2,
            "caller_role": "devops_lead",
        },
    )
    old_id = old_res.json()["primary_node"]["id"]
    new_id = new_res.json()["primary_node"]["id"]
    assert new_res.json()["action"] == "contest"

    # Unauthorized resolve attempts (non-resolver role & unknown reviewer) fail 403
    assert api_client.post("/resolve", json={"winner_node_id": new_id, "reviewer_id": "support_1"}).status_code == 403
    assert api_client.post("/resolve", json={"winner_node_id": new_id, "reviewer_id": "devops_1"}).status_code == 403
    assert api_client.post("/resolve", json={"winner_node_id": new_id, "reviewer_id": "sec_1"}).status_code == 403
    assert api_client.post("/resolve", json={"winner_node_id": new_id, "reviewer_id": "stranger"}).status_code == 403

    # Authorized resolution
    resolved = api_client.post(
        "/resolve",
        json={"winner_node_id": new_id, "reviewer_id": "auditor_1"},
    )
    assert resolved.status_code == 200
    r_body = resolved.json()
    assert r_body["status"] == "resolved"
    assert r_body["winner_node"]["id"] == new_id
    assert r_body["winner_node"]["status"] == "active"
    assert [l["id"] for l in r_body["loser_nodes"]] == [old_id]
    assert r_body["loser_nodes"][0]["status"] == "historical"
    assert r_body["loser_nodes"][0]["valid_to"] is not None
    assert len(r_body["edges_created"]) == 1
    assert r_body["edges_created"][0]["edge_type"] == "SUPERSEDES"
    assert r_body["edges_created"][0]["source_node_id"] == new_id
    assert r_body["edges_created"][0]["target_node_id"] == old_id
    assert "5 exponential retries" in r_body["explanation"]
    assert "HISTORICAL" in r_body["explanation"]

    # Conflict queue is now empty
    assert api_client.get("/conflicts", params={"caller_role": "all"}).json()["count"] == 0

    # Graph reflects ACTIVE winner, HISTORICAL loser, and SUPERSEDES edge
    g = api_client.get("/graph", params={"caller_role": "all"}).json()
    node_map = {n["id"]: n for n in g["nodes"]}
    assert node_map[new_id]["status"] == "active"
    assert node_map[old_id]["status"] == "historical"
    assert any(
        e["edge_type"] == "SUPERSEDES" and e["source_node_id"] == new_id and e["target_node_id"] == old_id
        for e in g["edges"]
    )

    # Retrieval returns ONLY new active value and excludes old as historical_outdated
    q = api_client.post(
        "/query",
        json={"question": "What is Checkout Service's retry policy?", "caller_role": "all"},
    ).json()
    assert [m["node"]["id"] for m in q["selected_memories"]] == [new_id]
    assert q["selected_memories"][0]["node"]["value"] == "5 exponential retries"
    assert any(
        ex["node_id"] == old_id and ex["reason"] == "historical_outdated"
        for ex in q["excluded_memories"]
    )
    assert not any("Conflict Alert" in w for w in q["warnings"])

    # Audit log captures RESOLVE_CONTESTED
    audits = api_client.get("/audit", params={"caller_role": "all", "limit": 20}).json()["entries"]
    assert any(a["action"] == "RESOLVE_CONTESTED" and new_id in a["detail"] and old_id in a["detail"] for a in audits)


def test_resolve_checks_both_winner_and_loser_authorization(api_client: TestClient):
    """Resolution must fail 403 if either winner or loser is inaccessible to the reviewer."""
    # Accessible winner (all) vs inaccessible loser (security_admin)
    pub_id = api_client.post(
        "/ingest",
        json={
            "content": "Proxy 9's mode is STANDARD.",
            "entity": "proxy_9",
            "attribute": "mode",
            "value": "STANDARD",
            "source_id": "s1",
            "source_type": "chat_claim",
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]
    sec_id = api_client.post(
        "/ingest",
        json={
            "content": "Proxy 9's mode is LOCKDOWN_SEC.",
            "entity": "proxy_9",
            "attribute": "mode",
            "value": "LOCKDOWN_SEC",
            "source_id": "s2",
            "source_type": "chat_claim",
            "allowed_roles": ["security_admin"],
            "caller_role": "admin",
        },
    ).json()["primary_node"]["id"]

    # reviewer_1 and auditor_1 cannot see security_admin loser -> 403, zero leaks
    for rev in ("reviewer_1", "auditor_1"):
        deny_pub = api_client.post("/resolve", json={"winner_node_id": pub_id, "reviewer_id": rev})
        assert deny_pub.status_code == 403
        assert "LOCKDOWN_SEC" not in deny_pub.text
        assert sec_id not in deny_pub.text

        deny_sec = api_client.post("/resolve", json={"winner_node_id": sec_id, "reviewer_id": rev})
        assert deny_sec.status_code == 403
        assert "LOCKDOWN_SEC" not in deny_sec.text

    # admin_1 CAN resolve cleanly
    ok = api_client.post("/resolve", json={"winner_node_id": sec_id, "reviewer_id": "admin_1"})
    assert ok.status_code == 200
    assert ok.json()["winner_node"]["status"] == "active"


def test_guided_conflict_demo_repeatability_preserves_existing_data(api_client: TestClient):
    """Running the guided conflict demo repeatedly preserves pre-existing DB data and succeeds cleanly."""
    existing = api_client.post(
        "/ingest",
        json={
            "content": "Existing Service uses Python 3.12.",
            "source_id": "existing_ci",
            "source_type": "verified_system",
            "verified": True,
            "allowed_roles": ["all"],
            "caller_role": "admin",
        },
    )
    assert existing.status_code == 200
    existing_id = existing.json()["primary_node"]["id"]

    for expected_idx in (1, 2):
        # Discover next demo index dynamically (never hardcoded)
        g_adm = api_client.get("/graph", params={"caller_role": "admin"}).json()
        max_idx = 0
        for node in g_adm["nodes"]:
            if node["entity"].startswith("demo_conflict_"):
                max_idx = max(max_idx, int(node["entity"].split("demo_conflict_")[1]))
        run_num = max_idx + 1
        assert run_num == expected_idx

        ent = f"demo_conflict_{run_num}"
        label = f"Demo Conflict {run_num}"

        old_ing = api_client.post(
            "/ingest",
            json={
                "content": f"{label}'s failover region is us-east-1.",
                "entity": ent,
                "attribute": "failover_region",
                "value": "us-east-1",
                "source_id": "demo_runbook_old",
                "source_type": "authenticated_user",
                "allowed_roles": ["all"],
                "valid_from": "2026-11-01T09:00:00Z",
                "caller_role": "compliance_auditor",
            },
        ).json()
        old_id = old_ing["primary_node"]["id"]

        new_ing = api_client.post(
            "/ingest",
            json={
                "content": f"{label}'s failover region is eu-west-1.",
                "entity": ent,
                "attribute": "failover_region",
                "value": "eu-west-1",
                "source_id": "demo_ops_new",
                "source_type": "authenticated_user",
                "allowed_roles": ["all"],
                "valid_from": "2026-11-15T09:00:00Z",
                "caller_role": "compliance_auditor",
            },
        ).json()
        new_id = new_ing["primary_node"]["id"]
        assert new_ing["action"] == "contest"

        conflicts = api_client.get("/conflicts", params={"caller_role": "all"}).json()["conflicts"]
        grp = next(g for g in conflicts if g["entity"] == ent)
        assert {c["node_id"] for c in grp["claims"]} == {old_id, new_id}

        res = api_client.post("/resolve", json={"winner_node_id": new_id, "reviewer_id": "auditor_1"})
        assert res.status_code == 200
        assert res.json()["winner_node"]["status"] == "active"
        assert res.json()["loser_nodes"][0]["id"] == old_id
        assert res.json()["loser_nodes"][0]["status"] == "historical"

        q = api_client.post(
            "/query",
            json={"question": f"What is {label}'s failover region?", "caller_role": "all"},
        ).json()
        selected_ids = [m["node"]["id"] for m in q["selected_memories"]]
        assert selected_ids[0] == new_id
        assert old_id not in selected_ids
        assert any(e["node_id"] == old_id and e["reason"] == "historical_outdated" for e in q["excluded_memories"])

    # Pre-existing user data was never deleted or overwritten
    final_graph = api_client.get("/graph", params={"caller_role": "admin"}).json()
    final_ids = {n["id"] for n in final_graph["nodes"]}
    assert existing_id in final_ids
    assert final_graph["stats"]["total_nodes"] == 5


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js required for JS conflict workflow tests")
def test_dashboard_conflict_ui_and_guided_conflict_demo_js(api_client: TestClient):
    """Verify UI JS auto-selects conflict winner, resolves without manual typing, and runs 8-step demo twice."""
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
  resWinnerId: "",
  resReviewerId: "auditor_1",
  qK: "5",
};
const elements = {};
for (const [k, v] of Object.entries(defaults)) elements[k] = makeEl(k, v);

const nodes = [
  { id: "mem_existing", entity: "existing_svc", attribute: "python_version", value: "3.12", status: "active", confidence: 0.99, allowed_roles: ["all"], valid_from: "2026-10-01T00:00:00Z" },
];
const edges = [];
let seq = 0;

function syncConflicts() {
  const groups = {};
  for (const n of nodes) {
    if (n.status !== "contested") continue;
    const key = `${n.entity}::${n.attribute}`;
    (groups[key] = groups[key] || []).push(n);
  }
  const out = [];
  for (const grp of Object.values(groups)) {
    if (grp.length < 2) continue;
    out.push({
      conflict_key: `${grp[0].entity}::${grp[0].attribute}::{}`,
      entity: grp[0].entity,
      attribute: grp[0].attribute,
      context_scope: {},
      claim_count: grp.length,
      resolvable_by_role: true,
      claims: grp.map((n) => ({
        node_id: n.id,
        content: n.content || n.value,
        value: n.value,
        status: n.status,
        source_id: "src",
        source_type: "authenticated_user",
        authority_weight: 0.85,
        verified: false,
        confidence: n.confidence,
        valid_from: n.valid_from,
        allowed_roles: n.allowed_roles,
      })),
      edges: [],
    });
  }
  return out;
}

const jsonResp = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
});

async function fakeFetch(url, opts = {}) {
  if (url === "/health") return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
  if (url.startsWith("/conflicts")) {
    const conflicts = syncConflicts();
    return jsonResp(200, { caller_role: "all", count: conflicts.length, conflicts });
  }
  if (url.startsWith("/graph")) {
    return jsonResp(200, { nodes, edges, stats: { total_nodes: nodes.length, total_edges: edges.length } });
  }
  if (url.startsWith("/audit")) return jsonResp(200, { count: 0, entries: [] });
  if (url === "/benchmarks/report") return jsonResp(404, { detail: "missing" });
  if (url === "/ingest") {
    const p = JSON.parse(opts.body);
    seq += 1;
    const id = `mem_dyn_${seq}`;
    const existing = nodes.filter((n) => n.entity === p.entity && n.attribute === p.attribute && (n.status === "active" || n.status === "contested"));
    if (existing.length === 0) {
      const node = { id, content: p.content, entity: p.entity, attribute: p.attribute, value: p.value, status: "active", confidence: 0.85, allowed_roles: p.allowed_roles || ["all"], valid_from: p.valid_from || "2026-11-01T00:00:00Z" };
      nodes.push(node);
      return jsonResp(200, { action: "add_new", primary_node: node, affected_nodes: [], edges_created: [], cascade_alerts: [], explanation: "added" });
    }
    existing.forEach((n) => { n.status = "contested"; });
    const node = { id, content: p.content, entity: p.entity, attribute: p.attribute, value: p.value, status: "contested", confidence: 0.85, allowed_roles: p.allowed_roles || ["all"], valid_from: p.valid_from || "2026-11-15T00:00:00Z" };
    nodes.push(node);
    return jsonResp(200, { action: "contest", primary_node: node, affected_nodes: existing, edges_created: [], cascade_alerts: [], explanation: "contested" });
  }
  if (url === "/resolve") {
    const p = JSON.parse(opts.body);
    const w = nodes.find((n) => n.id === p.winner_node_id);
    w.status = "active";
    const losers = nodes.filter((n) => n.id !== w.id && n.entity === w.entity && n.attribute === w.attribute && n.status === "contested");
    losers.forEach((l) => {
      l.status = "historical";
      l.valid_to = "2026-12-01T00:00:00Z";
      edges.push({ id: `edge_${edges.length + 1}`, source_node_id: w.id, target_node_id: l.id, edge_type: "SUPERSEDES", reason: "resolved" });
    });
    return jsonResp(200, {
      status: "resolved",
      winner_node: w,
      loser_nodes: losers,
      edges_created: edges.slice(-losers.length),
      cascade_alerts: [],
      explanation: `Promoted ${w.value} (${w.id}) to ACTIVE and marked ${losers.map((l) => l.id).join(",")} HISTORICAL.`,
    });
  }
  if (url === "/query") {
    const p = JSON.parse(opts.body);
    const active = nodes.filter((n) => n.status === "active" && p.question.includes("Demo Conflict") && n.content && p.question.includes(n.content.split("'")[0]));
    const hist = nodes.filter((n) => n.status === "historical" && n.content && p.question.includes(n.content.split("'")[0]));
    return jsonResp(200, {
      answer: active.map((n) => n.value).join(", "),
      selected_memories: active.map((n) => ({ node: n, final_score: 0.9, text_score: 0.9, context_bonus: 0.5, recency_score: 1.0 })),
      excluded_memories: hist.map((n) => ({ node_id: n.id, summary: n.content, status: "historical", reason: "historical_outdated", detail: "superseded" })),
      warnings: [],
      latency_ms: 0.1,
    });
  }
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

  // Run 1 of Guided Conflict Demo
  await elements.conflictDemoBtn.trigger("click");
  assert.ok(elements.resolveStatus.textContent.includes("Guided conflict demo #1 passed all 8 verification steps."));
  assert.ok(elements.conflictDemoOutput.innerHTML.includes("Step 8"));
  assert.ok(elements.resolveOutput.innerHTML.includes("Decision Explanation:"));

  // Run 2 of Guided Conflict Demo (repeatable without deleting existing node)
  await elements.conflictDemoBtn.trigger("click");
  assert.ok(elements.resolveStatus.textContent.includes("Guided conflict demo #2 passed all 8 verification steps."));
  assert.ok(nodes.some((n) => n.id === "mem_existing"));

  // Seed a new manual conflict and verify loadConflicts() auto-fills resWinnerId and resolveBtn works with zero typing
  await fakeFetch("/ingest", { method: "POST", body: JSON.stringify({ content: "X is A", entity: "x", attribute: "val", value: "A" }) });
  await fakeFetch("/ingest", { method: "POST", body: JSON.stringify({ content: "X is B", entity: "x", attribute: "val", value: "B" }) });
  elements.resWinnerId.value = "";
  await ctx.refreshAll();
  assert.ok(elements.resWinnerId.value.startsWith("mem_dyn_"));
  assert.ok(elements.conflictQueue.innerHTML.includes("Promote as Winner"));
  await elements.resolveBtn.trigger("click");
  assert.strictEqual(elements.resolveStatus.classList.contains("status-ok"), true);
  assert.strictEqual(elements.resWinnerId.value, "");

  console.log("CONFLICT_UI_WORKFLOW_PASSED");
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
    assert proc.returncode == 0, f"Conflict UI JS test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "CONFLICT_UI_WORKFLOW_PASSED" in proc.stdout
