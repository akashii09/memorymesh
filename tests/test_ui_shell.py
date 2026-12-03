"""Regression tests for Task 5: Unified Six-View AI Memory Intelligence UI Shell."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app


def _make_client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "ui_shell_test.db"
    return TestClient(create_app(db_path=str(db_file)))


def test_dashboard_six_view_structure_and_no_external_cdns(tmp_path: Path):
    """GET / serves all six views, nav buttons, Overview hero, and zero CDN links."""
    client = _make_client(tmp_path)
    res = client.get("/")
    assert res.status_code == 200
    html = res.text

    for vid in ["overview", "explorer", "retrieval", "conflicts", "access", "benchmarks"]:
        assert f'id="view-{vid}"' in html
        assert f'id="nav-{vid}"' in html

    assert "Run Live Demo" in html
    assert 'id="overviewDemoBtn"' in html
    assert 'id="overviewRecentActivity"' in html
    assert 'id="ingestRoleHint"' in html
    assert 'id="rbacMatrixWrap"' in html
    assert 'id="auditActionFilter"' in html
    assert 'id="auditSearchInput"' in html
    assert 'id="benchProvenanceWrap"' in html
    assert 'id="benchUnsupportedWrap"' in html

    # No external CDN scripts or stylesheets
    assert not re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)


def test_ui_shell_views_presets_probes_audit_and_benchmarks(tmp_path: Path):
    """Verify switchView, hash navigation, retrieval bars, audit filters, RBAC matrix/probes, and real benchmarks."""
    client = _make_client(tmp_path)
    bench_res = client.get("/benchmarks/report")
    assert bench_res.status_code == 200
    real_report = bench_res.json()

    html = Path("api/static/index.html").read_text(encoding="utf-8")
    m = re.search(r"<script>([\s\S]*)</script>", html)
    assert m is not None
    js_code = m.group(1)

    node_script = r"""
const assert = require("assert");
const vm = require("vm");

const REAL_REPORT = __REAL_REPORT__;

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add: (...cls) => cls.forEach((c) => set.add(c)),
    remove: (...cls) => cls.forEach((c) => set.delete(c)),
    contains: (c) => set.has(c),
  };
}

function makeEl(id, value = "", initialClasses = []) {
  return {
    id,
    value,
    checked: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    style: { display: "" },
    attrs: {},
    classList: makeClassList(initialClasses),
    listeners: {},
    addEventListener(ev, fn) {
      this.listeners[ev] = this.listeners[ev] || [];
      this.listeners[ev].push(fn);
    },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] ?? null; },
  };
}

const elements = {
  globalRole: makeEl("globalRole", "admin"),
  "view-overview": makeEl("view-overview", "", ["view-panel"]),
  "view-explorer": makeEl("view-explorer", "", ["view-panel", "hidden"]),
  "view-retrieval": makeEl("view-retrieval", "", ["view-panel", "hidden"]),
  "view-conflicts": makeEl("view-conflicts", "", ["view-panel", "hidden"]),
  "view-access": makeEl("view-access", "", ["view-panel", "hidden"]),
  "view-benchmarks": makeEl("view-benchmarks", "", ["view-panel", "hidden"]),
  "nav-overview": makeEl("nav-overview", "", ["nav-item", "active"]),
  "nav-explorer": makeEl("nav-explorer", "", ["nav-item"]),
  "nav-retrieval": makeEl("nav-retrieval", "", ["nav-item"]),
  "nav-conflicts": makeEl("nav-conflicts", "", ["nav-item"]),
  "nav-access": makeEl("nav-access", "", ["nav-item"]),
  "nav-benchmarks": makeEl("nav-benchmarks", "", ["nav-item"]),
  ingContent: makeEl("ingContent", "Gateway uses Python 3.10."),
  ingSourceId: makeEl("ingSourceId", "ci_bot"),
  ingSourceType: makeEl("ingSourceType", "verified_system"),
  ingRoles: makeEl("ingRoles", "all"),
  ingScope: makeEl("ingScope", ""),
  ingDeps: makeEl("ingDeps", ""),
  ingFlags: makeEl("ingFlags", "verified"),
  ingParseNl: makeEl("ingParseNl", ""),
  ingRefTime: makeEl("ingRefTime", ""),
  qText: makeEl("qText", "What Python version does Payment Gateway use?"),
  qScope: makeEl("qScope", ""),
  qAsOf: makeEl("qAsOf", ""),
  qK: makeEl("qK", "5"),
  qAutoParseNl: makeEl("qAutoParseNl", ""),
  qRefTime: makeEl("qRefTime", ""),
  auditActionFilter: makeEl("auditActionFilter", "all"),
  auditSearchInput: makeEl("auditSearchInput", ""),
};

const hashListeners = [];
const mockWindow = {
  location: { hash: "#retrieval" },
  addEventListener: (ev, fn) => {
    if (ev === "hashchange") hashListeners.push(fn);
  },
};

const jsonResp = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
});

let ingestCount = 0;

async function fakeFetch(url, opts = {}) {
  if (url === "/health") {
    return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
  }
  if (url.startsWith("/stats")) {
    return jsonResp(200, {
      caller_role: elements.globalRole.value,
      total_memories: 4,
      active_memories: 2,
      historical_memories: 1,
      contested_memories: 1,
      needs_review_memories: 0,
      rejected_memories: 0,
      average_confidence: 0.91,
      duplicate_memories_eliminated: 1,
      status_breakdown: { active: 2, historical: 1, contested: 1, needs_review: 0, rejected: 0 },
    });
  }
  if (url.startsWith("/conflicts")) {
    return jsonResp(200, { caller_role: elements.globalRole.value, count: 0, conflicts: [] });
  }
  if (url.startsWith("/graph")) {
    return jsonResp(200, {
      caller_role: elements.globalRole.value,
      nodes: [
        {
          id: "mem_g1",
          content: "Gateway uses Python 3.12.",
          entity: "gateway",
          attribute: "python_version",
          value: "3.12",
          status: "active",
          confidence: 0.99,
          corroboration_count: 1,
          context_scope: {},
          allowed_roles: ["all"],
          valid_from: "2026-10-10T00:00:00Z",
          provenance: { source_id: "ci", source_type: "verified_system", verified: true },
        },
      ],
      edges: [],
      stats: { total_nodes: 1, total_edges: 0 },
    });
  }
  if (url.startsWith("/audit")) {
    return jsonResp(200, {
      caller_role: elements.globalRole.value,
      count: 3,
      entries: [
        { timestamp: "2026-10-10T01:00:00Z", action: "INGEST", node_id: "mem_1", detail: "Ingested Python 3.12" },
        { timestamp: "2026-10-10T02:00:00Z", action: "RBAC_BLOCKED", node_id: "mem_sec", detail: "Denied support_agent" },
        { timestamp: "2026-10-10T03:00:00Z", action: "CONFLICT_RESOLVED", node_id: "mem_win", detail: "Resolved freeze dispute" },
      ],
    });
  }
  if (url === "/benchmarks/report") {
    return jsonResp(200, REAL_REPORT);
  }
  if (url === "/ingest") {
    const body = JSON.parse(opts.body || "{}");
    if (body.caller_role !== "admin" && body.source_type === "verified_system") {
      return jsonResp(403, { detail: "Caller role cannot assign verified_system provenance." });
    }
    ingestCount += 1;
    return jsonResp(200, {
      action: "add_new",
      primary_node: {
        id: `mem_new_${ingestCount}`,
        entity: "payment_gateway",
        attribute: "python_version",
        value: "3.12",
        status: "active",
        confidence: 0.99,
        allowed_roles: body.allowed_roles || ["all"],
      },
      affected_node_ids: [],
      notes: ["Ingested cleanly into graph"],
    });
  }
  if (url === "/query") {
    return jsonResp(200, {
      answer: "Payment Gateway uses Python 3.12.",
      latency_ms: 2.4,
      warnings: [],
      selected_memories: [
        {
          node: {
            id: "mem_312",
            content: "Payment Gateway migrated to Python 3.12.",
            status: "active",
            confidence: 0.99,
            provenance: { source_type: "verified_system", source_id: "ci_webhook" },
          },
          text_score: 0.92,
          context_bonus: 0.50,
          recency_score: 0.98,
          final_score: 0.85,
        },
      ],
      excluded_memories: [
        {
          node_id: "mem_sec",
          summary: "[RESTRICTED]",
          reason: "rbac_denied",
          detail: "Caller role lacks permission for compliance_auditor claim.",
        },
        {
          node_id: "mem_310",
          summary: "Payment Gateway uses Python 3.10.",
          reason: "historical_superseded",
          detail: "Superseded by ci_webhook claim.",
        },
      ],
    });
  }
  return jsonResp(200, {});
}

const ctx = vm.createContext({
  window: mockWindow,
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
  Math,
  Promise,
  Error,
  setTimeout,
});
vm.runInContext(process.argv[1], ctx);

(async () => {
  await new Promise((r) => setTimeout(r, 30));

  // 1. Initial hash #retrieval honored cleanly
  assert.strictEqual(elements["view-retrieval"].classList.contains("hidden"), false);
  assert.strictEqual(elements["view-overview"].classList.contains("hidden"), true);
  assert.strictEqual(elements["nav-retrieval"].classList.contains("active"), true);

  // 2. hashchange event switches view safely
  mockWindow.location.hash = "#access";
  hashListeners.forEach((fn) => fn());
  assert.strictEqual(elements["view-access"].classList.contains("hidden"), false);
  assert.strictEqual(elements["nav-access"].classList.contains("active"), true);

  // 3. Cycle through all 6 views via switchView()
  for (const vid of ["overview", "explorer", "retrieval", "conflicts", "access", "benchmarks"]) {
    ctx.switchView(vid);
    assert.strictEqual(mockWindow.location.hash, `#${vid}`);
    assert.strictEqual(elements[`view-${vid}`].classList.contains("hidden"), false);
    assert.strictEqual(elements[`nav-${vid}`].classList.contains("active"), true);
    if (vid === "explorer") {
      assert.ok(elements.graphSvg.innerHTML.includes('data-node-id="mem_g1"'));
    }
  }

  // 4. Smart Retrieval visualization: presets, 4-bar scores, exclusion badges
  ctx.applyQueryPreset("freeze");
  assert.ok(elements.qText.value.includes("Account 9901"));
  await ctx.submitQuery();
  assert.ok(elements.queryAnswer.innerHTML.includes("Payment Gateway uses Python 3.12."));
  assert.ok(elements.querySelected.innerHTML.includes("Text 55%"));
  assert.ok(elements.querySelected.innerHTML.includes("Scope 20%"));
  assert.ok(elements.querySelected.innerHTML.includes("Trust 15%"));
  assert.ok(elements.querySelected.innerHTML.includes("Fresh 10%"));
  assert.ok(elements.queryExcluded.innerHTML.includes("RBAC Denied"));
  assert.ok(elements.queryExcluded.innerHTML.includes("Historical / Superseded"));

  // 5. Ingestion UX: role guidance, presets, human-readable decision + collapsible raw JSON
  elements.globalRole.value = "support_agent";
  ctx.renderIngestRoleGuidance();
  assert.ok(elements.ingestRoleHint.textContent.includes("support_agent"));
  ctx.applyIngestPreset("runtime_upgrade");
  assert.strictEqual(elements.ingSourceType.value, "chat_claim");
  elements.globalRole.value = "admin";
  ctx.applyIngestPreset("runtime_upgrade");
  assert.strictEqual(elements.ingSourceType.value, "verified_system");
  await ctx.submitIngest();
  assert.ok(elements.ingestOutput.innerHTML.includes("decision-card"));
  assert.ok(elements.ingestOutput.innerHTML.includes("Raw JSON Response"));
  assert.ok(elements.ingestOutput.innerHTML.includes("mem_new_1"));

  // 6. Overview Recent Activity & Access Control matrix / filters / probes
  assert.ok(elements.overviewRecentActivity.innerHTML.includes("CONFLICT_RESOLVED"));
  assert.ok(elements.rbacMatrixWrap.innerHTML.includes("security_admin"));
  assert.ok(elements.rbacMatrixWrap.innerHTML.includes("compliance_auditor"));

  elements.auditActionFilter.value = "RBAC_BLOCKED";
  ctx.renderAuditTable();
  assert.ok(elements.auditTable.innerHTML.includes("Denied support_agent"));
  assert.ok(!elements.auditTable.innerHTML.includes("Ingested Python 3.12"));

  // Non-destructive write probe: admin skips POST /ingest, support_agent hits 403 block
  const countBeforeProbe = ingestCount;
  elements.globalRole.value = "admin";
  await ctx.runRbacPrivWriteProbe();
  assert.strictEqual(ingestCount, countBeforeProbe);
  assert.ok(elements.rbacProbeOutput.textContent.includes("Non-destructive check skipped"));

  elements.globalRole.value = "support_agent";
  await ctx.runRbacPrivWriteProbe();
  assert.strictEqual(ingestCount, countBeforeProbe);
  assert.ok(elements.rbacProbeOutput.textContent.includes("Privilege Escalation Guard Verified"));

  // 7. Benchmark Lab uses real report data cleanly across Structured and Raw-NL
  assert.ok(elements.benchTransparency.innerHTML.includes("Algorithm Transparency Notes"));
  assert.ok(elements.benchCategoryWrap.innerHTML.includes("Per-Category Accuracy@k"));
  assert.ok(elements.benchOutcomeWrap.innerHTML.includes("Conflict"));
  assert.ok(elements.benchProvenanceWrap.innerHTML.includes("NOT_SUPPORTED"));
  assert.ok(elements.benchUnsupportedWrap.innerHTML.includes("0 <code>NOT_SUPPORTED</code> exclusions"));

  ctx.selectTrack("raw_nl");
  assert.strictEqual(elements.benchTrackBtnRawNl.classList.contains("tab-active"), true);
  assert.ok(elements.benchNotes.textContent.includes("86 evaluated, 14 NOT_SUPPORTED"));
  assert.ok(elements.benchUnsupportedWrap.innerHTML.includes("14 NOT_SUPPORTED Scenarios"));
})();
""".replace("__REAL_REPORT__", json.dumps(real_report))

    proc = subprocess.run(
        ["node", "-e", node_script, js_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node VM check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
