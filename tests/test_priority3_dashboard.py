"""Priority 3 regression tests for MemoryMesh dashboard UI polish across all sections."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app


def _make_client(tmp_path: Path) -> TestClient:
    db_file = tmp_path / "priority3_ui.db"
    return TestClient(create_app(db_path=str(db_file)))


def test_dashboard_dark_theme_no_animations_and_new_filter_controls(tmp_path: Path):
    """Verify dark palette, zero CSS transitions on bar fills, graph sizing, and new controls exist."""
    client = _make_client(tmp_path)
    res = client.get("/")
    assert res.status_code == 200
    html = res.text

    # Existing dark palette preserved
    assert "--bg: #0f172a;" in html
    assert "--panel: #1e293b;" in html
    assert "transition: width" not in html

    # Larger readable graph canvas & inspector layout
    assert "height: 540px;" in html
    assert "grid-template-columns: minmax(0, 1fr) 365px;" in html

    # New Overview/Metrics/Benchmark/Audit controls
    assert 'id="healthRoleNote"' in html
    assert 'id="auditDateFilter"' in html
    assert 'id="auditNodeIdFilter"' in html
    assert 'id="auditClearFiltersBtn"' in html
    assert 'value="RESOLVE_CONTESTED"' in html
    assert 'value="DEDUP_SAME_SOURCE"' in html
    assert 'value="UNAUTHORIZED_INGEST"' in html
    assert 'id="benchTrackCompare"' in html
    assert 'id="benchChartLegend"' in html
    assert 'id="benchFailureNotes"' in html


def test_dashboard_js_graph_metrics_audit_filters_and_benchmark_lab(tmp_path: Path):
    """Exercise graph spacing/fonts, health tooltips/role note, audit filters, and Benchmark Lab in Node VM."""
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
    addEventListener() {},
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return this.attrs[k] ?? null; },
  };
}

const elements = {
  globalRole: makeEl("globalRole", "all"),
  auditActionFilter: makeEl("auditActionFilter", "all"),
  auditDateFilter: makeEl("auditDateFilter", ""),
  auditNodeIdFilter: makeEl("auditNodeIdFilter", ""),
  auditSearchInput: makeEl("auditSearchInput", ""),
};

const jsonResp = (status, body) => ({
  ok: status >= 200 && status < 300,
  status,
  text: async () => JSON.stringify(body),
});

async function fakeFetch(url) {
  if (url === "/health") {
    return jsonResp(200, { status: "ok", llm_provider: "local", db_name: "demo.db", benchmark_report_available: true });
  }
  if (url.startsWith("/stats")) {
    const isAdmin = elements.globalRole.value === "admin";
    return jsonResp(200, {
      caller_role: elements.globalRole.value,
      total_memories: isAdmin ? 5 : 3,
      active_memories: 2,
      historical_memories: 1,
      contested_memories: isAdmin ? 2 : 0,
      rejected_memories: 0,
      needs_review_memories: 0,
      unverified_provenance_memories: 1,
      contested_groups: isAdmin ? 1 : 0,
      average_confidence: 0.88,
      average_active_confidence: 0.92,
      duplicates_eliminated: 1,
      duplicate_breakdown: { same_source_dedups: 1, contest_duplicates_ignored: 0, corroboration_merges: 0 },
      total_edges: 2,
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
          id: "mem_a",
          content: "Gateway Service migrated to Python 3.12.",
          entity: "gateway_service",
          attribute: "python_version",
          value: "3.12",
          status: "active",
          confidence: 0.99,
          corroboration_count: 1,
          context_scope: { env: "prod" },
          allowed_roles: ["all"],
          valid_from: "2026-10-10T00:00:00Z",
          provenance: { source_id: "ci_webhook", source_type: "verified_system", verified: true },
        },
        {
          id: "mem_b",
          content: "Gateway Service uses Python 3.10.",
          entity: "gateway_service",
          attribute: "python_version",
          value: "3.10",
          status: "historical",
          confidence: 0.75,
          corroboration_count: 1,
          context_scope: { env: "prod" },
          allowed_roles: ["all"],
          valid_from: "2026-10-01T00:00:00Z",
          valid_to: "2026-10-10T00:00:00Z",
          provenance: { source_id: "ops_wiki", source_type: "documentation", verified: false },
        },
      ],
      edges: [
        { id: "edge_1", source_node_id: "mem_a", target_node_id: "mem_b", edge_type: "SUPERSEDES", reason: "Upgraded runtime" },
      ],
      stats: { total_nodes: 2, total_edges: 1 },
    });
  }
  if (url.startsWith("/audit")) {
    return jsonResp(200, {
      caller_role: elements.globalRole.value,
      count: 3,
      entries: [
        { timestamp: "2026-10-10T09:00:00+00:00", action: "ADD_NODE", node_id: "mem_a", detail: "Added gateway_service" },
        { timestamp: "2026-10-11T10:00:00+00:00", action: "RESOLVE_CONTESTED", node_id: "mem_b", detail: "Resolved failover region" },
        { timestamp: "2026-10-11T12:00:00+00:00", action: "UNAUTHORIZED_INGEST", node_id: null, detail: "Rejected support_agent" },
      ],
    });
  }
  if (url === "/benchmarks/report") {
    return jsonResp(200, REAL_REPORT);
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
  Math,
  Promise,
  Error,
  setTimeout,
});
vm.runInContext(process.argv[1], ctx);

(async () => {
  await new Promise((r) => setTimeout(r, 30));

  // 1. Graph larger readable fonts & node spacing + inspector update
  const svg = elements.graphSvg.innerHTML;
  assert.ok(svg.includes('font-size="11.5"'));
  assert.ok(svg.includes('font-size="11"'));
  assert.ok(svg.includes('font-size="10"'));
  assert.ok(svg.includes('data-node-id="mem_a"'));
  assert.ok(svg.includes('data-edge-type="SUPERSEDES"'));
  ctx.selectGraphNode("mem_a");
  assert.ok(elements.graphInspector.innerHTML.includes("gateway_service"));
  assert.ok(elements.graphInspector.innerHTML.includes("verified_system"));

  // 2. Metric tooltips/help + role-wise conflict count explanation
  assert.ok(elements.memoryHealthGrid.innerHTML.includes("kpi-help"));
  assert.ok(elements.memoryHealthGrid.innerHTML.includes("title="));
  assert.ok(elements.healthRoleNote.innerHTML.includes("Why counts change by role:"));
  assert.ok(elements.healthRoleNote.innerHTML.includes("<b>0</b> conflicted node(s) across <b>0</b> accessible conflict group(s)"));

  elements.globalRole.value = "admin";
  await ctx.refreshAll();
  assert.ok(elements.healthRoleNote.innerHTML.includes("<b>2</b> conflicted node(s) across <b>1</b> accessible conflict group(s)"));

  // 3. Audit Log filtering by action, date, memory ID, and detail + clear button
  elements.auditDateFilter.value = "2026-10-11";
  ctx.renderAuditTable();
  assert.ok(elements.auditTable.innerHTML.includes("RESOLVE_CONTESTED"));
  assert.ok(elements.auditTable.innerHTML.includes("UNAUTHORIZED_INGEST"));
  assert.ok(!elements.auditTable.innerHTML.includes("ADD_NODE"));

  elements.auditActionFilter.value = "RESOLVE_CONTESTED";
  elements.auditNodeIdFilter.value = "mem_b";
  ctx.renderAuditTable();
  assert.ok(elements.auditTable.innerHTML.includes("Resolved failover region"));
  assert.ok(!elements.auditTable.innerHTML.includes("UNAUTHORIZED_INGEST"));

  ctx.clearAuditFilters();
  assert.strictEqual(elements.auditActionFilter.value, "all");
  assert.strictEqual(elements.auditDateFilter.value, "");
  assert.strictEqual(elements.auditNodeIdFilter.value, "");
  assert.ok(elements.auditCount.textContent.includes("Showing 3 accessible entry(ies)"));

  // 4. Benchmark Lab: dual track comparison, legend, failure analysis, Raw-NL NOT_SUPPORTED open
  assert.ok(elements.benchTrackCompare.innerHTML.includes("Structured Track"));
  assert.ok(elements.benchTrackCompare.innerHTML.includes("Offline Raw-NL Track"));
  assert.ok(elements.benchChartLegend.innerHTML.includes("Metadata-RBAC Naive RAG"));
  assert.ok(elements.benchFailureNotes.innerHTML.includes("Baseline Failure Analysis"));
  assert.ok(elements.benchFailureNotes.innerHTML.includes("23"));
  assert.ok(elements.benchTableWrap.innerHTML.includes("Public Duplicate Rate"));
  assert.ok(elements.benchTableWrap.innerHTML.includes("Answerable Accuracy@k"));

  ctx.selectTrack("raw_nl");
  assert.ok(elements.benchUnsupportedWrap.innerHTML.includes("<details open"));
  assert.ok(elements.benchUnsupportedWrap.innerHTML.includes("STALE-08"));
})();
""".replace("__REAL_REPORT__", json.dumps(real_report))

    proc = subprocess.run(
        ["node", "-e", node_script, js_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node VM check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
