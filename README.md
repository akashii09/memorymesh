# MemoryMesh: Conflict-Aware, Temporal, Provenance-Aware, and Explainable AI Memory

MemoryMesh is a long-term AI memory engine and evaluation suite designed to replace flat append-only vector/text stores with a **transactionally atomic, conflict-aware, temporal, dependency-cascading, and RBAC-enforced knowledge graph** backed by SQLite and NetworkX.

---

## 1. Problem Statement & Overview

Production AI assistants and enterprise agents frequently receive streams of evolving, conflicting, duplicated, unverified, and permission-sensitive facts across multiple channels (CI/CD webhooks, KYC portals, documentation, support chats, and external feeds).

When an agent relies on flat append-only storage, it cannot distinguish current truth from superseded history, trusted system telemetry from unverified rumors, `staging` settings from `prod` settings, or public facts from restricted compliance records.

**MemoryMesh** solves this by treating each memory as a structured, time-bounded, provenance-weighted graph node (`MemoryNode`) connected by typed semantic edges (`MemoryEdge`) and audited in an append-only `audit_log`.

---

## 2. Why Conventional Naive RAG Struggles

Conventional Naive RAG follows a flat `Store → Retrieve → Generate` pipeline over append-only chunks:
1. **Stale & Outdated Knowledge:** Old facts are never closed when newer facts arrive (`valid_to` does not exist), so both `"Python 3.10"` and `"Python 3.12"` stay equally retrievable.
2. **No Conflict Resolution:** A low-authority chat rumor or unverified external tip ranks alongside (or above, if textually closer) a `verified_system` record. Equal-authority contradictions are never quarantined (`CONTESTED`).
3. **Duplicate Pollution:** Repeated claims from the same source bloat storage and fill top-$k$ retrieval slots with redundant chunks.
4. **Context Mixing:** Identical entities in different scopes (`env=staging` vs `env=prod`) collide or pollute cross-environment answers.
5. **No Dependency Tracking:** Updating an upstream configuration never warns downstream facts that depend on it.
6. **Weak/Incomplete Access Control:** Standard Naive RAG leaks restricted tokens verbatim; even chunk-level Metadata-RBAC RAG lacks graph/audit surfaces and conflict/temporal awareness.

---

## 3. MemoryMesh Solution & Key Differentiators

| Capability | Conventional Naive RAG | Metadata-RBAC Naive RAG | **MemoryMesh** |
|---|---|---|---|
| **Storage Model** | Append-only flat chunks | Append-only flat chunks + ACLs | Transactional SQLite + NetworkX graph |
| **Conflict Resolution** | None (`NOT_SUPPORTED`) | None (`NOT_SUPPORTED`) | 7-action engine (`ADD_NEW`, `COEXIST`, `MERGE`, `SUPERSEDE`, `MODIFY`, `REJECT`, `CONTEST`) |
| **Temporal Validity** | None (`valid_from`/`valid_to` ignored) | None | `[valid_from, valid_to)` intervals + point-in-time `as_of` queries |
| **Context Isolation** | None | None | Scoped storage & retrieval (`context_scope` / `context_filter`) |
| **Deduplication** | None (stores every repeat) | None | Same-source `MERGE` (no confidence inflation) + distinct-source corroboration |
| **Dependency Cascades** | None | None | `DEPENDS_ON` graph + BFS `NEEDS_REVIEW` propagation & warnings |
| **RBAC Coverage** | None (100% answer leak in benchmark) | Retrieval chunk filter only (`graph`/`audit` `NOT_SUPPORTED`) | Enforced across retrieval (`[REDACTED]`), graph edges/nodes, audit log, and resolution |
| **Explainability** | Similarity score only | Similarity score only | Per-node `decision_reason`, `ExcludedMemory` audit trace, `warnings`, and `audit_log` |

---

## 4. Architecture & Component Responsibilities

```text
  Raw NL or Structured Claim
              │
              ▼
   ┌─────────────────────┐      Local NLU/Regex (migrations, multi-claim, 86/100 offline)
   │  LLMAdapter         │◄───► Optional Gemini / OpenAI REST fallback
   └──────────┬──────────┘
              │ (entity, attribute, value, context_scope)
              ▼
   ┌─────────────────────┐      Atomic SQLite Transaction
   │  MemoryEngine       │─────► Conflict Resolution + Corroboration
   │                     │       + Chronological Check + BFS Cascade
   └──────────┬──────────┘
              │
              ▼
   ┌─────────────────────┐      memory_nodes, memory_edges, audit_log
   │  MemoryGraphStore   │◄────► RBAC Graph (NetworkX) & Audit Queries
   └──────────┬──────────┘
              │
              ▼
   ┌─────────────────────┐      5 Sequential Gates:
   │  MemoryRetriever    │─────► 1. RBAC ([REDACTED]) 2. Temporal
   └──────────┬──────────┘       3. Reliability 4. Context 5. Bounded Semantic/Entity Score
              │
              ▼
   ┌─────────────────────┐
   │ FastAPI + Dashboard │  GET /health, /graph, /audit, /benchmarks/report
   │ (api/app.py & UI)   │  POST /ingest, /query, /resolve
   └─────────────────────┘
```

* **`memorymesh/models.py`**: Pydantic models (`MemoryNode`, `MemoryEdge`, `SourceProvenance`, `SourceAuthority`, `MemoryStatus`, `EdgeType`, `ResolutionAction`, `IngestionResult`).
* **`memorymesh/config.py`**: `pydantic-settings` configuration loader supporting `MEMORYMESH_LLM_MODE` (`auto`, `local`, `gemini`, `openai`), `GEMINI_MODEL` (default `gemini-2.5-flash`), `OPENAI_MODEL` (default `gpt-4o-mini`), and `MEMORYMESH_DB_PATH`.
* **`memorymesh/store.py`**: Persistent SQLite store (`memory_nodes`, `memory_edges`, `audit_log`) with transaction context management, temporal queries, RBAC-filtered NetworkX export, and RBAC-filtered audit log retrieval.
* **`memorymesh/llm_adapter.py`**: Hybrid offline deterministic extractor/synthesizer (`_extract_locally()`, supporting migration old/new versions, multi-claim statements, and passive lifecycle events) with optional Gemini (priority 1) and OpenAI (priority 2) REST calls.
* **`memorymesh/nl_parser.py`**: Deterministic NL temporal, context-scope, migration (`old_value`/`new_value`), multi-claim (`extract_nl_claims`), and anaphoric-clarification parser.
* **`memorymesh/engine.py`**: Conflict resolution engine, corroboration confidence math, chronological supersession checks, conservative refinement (`MODIFY`), BFS `DEPENDS_ON` cascades (`NEEDS_REVIEW`), and authorized human resolution (`resolve_contested`).
* **`memorymesh/retriever.py`**: 5-gate explainable retriever returning `RetrievalResult` (`answer`, `selected_memories`, `excluded_memories`, `warnings`, `latency_ms`) with bounded concept-to-attribute matching, cautious lifecycle lexical fallbacks, and strict entity isolation.
* **`benchmarks/`**: Independent TF-IDF baselines (`naive_rag.py`), Pydantic dataset schema (`schema.py`), 100-scenario deterministic builder (`dataset.py`, `scenarios_100.json`), independent frozen 36-scenario held-out builder/evaluator (`heldout_dataset.py`, `heldout_36.json`, `heldout_eval.py`), metric aggregator (`metrics.py`), runner (`runner.py`), and generated reports (`benchmarks/reports/`).
* **`api/`**: FastAPI REST service (`api/app.py`) and single-page HTML/JS dashboard (`api/static/index.html`).

---

## 5. Complete Ingestion-to-Query Workflow

1. **Ingestion (`MemoryEngine.ingest`):**
   * If `entity`, `attribute`, `value`, and `context_scope` are already provided, redundant extraction is skipped; otherwise `LLMAdapter.extract_claim()` or deterministic `nl_parser` (`parse_nl=True`) parses raw text into structured claims—extracting migration `old_value`/`new_value` pairs, supporting multi-claim inputs (`extract_nl_claims`), and requesting clarification on ambiguous or anaphoric subjects (e.g., `"The previous deployment..."` without entity context).
   * Confidence is initialized from `provenance.source_type.weight()` (capped at `0.99`).
   * Inside `store.transaction()`, MemoryMesh queries existing `ACTIVE`, `NEEDS_REVIEW`, and `CONTESTED` nodes for `(entity, attribute)`.
   * It resolves the claim (`ADD_NEW`, `COEXIST`, `MERGE`, `MODIFY`, `SUPERSEDE`, `REJECT`, or `CONTEST`), writes nodes/edges/audit entries atomically, and propagates `NEEDS_REVIEW` via BFS if an upstream node changed.
2. **Retrieval (`MemoryRetriever.retrieve`):**
   * Evaluates every stored node through **5 sequential gates**:
     1. **RBAC Gate** (`is_accessible_to(caller_role)`) — runs first so unauthorized content never reaches later gates.
     2. **Temporal Gate** — enforces `valid_from <= as_of < valid_to`.
     3. **Reliability Gate** — excludes `REJECTED` and `CONTESTED` nodes (emitting `CONTESTED` topic alerts only if authorized, context-compatible, and lexically relevant).
     4. **Context Scope Gate** — excludes nodes whose `context_scope` disagrees with `context_filter` on any shared key.
     5. **Bounded Semantic/Lexical Relevance, Strict Entity Isolation & Composite Scoring** — uses normalized keyword overlap (stripping possessive `'s`), bounded concept-to-attribute semantic matching (e.g., `runtime`/`interpreter`/`language`/`python` → `python_version`/`base_runtime`/`runtime`, `version`/`release` → `version`/`api_version`/`release`), cautious lexical fallback on lifecycle states (emitting `Partial Match (Not Specified)` warnings without fabricating missing attributes), longest exact-entity specificity, and target-entity / distinguishing-subject guards so absent entities abstain (`[]`) instead of falling back to unrelated entities—all **without** a vector database or dense embeddings. Ranks top-$k$, attaches `NEEDS_REVIEW` warnings, and synthesizes a grounded answer.

---

## 6. Conflict Resolution Actions & Examples

| Action | Trigger Condition | Graph & Status Outcome |
|---|---|---|
| **`ADD_NEW`** | No active/contested node for `(entity, attribute)` | Creates `ACTIVE` node; links `DEPENDS_ON` edges if specified. |
| **`COEXIST`** | Same `(entity, attribute)` + different non-empty `context_scope` | Keeps both `ACTIVE`; creates `COEXISTS_WITH` edge (`staging` vs `prod`). |
| **`MERGE`** | Same scope + same normalized value | **Same `source_id`:** logs `DEDUP_SAME_SOURCE` without boosting confidence.<br>**Distinct equal/lower source:** boosts confidence and adds corroborating source.<br>**Higher authority:** creates upgraded `ACTIVE` node, closes old as `HISTORICAL`, adds `CORROBORATES` edge. |
| **`MODIFY`** | Explicit `is_modification=True` or conservative refinement (e.g., `3.12` → `3.12.4`, `"123 Main St"` → `"123 Main St, Apt 4B"`) with authority $\ge$ existing | Closes old node as `HISTORICAL`, creates refined `ACTIVE` node with `MODIFIES` edge, preserves restricted RBAC roles, and cascades `NEEDS_REVIEW`. Blocked on `CONTESTED` nodes. |
| **`SUPERSEDE`** | Conflicting value + strictly higher authority + valid chronological order (`valid_from >= existing.valid_from`) | Marks old node `HISTORICAL` (`valid_to = event_time`), adds `SUPERSEDES` edge, cascades `NEEDS_REVIEW` to dependents. |
| **`REJECT`** | Conflicting value + strictly lower authority | Stores incoming node as `REJECTED`, keeps existing `ACTIVE`, adds `CONTRADICTS` edge, **does not** cascade to dependents. |
| **`CONTEST`** | Conflicting value + equal authority | Quarantines both new and existing nodes as `CONTESTED`, adds `CONTRADICTS` edge; excluded from answers until resolved via `resolve_contested()`. |

---

## 7. Temporal Memory & Historical Queries

* Every `MemoryNode` carries `valid_from` and optional `valid_to` (half-open interval `[valid_from, valid_to)`).
* **Chronological Enforcement:** `SUPERSEDE` and `MODIFY` validate that incoming `valid_from` does not precede the existing node's `valid_from` (raising `ValueError` on out-of-order timestamps).
* **Time-Travel Queries:** Passing `as_of` to `MemoryRetriever.retrieve(..., as_of=...)` or `POST /query` evaluates `[valid_from, valid_to)` at that exact timestamp:
  * Nodes with `as_of < valid_from` are excluded as `NOT_YET_VALID`.
  * Superseded nodes whose `valid_from <= as_of < valid_to` are returned as valid point-in-time history.

---

## 8. Provenance, Authority & Confidence Handling

Every claim is bound to a `SourceProvenance` (`source_id`, `source_type`, `channel`, `verified`, `corroborating_sources`):

| `SourceAuthority` Tier | Initial Weight |
|---|---:|
| `verified_system` | `1.00` |
| `authenticated_user` | `0.85` |
| `documentation` | `0.75` |
| `chat_claim` | `0.50` |
| `unverified_external` | `0.25` |

* **Corroboration Formula:** When a distinct source confirms an active claim (`MERGE`), confidence updates via diminishing returns:
  $$\text{confidence}_{\text{new}} = \min\left(0.99,\; \text{confidence}_{\text{old}} + 0.08 \times (1.0 - \text{confidence}_{\text{old}})\right)$$
* **Anti-Inflation Guard:** Repeating the exact same `source_id` logs `DEDUP_SAME_SOURCE` and leaves confidence and `corroboration_count` unchanged.

---

## 9. Dependency Tracking & `NEEDS_REVIEW` Behaviour

* Nodes can declare upstream dependencies via `depends_on_ids` (`child --[DEPENDS_ON]--> parent`).
* When an upstream node is superseded, modified, or resolved from `CONTESTED`, `MemoryEngine._cascade_dependents()` runs a Breadth-First Search (BFS) over incoming `DEPENDS_ON` edges, flipping reachable `ACTIVE` downstream dependents to `MemoryStatus.NEEDS_REVIEW` and logging cascade alerts.
* **Rejected Claims Never Cascade:** A `REJECT` decision leaves upstream `ACTIVE` and avoids false downstream review flags.
* During retrieval, `NEEDS_REVIEW` nodes receive a `0.85` score penalty (`NEEDS_REVIEW_PENALTY`) and force explicit `NEEDS_REVIEW` warnings into both `RetrievalResult.warnings` and the synthesized `answer`.

---

## 10. RBAC Across Query, Graph, Audit & Resolution

Each node defines `allowed_roles` (default `["all"]`; `"admin"` has universal access; role matching is exact membership without hierarchy).

> **Authentication & Leakage Scope Disclosure:** `caller_role` (used for access policy checks) and `reviewer_id` (used for review-related actions) are **client-supplied demo selectors, not authenticated identities** (MemoryMesh does not implement JWT/OIDC authentication). Policy checks enforce role scoping locally across retrieval, graph, audit, and resolution surfaces, but MemoryMesh **does not claim production-ready authentication or universal zero-leakage** (for example, the frozen independent held-out benchmark recorded `75.0%` / `3/4` RBAC zero-leakage pre-remediation; see Section 13).

* **Retrieval (`POST /query`):** Gate 1 runs before all other checks. Unauthorized nodes produce redacted `ExcludedMemory` records (`node_id="[REDACTED]"`, `summary="[REDACTED - insufficient permissions]"`, `reason="access_denied"`), emit zero secret tokens or conflict warnings, and never reach `LLMAdapter.synthesize_answer()`.
* **Graph (`GET /graph`):** Uses `store.to_networkx(caller_role)` and `store.get_all_edges(caller_role)` so unauthorized nodes, edges touching any restricted endpoint, and restricted node/edge counts in `stats` are hidden.
* **Audit (`GET /audit`):** `store.get_audit_log(caller_role)` hides entries referencing inaccessible nodes, hides `ADD_EDGE` entries touching inaccessible endpoints, and scrubs restricted details (`[REDACTED]`) before applying `limit`.
* **Ingest & Resolution (`POST /ingest`, `POST /resolve`):** `POST /ingest` redacts unauthorized response nodes/alerts and blocks linking to inaccessible `depends_on_ids` (`403`). `POST /resolve` enforces reviewer allow-listing (`ALLOWED_RESOLVER_ROLES = {"admin", "compliance_auditor", "reviewer"}`) and node-level accessibility (`403`).
* **Modification Role Preservation:** Modifying or superseding a restricted node preserves the intersection of existing restricted `allowed_roles` rather than widening access to `["all"]`.

---

## 11. Explainability & Exclusion Reasons

`RetrievalResult` returns a complete explainability trace alongside the answer:
* **Composite Scoring Breakdown (`ScoredMemory`):**
  $$\text{final\_score} = (0.55 \times \text{text\_score}) + (0.20 \times \text{context\_bonus}) + (0.15 \times \text{confidence}) + (0.10 \times \text{recency\_score})$$
  *(multiplied by `0.85` if status is `NEEDS_REVIEW`; `text_score` uses normalized keyword overlap with a `<= 0.15` structural `entity`/`attribute` match bonus; `recency_score` decays over a 30-day scale from `updated_at`).*
* **Machine-Readable `ExclusionReason` Values (`ExcludedMemory`):**
  1. `access_denied` — Caller lacks role permission (`node_id` & `summary` strictly `[REDACTED]`).
  2. `historical_outdated` — Query `as_of >= valid_to`.
  3. `not_yet_valid` — Query `as_of < valid_from`.
  4. `rejected_low_authority` — Node status is `REJECTED`.
  5. `contested_conflict` — Node status is `CONTESTED`.
  6. `context_mismatch` — `node.context_scope` conflicts with `context_filter`.
  7. `low_relevance` — Zero lexical token overlap with query.

---

## 12. Benchmark Methodology

The Task C dataset (`benchmarks/scenarios_100.json`, verified deterministic from `benchmarks/dataset.py`) contains **100 scenarios** with independent domain-authored ground truth and fixed 2026 UTC timestamps:
* **Category Allocation:** `20` `outdated_stale`, `20` `contradictory`, `15` `duplicate` (`6` exact same-source + `9` distinct corroboration), `15` `uncertain_unverified`, `15` `context_switching`, `15` `dependency_update`.
* **Cross-Cutting RBAC:** `25` scenarios testing retrieval, graph, audit, and positive controls (including `authorized_expected_warnings`).
* **Dual Execution Tracks:**
  * **Structured Track (`100` scenarios):** Explicit `(entity, attribute, value, context_scope)` ingested directly.
  * **Offline Raw-NL Track (`86` supported / `14` `NOT_SUPPORTED`):** Only `content` prose is passed for claim extraction (`_extract_locally()` under `memorymesh_llm_mode="local"`), while event timestamps (`valid_from`), `depends_on_ids`, `is_modification`, `allowed_roles`, and query `as_of` / `context_filter` remain supplied by scenario metadata (end-to-end NL temporal/context query parsing is evaluated separately in `benchmarks/temporal_context_eval.py`). The `14` complex multi-clause prose, unpossessive attribute, multi-key context (`region`/`channel`/`tier`), and `"Prod"` entity-name scenarios are explicitly flagged `NOT_SUPPORTED` offline.
* **Synthetic Benchmark Limitation:** All `100` scenarios are deterministic synthetic test cases authored to test rule behavior, temporal intervals, conflicts, and RBAC guards; `100.0%` benchmark scores validate behavior on this suite and do not establish general real-world production accuracy on unseen noisy text.
* **Isolation & Fairness Rules (`benchmarks/runner.py` & `benchmarks/metrics.py`):**
  * Each MemoryMesh scenario runs in an isolated temporary SQLite database (`tempfile.TemporaryDirectory()`).
  * **Separation of Metrics:** Retrieval `Accuracy@k` is evaluated strictly on relevance/truth/distractor-freedom and **separated** from `Warning Compliance Rate`. Baselines are never penalized for unsupported warning, conflict-resolution, update-status, graph, or audit capabilities (all reported explicitly as `NOT_SUPPORTED`).
  * **Event-to-Node Mapping:** MemoryMesh maps `event_id -> primary_node.id` and deduplicates by `MemoryNode` ID (`DUP-13`/`14` emit `1` redacted `ACCESS_DENIED` node exclusion vs `3`/`2` Naive RAG chunks).
  * **Independent Baselines (`benchmarks/naive_rag.py`):** Pure stdlib TF-IDF cosine baselines (`NaiveRAGBaseline` and `MetadataRBACNaiveRAG`) with zero imports from `memorymesh.*`.

---

## 13. Actual Benchmark Results

> **Evaluation Separation Notice:** MemoryMesh reports three distinct sets of observations that must **never** be mixed or treated as equivalent evaluations:
> 1. **Synthetic Development Benchmark (`scenarios_100.json`):** `100.0%` (`100/100` structured; `86/86` supported offline Raw-NL with `14` `NOT_SUPPORTED`) and `0.0%` leakage across its `25` synthetic RBAC scenarios.
> 2. **Independent Frozen Held-Out Benchmark (`heldout_36.json`):** **`31/36` (`86.1%`)** clean retrieval correctness and **`75.0%` (`3/4`)** RBAC zero-leakage rate in the preserved pre-remediation independent run ([heldout_benchmark_report.md](benchmarks/reports/heldout_benchmark_report.md)).
> 3. **Post-Hoc Remediation Observation (Non-Independent):** A follow-up check after targeted `retriever.py` fixes observed `33/36` (`3` `nl_paraphrases` extraction failures remaining); this is **not** an independent benchmark score.

Measured directly from [benchmark_report.json](benchmarks/reports/benchmark_report.json) and [benchmark_report.md](benchmarks/reports/benchmark_report.md) (`python3 -m benchmarks.runner --output-dir benchmarks/reports`):

### Structured Track (`100` Evaluated, `0` `NOT_SUPPORTED`)

| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| **Retrieval Accuracy@k (Clean)** | **100.0%** | 13.0% | 36.0% |
| **Raw Recall@k (Presence)** | **100.0%** | 70.0% | 93.0% |
| **Abstention Accuracy** | **100.0%** | 0.0% | 76.7% |
| **Warning Compliance Rate** | **100.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **Correction Rate Proxy** | **100.0%** | 12.5% | 12.5% |
| **Conflict Precision / Recall (Event)** | **100.0% / 100.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **Update Action / Final Status Accuracy** | **100.0% / 100.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **Historical Stale Scenario Rate** *(lower better)* | **0.0%** | 90.5% | 73.8% |
| **Time-Travel Violation Rate** *(lower better)* | **0.0%** | 100.0% | 50.0% |
| **Cascade Unwarned Rate** *(lower better)* | **0.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **Storage Duplicate Reduction** | **58.5%** | 0.0% | 0.0% |
| **Retrieval Duplicate Rate** *(lower better)* | **0.0%** | 100.0% | 84.6% |
| **Public Retrieval Duplicate Rate** *(lower better)* | **0.0%** | 100.0% | 100.0% |
| **RBAC Answer / Selected Leakage** | **0.0% / 0.0%** | 100.0% / 100.0% | 0.0% / 0.0% |
| **RBAC Excluded / Warnings / Graph / Audit Leakage** | **0.0% / 0.0% / 0.0% / 0.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **RBAC Positive Control Retrieval** | **100.0%** | 32.0% | 32.0% |
| **Query Latency Mean / P50 / P95 (ms)** | 0.130 / 0.138 / 0.210 | 0.023 / 0.021 / 0.031 | 0.018 / 0.020 / 0.030 |

### Offline Raw-NL Track (`86` Evaluated, `14` `NOT_SUPPORTED`)

| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| **Retrieval Accuracy@k (Clean)** | **100.0%** | 15.1% | 40.7% |
| **Raw Recall@k (Presence)** | **100.0%** | 66.3% | 91.9% |
| **Warning Compliance Rate** | **100.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **Conflict Precision / Recall (Event)** | **100.0% / 100.0%** | `NOT_SUPPORTED` | `NOT_SUPPORTED` |
| **Historical Stale Scenario Rate** *(lower better)* | **0.0%** | 88.9% | 72.2% |
| **Public Retrieval Duplicate Rate** *(lower better)* | **0.0%** | 100.0% | 100.0% |
| **RBAC Answer / Selected Leakage** | **0.0% / 0.0%** | 100.0% / 100.0% | 0.0% / 0.0% |
| **Query Latency Mean / P50 / P95 (ms)** | 0.090 / 0.089 / 0.133 | 0.023 / 0.021 / 0.035 | 0.017 / 0.019 / 0.029 |

* **Why Naive RAG Raw Recall@k is high (`70%` / `93%`) while Clean Accuracy@k is low (`13%` / `36%`):** The TF-IDF baselines match keywords (`87` failures for Standard Naive RAG; `64` failures for Metadata-RBAC Naive RAG), but never close superseded facts, filter `as_of`, isolate `context_scope`, or quarantine `CONTESTED`/`REJECTED` claims.
* **Why Metadata-RBAC Naive RAG scores `36%`:** `23` of its `36` passing structured scenarios come strictly from empty RBAC abstentions (`23/30` abstention accuracy when unauthorized chunks are filtered out). Across the remaining `77` non-abstention scenarios it passes `13/77` (`16.9%`; `13/70` = `18.6%` on answerable queries). Likewise, its `84.6%` overall duplicate rate occurs only because unauthorized empty RBAC duplicate queries (`DUP-13`/`14`/`15`) remain in the denominator; on public duplicate scenarios (`Public Retrieval Duplicate Rate`), it retrieves `100.0%` duplicates.
* **Latency Trade-off:** MemoryMesh executes in `0.138 ms` median (`structured`) / `0.089 ms` median (`raw_nl`) per query (~`4–7x` slower than flat in-memory TF-IDF at ~`0.02 ms`, due to SQLite/RBAC/temporal/graph checks), remaining sub-millisecond at 100-scenario scale.

### Independent Frozen Synthetic Held-Out Evaluation (`heldout_36.json`)

To test generalization beyond development examples, [benchmarks/heldout_36.json](benchmarks/heldout_36.json) (`36` synthetic scenarios across `9` categories using entities disjoint from `scenarios_100.json`, authored with zero `memorymesh.*` imports in [benchmarks/heldout_dataset.py](benchmarks/heldout_dataset.py)) was frozen (`SHA-256: 0ac292ec8eb321a09fcf1a5b7f317d83f1930baf5213fd6de9d7ca310b1d8815`) and evaluated in offline local mode (`MEMORYMESH_LLM_MODE=local`):

* **Original Pre-Remediation Independent Result ([heldout_benchmark_report.md](benchmarks/reports/heldout_benchmark_report.md)):**
  * **Retrieval Clean Correctness:** **`31/36` (`86.1%`)** (vs. `7/36` / `19.4%` raw Standard Naive RAG and `10/36` / `27.8%` raw Metadata-RBAC Naive RAG; `3/3` and `4/4` on those baselines' architectural capable subsets).
  * **RBAC Zero-Leakage Rate:** **`75.0%` (`3/4` scenarios)** (vs. `0.0%` / `0/4` Standard Naive RAG and `100.0%` / `4/4` Metadata-RBAC Naive RAG). In `HO-29`, the requested `target_entity` appeared in a `low_relevance` exclusion detail string, demonstrating why MemoryMesh does **not** claim universal zero-leakage.
  * **Entity Leakage Rate *(lower better)*:** `11.8%` (`4/34`, vs. `38.2%` / `13/34` for both Naive RAG baselines).
  * Original frozen reports ([heldout_benchmark_report.public.json](benchmarks/reports/heldout_benchmark_report.public.json) & [heldout_benchmark_report.md](benchmarks/reports/heldout_benchmark_report.md)) and `heldout_36.json` checksums remain preserved unchanged.
* **Post-Hoc Remediation Observation (NOT an Independent Benchmark):** Separate from the frozen `31/36` (`86.1%`) / `75.0%` (`3/4`) independent run above, a post-hoc check after three targeted fixes in [retriever.py](memorymesh/retriever.py) (`HO-09` longest exact-entity specificity, `HO-33` unanchored lowercase absent-entity abstention, and `HO-29` omitting restricted `target_entity` from `low_relevance` exclusion detail) observed `33/36` passing (`3` `nl_paraphrases` extraction failures remaining). **Do not report this post-hoc observation as an independent benchmark score or mix it with the `100%` development suite or `31/36` independent held-out result.**
* **Scope Warning:** Both `scenarios_100.json` and `heldout_36.json` are **synthetic and controlled** datasets evaluated offline; **do not present either result as generalized real-world accuracy or universal zero-leakage**.

---

## 14. Installation & Setup Instructions (macOS)

Requires **Python >= 3.10** (verified on macOS with Python 3.13.9).

```bash
git clone https://github.com/akashii09/memorymesh.git
cd memorymesh

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional LLM configuration (MemoryMesh works **100% offline** by default when no keys are set; default `GEMINI_MODEL=gemini-2.5-flash` in `memorymesh/config.py` and `.env.example`):
```bash
cp .env.example .env
# Optionally set GEMINI_API_KEY=... (defaults to gemini-2.5-flash) or OPENAI_API_KEY=...
```

---

## 15. Exact Run Commands

* **Run the full test suite (`227 passed`):**
  ```bash
  pytest
  ```
* **Run bytecode compilation check across all packages:**
  ```bash
  python3 -m compileall -q api memorymesh benchmarks tests
  ```
* **Run the complete Task D benchmark and regenerate JSON + Markdown reports:**
  ```bash
  python3 -m benchmarks.runner --output-dir benchmarks/reports
  ```
* **Start the FastAPI backend + Web Dashboard locally:**
  ```bash
  MEMORYMESH_LLM_MODE=local uvicorn api.app:app --host 127.0.0.1 --port 8000
  ```
  * Web Dashboard: `http://127.0.0.1:8000/`
  * Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

---

## 16. API Endpoint Documentation

Access-controlled read/write endpoints use the client-supplied `caller_role` selector (default `"all"` on `/stats`, `/ingest`, `/query`, `/graph`, `/audit`, and `/conflicts`) for access policy checks, while review-related actions (`/resolve` and `/nodes/{node_id}/verify`) use the client-supplied `reviewer_id` selector (`/health` and `/benchmarks/report` take neither parameter); neither selector is an authenticated JWT/OIDC identity. State persists to a dedicated demo database (`memorymesh_demo.db`, configurable via `MEMORYMESH_DEMO_DB`), separate from benchmark temporary DBs. (`GET /` serves the dashboard HTML UI; the 10 REST API endpoints are listed below.)

1. **`GET /health`** — Returns API status, active `llm_provider`, `db_name`, and `benchmark_report_available`.
   ```bash
   curl -s http://127.0.0.1:8000/health
   ```
2. **`GET /stats?caller_role=<role>`** — Returns RBAC-filtered dynamic Memory Health metrics (`total_memories`, status counts, `average_confidence`, `duplicates_eliminated`, and `contested_groups`).
   ```bash
   curl -s "http://127.0.0.1:8000/stats?caller_role=all"
   ```
3. **`POST /ingest`** — Ingests a claim, resolves conflicts/duplicates/cascades, and filters returned affected nodes/edges/alerts by `caller_role`.
   ```bash
   curl -s -X POST http://127.0.0.1:8000/ingest \
     -H "Content-Type: application/json" \
     -d '{
       "content": "Gateway Service uses Python 3.10.",
       "source_id": "ops_wiki",
       "source_type": "documentation",
       "allowed_roles": ["all"]
     }'
   ```
4. **`POST /query`** — Runs 5-gate explainable retrieval with optional `as_of` time-travel and `context_filter`.
   ```bash
   curl -s -X POST http://127.0.0.1:8000/query \
     -H "Content-Type: application/json" \
     -d '{
       "question": "What Python version does Gateway Service use?",
       "caller_role": "all",
       "k": 5
     }'
   ```
5. **`GET /graph?caller_role=<role>`** — Returns RBAC-filtered nodes, edges, and accessible `stats` (supports optional `status`, `edge_type`, and `search` filters).
   ```bash
   curl -s "http://127.0.0.1:8000/graph?caller_role=support_agent"
   ```
6. **`GET /audit?caller_role=<role>&limit=50`** — Returns newest-first RBAC-filtered `audit_log` entries.
   ```bash
   curl -s "http://127.0.0.1:8000/audit?caller_role=compliance_auditor&limit=20"
   ```
7. **`GET /conflicts?caller_role=<role>`** — Returns RBAC-filtered active `CONTESTED` claims grouped by `(entity, attribute, context_scope)`.
   ```bash
   curl -s "http://127.0.0.1:8000/conflicts?caller_role=compliance_auditor"
   ```
8. **`POST /resolve`** — Resolves a `CONTESTED` node via `resolve_contested_detailed()` (built-in reviewers: `auditor_1` → `compliance_auditor`, `reviewer_1` → `reviewer`, `admin_1` → `admin`; returns `403` for unauthorized reviewers/roles).
   ```bash
   curl -s -X POST http://127.0.0.1:8000/resolve \
     -H "Content-Type: application/json" \
     -d '{"winner_node_id": "mem_xxxxxxxx", "reviewer_id": "auditor_1"}'
   ```
9. **`POST /nodes/{node_id}/verify`** — Verifies a downstream `NEEDS_REVIEW` node back to `ACTIVE` using an authorized `reviewer_id`.
   ```bash
   curl -s -X POST http://127.0.0.1:8000/nodes/mem_xxxxxxxx/verify \
     -H "Content-Type: application/json" \
     -d '{"reviewer_id": "auditor_1"}'
   ```
10. **`GET /benchmarks/report`** — Read-only endpoint returning `benchmarks/reports/benchmark_report.json` (`404` if missing).
    ```bash
    curl -s http://127.0.0.1:8000/benchmarks/report | head -n 30
    ```

---

## 17. Guided Live Demo Steps

Start the server (`MEMORYMESH_LLM_MODE=local uvicorn api.app:app --host 127.0.0.1 --port 8000`) and open `http://127.0.0.1:8000/`:

1. **Seed Demo Data (`Overview` or `Memory Explorer`):** Click **Run Guided Demo** in the header (or **Run Live Demo** on **Overview**, or ingest sequentially via **Ingest Memory Claim** in **Memory Explorer**). This creates:
   * Public `Gateway Service` (`Python 3.10`) superseded by `Python 3.12` (`verified_system`), cascading `NEEDS_REVIEW` onto dependent `Auth Sidecar`.
   * Restricted `Account 9901` (`allowed_roles=["compliance_auditor"]`) contested between two equal-authority analysts.
2. **Verify Dependency Cascade Warning (`Smart Retrieval` & `Memory Explorer`):** Open **Smart Retrieval** and query `"What is Auth Sidecar's base runtime?"` (via the **Auth Sidecar Runtime** preset, or `"What base image does Auth Sidecar use?"`) — MemoryMesh displays the `NEEDS_REVIEW` warning banner and score breakdown, while **Memory Explorer** shows `SUPERSEDES` and `DEPENDS_ON` edges in the interactive graph.
3. **Verify RBAC Across All Surfaces (`Memory Explorer`, `Smart Retrieval`, `Access Control`):** Keep **Active Caller Role** set to `support_agent` and click **Refresh Views**:
   * Restricted `Account 9901` nodes and secrets are absent from **Memory Explorer** (graph), **Access Control** (audit ledger), and **Smart Retrieval** (`ACCESS_DENIED` shows `[REDACTED]`).
   * Switch **Active Caller Role** to `compliance_auditor` and click **Refresh Views** — the restricted `CONTESTED` nodes and audit records appear immediately.
4. **Verify Human-in-the-Loop Conflict Resolution (`Conflict Resolution`):** Open **Conflict Resolution** and select one of the competing `CONTESTED` claims in the conflict queue:
   * First select `unauth_user` and click **Resolve Conflict** → returns HTTP `403` and logs `UNAUTHORIZED_RESOLVE`.
   * Select `auditor_1` (`compliance_auditor`) and click **Resolve Conflict** (or **Promote as Winner**) → marks the chosen node `ACTIVE` and archives rivals as `HISTORICAL`.
5. **Verify Temporal Queries (`Smart Retrieval`):** Enter an `as_of` ISO timestamp in **Smart Retrieval** (e.g., before an update's `valid_from`) to inspect historical point-in-time retrieval or `NOT_YET_VALID` exclusions.
6. **Inspect Benchmark Comparison (`Benchmark Lab`):** Open **Benchmark Lab** to compare **Structured (`100`)** and **Raw-NL (`86 + 14 NOT_SUPPORTED`)** charts, tables, methodology notes, and `NOT_SUPPORTED` reasons loaded live from `GET /benchmarks/report`.

---

## 18. Current Limitations & Future Improvements

### Tested Current Limitations
* **Bounded Lexical/Semantic Matching (No Vector Database or Dense Embeddings):** MemoryMesh retrieval combines normalized keyword overlap (stripping possessive `'s`), bounded concept-to-attribute semantic matching (`runtime`/`interpreter`/`language`/`python` → `python_version`/`base_runtime`/`runtime`; `version`/`release` → `version`/`api_version`/`release`), cautious lexical fallbacks with explicit `Partial Match (Not Specified)` warnings, context/confidence/recency weights, and strict entity isolation/absent-entity abstention—without vector databases or dense embeddings. Open-domain synonyms outside the bounded concept table still require shared lexical tokens or entity names.
* **Offline Local Extractor Scope (`14` `NOT_SUPPORTED` Raw-NL Scenarios):** `_extract_locally()` handles standard `"<Entity> uses Python <v>"`, `"<Entity>'s <attr> is/changed to <val>"`, and `"<Entity> is/uses/has/migrated to/requires <val>"` patterns with `prod`/`staging`/`dev` env tags. It does not parse multi-clause prose, unpossessive attributes, non-`env` scopes (`region`, `channel`, `tier`), and has a known substring quirk where `"Prod"` in an entity name (e.g., `"Prod Vault"`) injects `context_scope={"env": "prod"}`.
* **Exact ACL Matching:** `allowed_roles` checks exact membership (plus `"all"` and `"admin"`) without hierarchical role inheritance.
* **Demo Identity, Auth & Zero-Leakage Limitation:** The current RBAC demo relies on client-supplied `caller_role` (for access policy checks) and `reviewer_id` (for review-related actions) selectors rather than authenticated identities. MemoryMesh does **not** provide production-ready authentication or guarantee universal zero-leakage (the 100-scenario synthetic dev suite recorded `0.0%` leakage across 25 RBAC scenarios, whereas the frozen independent held-out benchmark recorded `75.0%` / `3/4` RBAC zero-leakage pre-remediation). Production deployment must integrate trusted identity verification through JWT/OIDC or an equivalent authentication layer alongside independent security testing.
* **Single-Node SQLite Persistence:** Designed for single-process local/demo workloads (`threading.Lock` synchronization in FastAPI), not distributed multi-writer deployments.

### Planned Future Improvements (Not Yet Implemented)
* Hybrid dense semantic vector retrieval combined with the existing 5-gate conflict/temporal/RBAC pipeline.
* Richer offline NLP claim/scope extraction (removing the `"Prod"` entity-name false positive and supporting multi-key scopes without cloud LLM calls).
* Hierarchical RBAC policy graphs and multi-tenant isolation.
* Multi-reviewer quorum workflows in the UI.

---

## 19. Project Folder Structure

```text
memorymesh/
├── .env.example                       # Optional Gemini/OpenAI & DB path environment template
├── .gitignore                         # Ignores .venv, .env, *.db, caches
├── README.md                          # Project documentation, benchmark results & demo guide
├── THIRD_PARTY_DISCLOSURES.md         # Third-party attribution disclosures
├── pyproject.toml                     # Package metadata, dependencies & pytest config
├── requirements.txt                   # Python dependencies (FastAPI, Uvicorn, HTTPX, Pydantic, NetworkX)
├── api/
│   ├── __init__.py                    # Exports app & create_app
│   ├── app.py                         # FastAPI backend (10 REST endpoints + dashboard route)
│   └── static/
│       └── index.html                 # Single-page interactive dashboard
├── benchmarks/
│   ├── __init__.py                    # Baseline package exports
│   ├── dataset.py                     # Deterministic 100-scenario dataset builder
│   ├── heldout_36.json                # Frozen independent 36-scenario synthetic held-out dataset
│   ├── heldout_dataset.py             # Stdlib/Pydantic held-out builder (no memorymesh imports)
│   ├── heldout_eval.py                # Independent held-out evaluation runner
│   ├── metrics.py                     # Guarded metric models & aggregators
│   ├── naive_rag.py                   # Independent Standard & Metadata-RBAC TF-IDF baselines
│   ├── reports/
│   │   ├── benchmark_report.json      # Machine-readable Task D results (Structured & Raw-NL)
│   │   ├── benchmark_report.md        # Human-readable benchmark comparison tables
│   │   ├── heldout_benchmark_report.public.json # Sanitized preserved pre-remediation held-out report
│   │   └── heldout_benchmark_report.md          # Preserved pre-remediation held-out Markdown summary
│   ├── runner.py                      # Isolated-DB benchmark runner & CLI
│   ├── scenarios_100.json             # Frozen 100-scenario dataset snapshot
│   ├── schema.py                      # Independent Pydantic v2 benchmark schemas
│   └── temporal_context_eval.py       # NL temporal reasoning & context-switching evaluation suite
├── memorymesh/
│   ├── __init__.py                    # Core package exports
│   ├── config.py                      # Environment/settings loader
│   ├── engine.py                      # Conflict resolution, corroboration & BFS cascades
│   ├── llm_adapter.py                 # Local deterministic extractor + optional Gemini/OpenAI
│   ├── models.py                      # Core node, edge, provenance & result schemas
│   ├── nl_parser.py                   # Deterministic NL temporal & context-scope parser
│   ├── retriever.py                   # 5-gate explainable retriever
│   └── store.py                       # SQLite graph, temporal & RBAC store
└── tests/
    ├── test_api.py                    # FastAPI endpoint, RBAC, workflow & dashboard tests
    ├── test_b1_contested_merge.py     # Contested & merge edge-case tests
    ├── test_benchmark_dataset.py      # Dataset validation, fairness & Raw-NL audit tests
    ├── test_benchmark_runner.py       # Runner, metric & report serialization tests
    ├── test_confidence_calibration.py # Provenance diagnostic & calibration guard tests
    ├── test_conflict_metrics.py       # Conflict precision/recall/F1 & category metric tests
    ├── test_conflict_workflow.py      # Conflict listing, RBAC & guided conflict demo tests
    ├── test_day1_store.py             # SQLite store, temporal & RBAC tests
    ├── test_day2_engine.py            # Ingestion & dependency cascade tests
    ├── test_day3_resolution.py        # Contested resolution & reviewer RBAC tests
    ├── test_day3_retriever.py         # 5-gate retrieval, entity-aware & warning tests
    ├── test_e2e_functional.py         # End-to-end functional, RBAC, boundary & UI regression suite
    ├── test_heldout_benchmark.py      # Held-out checksum, disjointness & preserved-report checks
    ├── test_modify.py                 # Safe memory modification & refinement tests
    ├── test_naive_rag.py              # Baseline isolation & TF-IDF tests
    ├── test_nlu_extraction.py         # Migration, multi-claim & anaphora clarification tests
    ├── test_priority1_conflict_validation.py  # Conflict, timeline, duplicate & RBAC regression tests
    ├── test_priority2_benchmark_validation.py # Benchmark reproducibility & zero-hardcoding tests
    ├── test_priority3_dashboard.py    # Dashboard UI polish & view rendering tests
    ├── test_rbac_d1_b3.py             # Role preservation & RBAC tests
    ├── test_rbac_graph_audit_d2.py    # Graph & audit RBAC redaction tests
    ├── test_rbac_write_resolve.py     # Write & resolve RBAC enforcement tests
    ├── test_semantic_retrieval.py     # Bounded semantic match, entity isolation & fallback tests
    ├── test_stats_health.py           # Dynamic Memory Health (/stats) & verify tests
    ├── test_temporal_context_sprint3.py # NL temporal & multi-context switching tests
    ├── test_transactions.py           # Atomic SQLite transaction rollback tests
    ├── test_ui_shell.py               # Unified six-view UI shell & preset regression tests
    └── test_visual_graph.py           # Interactive SVG graph, filters & RBAC API tests
```
