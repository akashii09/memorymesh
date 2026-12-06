# MemoryMesh – Conflict-Aware Long-Term AI Memory

> **Hackathon Event:** SNH'26  
> **Selected Track:** AI  
> **Project Title:** MemoryMesh – Conflict-Aware Long-Term AI Memory  
> **Repository:** <https://github.com/akashii09/memorymesh>  
> **Deployment Status:** Local FastAPI + SQLite application (`http://127.0.0.1:8000`); not deployed to a public cloud endpoint.

---

## 1. Problem Statement

Enterprise AI assistants and autonomous agents routinely ingest facts over time from heterogeneous sources—CI/CD webhooks, KYC portals, internal runbooks, support chat threads, and external feeds. When these facts are persisted in conventional append-only vector or flat text stores (Naive RAG):

1. **Stale Facts Persist Indefinitely:** Superseded states (e.g., `Python 3.10` replaced by `Python 3.12`) remain active alongside current truth, causing models to return outdated answers.
2. **Unweighted Rumors Override Authority:** Unverified external rumors or low-trust chat claims rank alongside—or beat—`verified_system` telemetry whenever their wording matches a query closely.
3. **Equal-Authority Contradictions Go Undetected:** Conflicting claims from equal-trust reviewers are neither quarantined nor routed for human adjudication.
4. **Duplicate Bloat & Artificial Confidence:** Re-ingested claims fill top-$k$ retrieval slots with redundant copies.
5. **Context Mixing Across Environments:** Facts scoped to `staging` vs. `prod` collide on the same entity/attribute.
6. **Silent Downstream Breakage:** Updating an upstream configuration fails to alert dependent downstream services or configs.
7. **Incomplete Access Control:** Standard RAG leaks restricted records into synthesized answers, excluded traces, graphs, and audit logs.

---

## 2. Solution Overview

**MemoryMesh** replaces flat append-only chunk storage with a **transactionally atomic, conflict-aware, temporal, dependency-cascading, and RBAC-enforced knowledge graph** backed by SQLite and NetworkX (`MemoryNode`, `MemoryEdge`, and an append-only `audit_log`).

Instead of blindly appending text chunks, every incoming claim passes through a deterministic **Conflict Resolution Engine (`MemoryEngine`)** inside an atomic SQLite `BEGIN IMMEDIATE` transaction before persistence, and every retrieval passes through **5 sequential explanation and security gates (`MemoryRetriever`)** before LLM answer synthesis.

---

## 3. Key Implemented Features

1. **7-Action Transactional Conflict Engine (`MemoryEngine.ingest`):**
   - `ADD_NEW`: Creates a new `ACTIVE` node and links declared `DEPENDS_ON` edges.
   - `COEXIST`: Keeps distinct non-empty `context_scope` values (`staging` vs. `prod`) `ACTIVE` simultaneously via `COEXISTS_WITH` edges.
   - `MERGE`: Deduplicates matching `(entity, attribute, context_scope, value)`; same `source_id` logs `DEDUP_SAME_SOURCE` without inflating confidence, while distinct sources boost confidence with diminishing returns `min(0.99, old + 0.08 * (1.0 - old))` (`CORROBORATES`).
   - `MODIFY`: Handles explicit `is_modification=True` or conservative value refinements (e.g., `3.12` -> `3.12.4`, punctuation-delimited detail extensions) without narrowing restricted RBAC roles (`MODIFIES`).
   - `SUPERSEDE`: Higher-authority updates enforce chronological order (`valid_from >= existing.valid_from`), close the prior interval (`valid_to = event_time`, status `HISTORICAL`), link a `SUPERSEDES` edge, and trigger BFS downstream cascades.
   - `REJECT`: Lower-authority contradictions are stored as `REJECTED` (`CONTRADICTS`), preserving active truth and **never** triggering false downstream review alerts.
   - `CONTEST`: Equal-authority contradictions quarantine both competing claims as `CONTESTED` (`CONTRADICTS`), withholding them from retrieval until an authorized reviewer calls `resolve_contested()` (`POST /resolve`).
2. **Temporal Validity, NLU Extraction & Time-Travel Retrieval:**
   - Every node tracks half-open UTC intervals `[valid_from, valid_to)`.
   - `as_of` queries reconstruct historical point-in-time state (`HISTORICAL` claims valid at `as_of` are returned; future claims are excluded as `NOT_YET_VALID`).
   - Deterministic NL parsing (`memorymesh/nl_parser.py` and `LLMAdapter._extract_locally()`) extracts migration `old_value`/`new_value` pairs (`from Python 3.10 to Python 3.12`), multi-claim statements (`extract_nl_claims()`), historical context, and grounded relative dates (`reference_time`), while requesting clarification on vague expressions (`"recently"`) or unresolved anaphoric subjects (`"The previous deployment..."` without entity context).
3. **Dependency Cascades & `NEEDS_REVIEW` Warnings:**
   - `DEPENDS_ON` edges link child memories to upstream parents.
   - Upstream `SUPERSEDE`, `MODIFY`, or `resolve_contested()` runs a cycle-safe BFS (`MemoryGraphStore.get_dependents()`) flipping reachable `ACTIVE` dependents to `NEEDS_REVIEW`.
   - Retrieval attaches a `0.85` score penalty and forces `NEEDS_REVIEW - NOT VERIFIED` warnings into both `RetrievalResult.warnings` and the synthesized `answer`.
4. **Bounded Semantic Retrieval, Strict Entity Isolation & Absent-Entity Abstention (`MemoryRetriever.retrieve`):**
   - Combines normalized keyword overlap (stripping possessive `'s`) with bounded concept-to-attribute semantic matching (`runtime`/`interpreter`/`language`/`python` -> `python_version`/`base_runtime`/`runtime`; `version`/`release` -> `version`/`api_version`/`release`) without using any vector database or dense embeddings.
   - Provides cautious `lexical_fallback` on lifecycle states (e.g., `"Gateway Service was upgraded"`) with explicit `Partial Match (Not Specified)` warnings—never fabricating unstored attribute values.
   - Enforces longest exact-entity specificity (`Edge Router EU` excludes `Edge Router`), absent-entity abstention (`[]` on unknown or restricted target entities without falling back to unrelated entities or echoing `target_entity` in `low_relevance` metadata), broad multi-entity queries (`"Which services use Python?"`), and `NEEDS_REVIEW (Entity Ambiguity)` guards.
5. **6-Surface RBAC Enforcement (Demo Scope):**
   - Evaluates `allowed_roles` (`"all"`, `"admin"`, `"support_agent"`, `"devops_lead"`, `"compliance_auditor"`, `"security_admin"`, `"reviewer"`) **first** in retrieval, graph export (`/graph`), audit ledger (`/audit`), ingestion (`/ingest`), conflict resolution (`/resolve`), and verification (`/nodes/{node_id}/verify`).
   - Unauthorized retrieval hits are returned only as `[REDACTED]` `ACCESS_DENIED` entries (`node_id="[REDACTED]"`, `summary="[REDACTED - insufficient permissions]"`) and never reach the LLM synthesizer.
   - *Important Auth Distinction:* `caller_role` and `reviewer_id` are **client-supplied demo selectors, not authenticated identities** (no JWT/OIDC verification is implemented, and MemoryMesh does not claim production-ready authentication or universal zero-leakage).
6. **Hybrid Cloud LLM + Offline Fallback (`LLMAdapter`):**
   - Supports Google Gemini REST (configured default `GEMINI_MODEL=gemini-2.5-flash` in `memorymesh/config.py` and `.env.example`, authenticated via `x-goog-api-key` header), optional OpenAI fallback (`gpt-4o-mini`), and 100% offline deterministic mode (`_extract_locally()` + template synthesis).
   - Multi-entity anti-conflation instructions constrain Gemini synthesis to retrieved facts and preserve `NEEDS_REVIEW` / `[HISTORICAL ...]` annotations.
7. **Interactive 6-View Dashboard (`api/static/index.html`):**
   - Single-page vanilla HTML/CSS/JS + SVG app (zero external CDNs) featuring **Overview**, **Memory Explorer** (pan/zoom/filter SVG graph + claim ingestion), **Smart Retrieval** (4-bar score breakdown + exclusion traces), **Conflict Resolution** (side-by-side comparison + `403`/authorized resolution), **Access Control** (6-role matrix + non-destructive probes + audit filters), and **Benchmark Lab** (Structured vs. Raw-NL charts and transparency tables).

---

## 4. Technology Stack

| Layer | Technologies Used (Verified from `requirements.txt` & `pyproject.toml`) |
|---|---|
| **Language & Runtime** | Python `>= 3.10` (verified on Python `3.13.9` on macOS) |
| **API Backend** | FastAPI `>= 0.111.0`, Uvicorn `>= 0.30.0` (10 REST endpoints + `GET /`) |
| **Validation & Config** | Pydantic `>= 2.6.0`, `pydantic-settings >= 2.2.0`, `python-dotenv >= 1.0.0` |
| **Persistence & Graph** | SQLite (`sqlite3` with `BEGIN IMMEDIATE` transactions), NetworkX `>= 3.3` |
| **LLM HTTP Client** | `requests >= 2.31.0` (Gemini `x-goog-api-key` header REST & OpenAI REST) |
| **Frontend UI** | Vanilla HTML5, CSS3, ES6 JavaScript, inline SVG (zero external JS/CSS CDNs) |
| **Testing & Eval** | `pytest >= 8.0.0` (`227 passed`), `httpx >= 0.27.0`, stdlib TF-IDF baselines |

*Not used:* No vector databases, no dense embedding models, no external auth server, and no cloud hosting deployment.

---

## 5. Architecture & End-to-End Workflow

1. **Write Path (`POST /ingest` -> `MemoryEngine.ingest`):**
   - Authorizes caller role (`verified` requires `admin`; source authority tier validated; inaccessible target roles and restricted dependency links rejected with `HTTP 403` + `UNAUTHORIZED_INGEST` audit entry).
   - Parses claim into `(entity, attribute, value, context_scope)` directly, via deterministic `nl_parser` (`parse_nl=True` — including migration `old_value`/`new_value`, multi-claim support, and clarification on unresolved anaphoric/vague inputs), or via `LLMAdapter.extract_claim()`.
   - Executes conflict detection, same-scope write RBAC check, node/edge/audit persistence, and BFS `DEPENDS_ON` cascade inside a single atomic SQLite transaction.
2. **Read Path (`POST /query` -> `MemoryRetriever.retrieve`):**
   - Evaluates stored nodes through 5 sequential gates: **(1) RBAC -> (2) Temporal `[valid_from, valid_to)` -> (3) Reliability (`REJECTED`/`CONTESTED`) -> (4) Context Scope -> (5) Bounded Concept-to-Attribute Semantic & Lexical Scoring (`0.55 text + 0.20 context + 0.15 confidence + 0.10 recency`, `× 0.85` for `NEEDS_REVIEW`), Cautious Lifecycle Fallback, Strict Entity Isolation/Absent-Entity Abstention, & Ambiguity Filtering** (no vector database or dense embeddings).
   - Sends only authorized, selected nodes to `LLMAdapter.synthesize_answer()` and returns the grounded answer alongside `selected_memories`, `excluded_memories`, `warnings`, and `latency_ms`.

*(See [`architecture.md`](./architecture.md) for the full Mermaid diagram and endpoint-level flow.)*

---

## 6. AI & Model Details

- **Provider Selection (`memorymesh/config.py`):** Configured via `.env` / environment variables (`MEMORYMESH_LLM_MODE=auto|local|gemini|openai`). In `auto` mode: Gemini if `GEMINI_API_KEY` is non-empty, else OpenAI if `OPENAI_API_KEY` is non-empty, else `local`.
- **Google Gemini Integration (`memorymesh/llm_adapter.py`):**
  - Configured default model (`memorymesh/config.py` and `.env.example`): `gemini-2.5-flash` (overridable via `GEMINI_MODEL` environment variable; OpenAI fallback default: `gpt-4o-mini`).
  - Endpoint: `https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent`.
  - Authentication: `headers={"x-goog-api-key": self.settings.gemini_api_key}` (`timeout=12` seconds).
  - Extraction calls set `responseMimeType: "application/json"` and validate `"entity"`, `"attribute"`, `"value"` keys.
  - Synthesis prompts explicitly forbid attributing facts from one entity to another and require surfacing `[NEEDS_REVIEW - NOT VERIFIED]` and `[HISTORICAL ...]` caveats.
- **Resilient Local Fallback:** On any network error, HTTP failure, timeout, or invalid JSON, `_call_gemini()` returns `None` and `LLMAdapter` seamlessly falls back to `_extract_locally()` (deterministic regex rules) and template-grounded synthesis (`synthesize_answer()` / `_offline_fallback_answer()`).

---

## 7. Dataset & Synthetic Benchmark Results

**Evaluation Setup (`benchmarks/dataset.py`, `benchmarks/runner.py`, `benchmarks/naive_rag.py`):**
- **100 deterministic synthetic scenarios** (`benchmarks/scenarios_100.json`) across `6` categories (`20` `outdated_stale`, `20` `contradictory`, `15` `duplicate`, `15` `uncertain_unverified`, `15` `context_switching`, `15` `dependency_update`), including `25` cross-cutting RBAC scenarios.
- Isolated temporary SQLite database per scenario (`memorymesh_llm_mode='local'`).
- Independent stdlib-only TF-IDF cosine baselines (`NaiveRAGBaseline` and `MetadataRBACNaiveRAG`) with unsupported graph/audit/warning/conflict metrics explicitly reported as `NOT_SUPPORTED`.
- **Synthetic Limitation Disclaimer:** These benchmarks are **controlled synthetic tests** verifying deterministic rule correctness, temporal bounds, conflict actions, and RBAC isolation under local mode (`valid_from`, `depends_on_ids`, `allowed_roles`, and `as_of`/`context_filter` supplied in scenario metadata). They **do not** establish generalized real-world accuracy on noisy unseen corpora.

| Metric | Structured (`100` eval / `0` `NOT_SUPPORTED`) | Offline Raw-NL (`86` eval / `14` `NOT_SUPPORTED`) |
|---|---:|---:|
| **Retrieval Accuracy@k (Clean)** | **100.0%** *(Naive `13.0%` / Meta-RBAC `36.0%`)* | **100.0%** *(Naive `15.1%` / Meta-RBAC `40.7%`)* |
| **Raw Recall@k (Presence)** | **100.0%** | **100.0%** |
| **Abstention Accuracy** | **100.0%** | **100.0%** |
| **Conflict Precision / Recall / F1** | **100.0% / 100.0% / 100.0%** | **100.0% / 100.0% / 100.0%** |
| **Warning Compliance Rate** | **100.0%** | **100.0%** |
| **Historical Stale Item / Scenario Rate** | **0.0% / 0.0%** *(retrieved total: `33`)* | **0.0% / 0.0%** *(retrieved total: `28`)* |
| **Time-Travel Violation Rate** | **0.0%** | **0.0%** |
| **Cascade Unwarned Rate** | **0.0%** | **0.0%** |
| **Storage Duplicate Reduction** | **58.5%** | **58.5%** |
| **Retrieval / Public Duplicate Rate** | **0.0% / 0.0%** | **0.0% / 0.0%** |
| **RBAC Leakage (All 6 Surfaces)** | **0.0%** *(Naive answer leak `100.0%`)* | **0.0%** *(Naive answer leak `100.0%`)* |
| **Query Latency Mean / P50 / P95** | `0.130 / 0.138 / 0.210 ms` | `0.090 / 0.089 / 0.133 ms` |

- **Automated Test Verification:** **`227 passed`** (`python3 -m pytest -p no:cacheprovider -q`).
- **Frozen Independent Synthetic Held-Out Evaluation (`benchmarks/heldout_36.json`):**
  - Evaluated `36` synthetic scenarios (`9` categories × `4`) with disjoint entities and zero `memorymesh.*` imports in `benchmarks/heldout_dataset.py` (`SHA-256: 0ac292ec8eb321a09fcf1a5b7f317d83f1930baf5213fd6de9d7ca310b1d8815`), running in offline `local` mode (`MEMORYMESH_LLM_MODE=local`).
  - **Original Pre-Remediation Independent Result (`benchmarks/reports/heldout_benchmark_report.md`):** **`31/36` (`86.1%`)** clean correctness (vs. `7/36` / `19.4%` raw Naive RAG and `10/36` / `27.8%` raw Metadata-RBAC; `3/3` and `4/4` on capable subsets) and **`75.0%` (`3/4`)** RBAC zero-leakage rate (in `HO-29`, the requested `target_entity` appeared in a `low_relevance` exclusion detail string). Original frozen reports and dataset checksums remain preserved unchanged.
  - **Post-Hoc Remediation Observation (NOT an Independent Benchmark):** Separate from the `100%` development suite and `31/36` (`86.1%`) independent held-out result, a post-hoc check after targeted `retriever.py` fixes (`HO-09`, `HO-33`, `HO-29`) observed **`33/36`** (`3` remaining `nl_paraphrases` extraction failures). **Do not mix this non-independent post-hoc observation with the `100%` development suite or `31/36` independent held-out benchmark.** Both `scenarios_100.json` and `heldout_36.json` are controlled synthetic datasets and **must not be presented as real-world accuracy or universal zero-leakage**.
- **Live Gemini Verification:** Real Gemini extraction (`extract_claim`) and answer synthesis (`synthesize_answer`) verified interactively via `LLMAdapter` alongside local dashboard checks.

---

## 8. Innovation & Practical Impact

- **Beyond Append-Only RAG:** Treats AI memory as a governable lifecycle state machine rather than immutable text chunks—solving stale version bleed, rumor poisoning, context collisions, and silent downstream dependency invalidation at write time.
- **Auditability & Role-Scoped Governance:** Every state transition (`ADD_NEW`, `SUPERSEDE`, `REJECT`, `CONTEST`, `RESOLVE_CONTESTED`, `VERIFY_NODE`, `UNAUTHORIZED_*`) is persisted in an RBAC-filtered `audit_log` demonstrating role-scoped access enforcement for regulated finance, DevOps, and support workflows (with production JWT/OIDC identity verification still required before deployment).
- **Fail-Safe Hybrid Architecture:** Operates offline at sub-millisecond latency without external API keys while using Google Gemini (default `gemini-2.5-flash` via `GEMINI_MODEL`) for unstructured extraction and synthesis when configured.

---

## 9. Scalability & Feasibility

- **Current Prototype Footprint:** Runs locally with zero external infrastructure (built-in SQLite + single-process FastAPI synchronized via `threading.Lock`). Median query latency at 100-scenario scale is `0.138 ms` (`structured`) / `0.089 ms` (`raw_nl`).
- **Known Scaling Constraints:** `MemoryRetriever.retrieve()` calls `store.get_all_nodes()` for an $O(N)$ linear scan in Python, and SQLite's single-writer model targets single-node/demo workloads rather than distributed multi-writer production traffic.
- **Production Evolution Path:** Clean modular boundaries (`MemoryGraphStore`, `MemoryEngine`, `MemoryRetriever`) allow swapping SQLite for PostgreSQL/FTS5 + vector indexing (`pgvector` / Qdrant) inside Gate 5 while keeping Gates 1–4 and the transactional conflict state machine intact.

---

## 10. Current Limitations & Future Scope (Clearly Separated)

### Implemented Current Limitations
1. **No Vector Database or Dense Embeddings:** Retrieval uses normalized keyword overlap, bounded concept-to-attribute semantic matching (`runtime`/`version`), cautious lifecycle lexical fallback with partial-match warnings, and strict entity isolation—without vector databases or dense embeddings; open-domain synonyms outside the bounded concept table will not match lexically.
2. **Demo Identity Model (No Auth Layer):** `caller_role` and `reviewer_id` are client-supplied demo selectors, not authenticated identities (no JWT/OIDC verification, and no universal zero-leakage claim; the independent held-out suite scored `75.0%` / `3/4` RBAC zero-leakage pre-remediation).
3. **Offline Extractor Scope (`14` `NOT_SUPPORTED` Raw-NL Scenarios & `3` Held-Out `nl_paraphrases`):** Offline `_extract_locally()` handles migration/version-bump sentences and passive lifecycle states, but does not parse complex multi-clause prose, colloquial phrasings (e.g., `"moved X onto Y from Z"`), unpossessive attributes, or non-`env` context scopes (`region`/`channel`/`tier`), and has a known substring quirk matching `"Prod"` inside entity names (`"Prod Vault"`).
4. **Local Single-Node Deployment:** Runs locally on SQLite; no public cloud deployment or multi-tenant sharding.
5. **Synthetic Benchmark Coverage:** Validation rests on `227` automated tests, isolated browser testing, `100` controlled dev scenarios (`100.0%` structured; `86/86` offline Raw-NL + `14` `NOT_SUPPORTED`), and `36` frozen synthetic held-out scenarios (`31/36` = `86.1%` clean correctness & `75.0%` / `3/4` RBAC zero-leakage pre-remediation independent; `33/36` post-hoc remediation observation—NOT independent)—not benchmarked on noisy real-world corpora.

### Future Scope (Not Yet Implemented)
- Hybrid dense vector embeddings + SQLite FTS5 / indexed pre-filtering inside Gate 5 alongside exact-entity, temporal, and RBAC gates.
- JWT / OIDC authentication middleware mapping verified user claims to `caller_role` and `reviewer_id`.
- Richer offline NLP claim/scope extraction (fixing the `"Prod"` entity-name false positive and supporting multi-key scopes offline).
- Multi-reviewer quorum workflows, hierarchical RBAC policy inheritance, and multi-tenant PostgreSQL persistence.
