# MemoryMesh — System Architecture & Data Flow

This document describes the **implemented** architecture of MemoryMesh, verified directly against `api/app.py`, `memorymesh/*`, and `api/static/index.html`.

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TB
    UI["Web Dashboard SPA (api/static/index.html)<br/>6 Views · Inline SVG Graph · Client-Supplied Demo Role Selector"]
    API["FastAPI Backend (api/app.py)<br/>threading.Lock · GET / + 10 REST Endpoints"]

    subgraph Core["MemoryMesh Core Engine (memorymesh/)"]
        CFG["Settings Loader (config.py)<br/>Reads .env / Env Vars · Mode: auto | gemini | openai | local"]
        LLM["LLMAdapter (llm_adapter.py)<br/>1. Gemini REST (x-goog-api-key header, gemini-2.5-flash default via GEMINI_MODEL)<br/>2. OpenAI REST (gpt-4o-mini fallback)<br/>3. Offline Local Parser (migrations, multi-claim, templates)"]
        NLP["NL Parser (nl_parser.py)<br/>Grounded Temporal & Scope Parsing · Migration & Anaphora Clarification"]
        ENG["MemoryEngine (engine.py)<br/>Write RBAC · 7 Conflict Actions<br/>Corroboration Math · BFS NEEDS_REVIEW Cascade"]
        RET["MemoryRetriever (retriever.py)<br/>5 Sequential Gates · Bounded Concept-Attribute Match<br/>Strict Entity Isolation & Absent-Entity Abstention (No Vector DB)"]
        STR["MemoryGraphStore (store.py)<br/>BEGIN IMMEDIATE Transactions · NetworkX Export · Audit Scrubbing"]
    end

    DB[("SQLite Database<br/>memory_nodes · memory_edges · audit_log")]
    EXT_G["Google Gemini API<br/>(generativelanguage.googleapis.com)"]
    BENCH["Benchmark & Held-Out Suites (benchmarks/)<br/>100 Dev Scenarios · Frozen 36 Held-Out · TF-IDF Baselines"]

    UI <-->|"HTTP / JSON (caller_role, reviewer_id)"| API
    API --> ENG
    API --> RET
    API --> STR
    API -->|"GET /benchmarks/report (read-only)"| BENCH
    CFG --> LLM
    ENG --> NLP
    ENG --> LLM
    ENG --> STR
    RET --> NLP
    RET --> LLM
    RET --> STR
    LLM -.->|"HTTPS POST (falls back locally on error)"| EXT_G
    STR <-->|"SQLite CRUD & Transactions"| DB
```

---

## 2. Write / Ingestion Workflow (`POST /ingest` -> `MemoryEngine.ingest`)

1. **Request Validation (`api/app.py`):** Pydantic `IngestRequest` validates non-blank `content`, `source_id`, `caller_role`, enum `SourceAuthority` (`source_type`), and optional ISO timestamps.
2. **Pre-Transaction Authorization (`_authorize_ingest_request`):**
   - Rejects `verified=True` or `verified_system` writes for non-`admin` callers (`HTTP 403`, logged as `UNAUTHORIZED_INGEST`).
   - Enforces authority tier caps per role (`support_agent`/`all`/`public` -> `chat_claim`, `unverified_external`; elevated non-admin roles -> up to `authenticated_user`).
   - Validates `depends_on_ids` exist and are accessible to `caller_role` (`HTTP 403` if restricted).
3. **Structured Extraction (Outside DB Lock):**
   - If `(entity, attribute, value, context_scope)` are provided, uses them directly.
   - If `parse_nl=True`, runs `nl_parser.extract_nl_claim()` cleanly—extracting migration `old_value`/`new_value` pairs and historical context, while rejecting unanchored relative dates, vague temporal/context phrasing, or unresolved anaphoric subjects (e.g., `"The previous deployment..."` without context) with `HTTP 400` clarification prompts. Multi-claim extraction is also supported via `extract_nl_claims()`.
   - Otherwise calls `LLMAdapter.extract_claim()` (Gemini `x-goog-api-key` -> OpenAI -> offline `_extract_locally()` with migration, version-bump, and passive lifecycle support).
4. **Atomic Transaction (`store.transaction()` -> `BEGIN IMMEDIATE`):**
   - Queries existing `ACTIVE`, `CONTESTED`, and `NEEDS_REVIEW` candidates for `(entity, attribute)`.
   - Checks `_authorize_same_scope_write()` to block overwriting or role-widening existing restricted nodes (`HTTP 403`).
   - Evaluates the `7` resolution actions (`ADD_NEW`, `COEXIST`, `MERGE`, `MODIFY`, `SUPERSEDE`, `REJECT`, `CONTEST`).
   - Persists node updates, semantic `MemoryEdge` rows (`SUPERSEDES`, `CONTRADICTS`, `MODIFIES`, `COEXISTS_WITH`, `CORROBORATES`, `DEPENDS_ON`), and `audit_log` entries atomically (rolling back cleanly on error, such as out-of-order `valid_from`).
   - On `SUPERSEDE` or `MODIFY`, executes BFS (`get_dependents()`) across incoming `DEPENDS_ON` edges to mark reachable `ACTIVE` child nodes as `NEEDS_REVIEW`.
5. **Response Redaction:** Returns only affected nodes, edges, and cascade alerts visible to `caller_role`.

---

## 3. Read / Retrieval Workflow (`POST /query` -> `MemoryRetriever.retrieve`)

Every node returned by `store.get_all_nodes()` passes sequentially through **5 strict gates**:

1. **Gate 1 — RBAC Security Filter (First Gate):** Checks `node.is_accessible_to(caller_role)`. Denied nodes produce `[REDACTED]` `ExcludedMemory` records (`reason="access_denied"`) and never enter downstream scoring, conflict warnings, or LLM prompts.
2. **Gate 2 — Temporal Interval Filter:** Checks half-open validity `[valid_from, valid_to)` against `as_of` (or `now`), excluding future records as `NOT_YET_VALID` and closed records as `HISTORICAL_OUTDATED` (unless `historical_mode=True` via `"previously"` with `auto_parse_nl=True`).
3. **Gate 3 — Reliability / Quarantine Filter:** Excludes `REJECTED` (`REJECTED_LOW_AUTHORITY`) and `CONTESTED` (`CONTESTED_CONFLICT`), recording a `Conflict Alert` only if authorized, context-compatible, and lexically relevant.
4. **Gate 4 — Context Scope Filter:** Excludes nodes whose `context_scope` conflicts with `context_filter` on any shared key (`CONTEXT_MISMATCH`).
5. **Gate 5 — Bounded Semantic/Lexical Scoring, Strict Entity Isolation, & Ambiguity Guard (No Vector DB or Dense Embeddings):**
   - Computes normalized lexical overlap (stripping possessive `'s`) plus bounded concept-to-attribute semantic matching (`runtime`/`interpreter`/`language`/`python` -> `python_version`/`base_runtime`/`runtime`; `version`/`release` -> `version`/`api_version`/`release`; `+0.25` non-lexical bonus, `+0.08` current-state bonus), plus cautious `lexical_fallback` on lifecycle states (`upgraded`, `migrated`, etc.) that attaches `Partial Match (Not Specified)` warnings rather than fabricating missing values.
   - Composite score: `final_score = 0.55*text_score + 0.20*context_bonus + 0.15*confidence + 0.10*recency_score` (`× 0.85` penalty if `NEEDS_REVIEW`).
   - **Strict Entity Isolation & Absent-Entity Abstention:** Applies longest exact-entity phrase specificity (`_matches_exact_entity` pruning subsumed prefix entities like `Edge Router` when `Edge Router EU` matches) and target-entity / distinguishing-subject guards (`_extract_query_target_entity`, `_matches_target_entity`). If a specific requested entity has no accessible/valid memory, MemoryMesh returns `[]` without echoing `target_entity` in `low_relevance` exclusion metadata and never falls back to another entity.
   - **Ambiguity Guard:** If no exact entity phrase matched and a singular query hits conflicting values across shared partial entity tokens, emits `NEEDS_REVIEW (Entity Ambiguity)`.
   - Top-`k` selected nodes go to `LLMAdapter.synthesize_answer()` (Gemini / OpenAI / deterministic fallback) and return full explainability metadata (`selected_memories`, `excluded_memories`, `warnings`, `latency_ms`).

---

## 4. Governance, Audit, & Graph Endpoints

- **`GET /graph` & `GET /stats`:** Compute RBAC-filtered nodes, edges (hiding any edge touching an inaccessible endpoint), and summary metrics for `caller_role`.
- **`GET /audit`:** Returns newest-first `audit_log` rows filtered so non-admin callers never see unauthorized nodes, edge endpoints, or restricted values (`[REDACTED]`).
- **`GET /conflicts` & `POST /resolve` & `POST /nodes/{id}/verify`:** Group accessible `CONTESTED` claims, allowlisted reviewer check (`admin`, `compliance_auditor`, `reviewer`), atomically promote the winning claim (`active`) and archive losers (`historical` + `SUPERSEDES` + BFS `NEEDS_REVIEW`), or verify `NEEDS_REVIEW` nodes back to `active`.
- **Important Deployment & Auth Scope:** The current system runs locally on single-node SQLite. `caller_role` and `reviewer_id` are **client-supplied demo selectors, not authenticated identities**, used only to exercise RBAC policy enforcement locally. MemoryMesh does **not** provide production-ready authentication and must be backed by JWT/OIDC identity verification before multi-user production deployment.

---

## 5. Evaluation & Security Scope Disclosures

- **Synthetic Development Benchmark (`benchmarks/scenarios_100.json`):** `100.0%` clean retrieval accuracy (`100/100` structured; `86/86` supported offline Raw-NL with `14` `NOT_SUPPORTED`) and `0.0%` leakage across its `25` synthetic RBAC scenarios (`benchmarks/reports/benchmark_report.json`).
- **Frozen Independent Held-Out Benchmark (`benchmarks/heldout_36.json`):** **`31/36` (`86.1%`)** clean retrieval correctness and **`75.0%` (`3/4` scenarios)** RBAC zero-leakage rate in the preserved pre-remediation evaluation (`benchmarks/reports/heldout_benchmark_report.md` and `heldout_benchmark_report.public.json`, where `HO-29` echoed `target_entity` in `low_relevance` exclusion detail).
- **Post-Hoc Remediation Observation (Non-Independent):** A subsequent check after targeted fixes in `memorymesh/retriever.py` (`HO-09`, `HO-33`, `HO-29`) observed `33/36` (`3` `nl_paraphrases` extraction failures remaining). This is a **non-independent post-hoc observation**, never equivalent to or mixed with the `100%` development suite or `31/36` (`86.1%`) independent held-out result.
- **No Universal Zero-Leakage Claim:** Controlled synthetic benchmarks validate deterministic rule behavior under offline local mode (`MEMORYMESH_LLM_MODE=local`); they do not establish generalized real-world accuracy or universal zero-leakage.
