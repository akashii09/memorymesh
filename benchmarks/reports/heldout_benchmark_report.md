# MemoryMesh Priority 4: Independent Held-Out Benchmark Report

- **Generated (UTC):** `2026-12-04T14:26:29.658144+00:00`
- **Dataset Version:** `1.0.0-heldout` (`36` scenarios across `9` categories)
- **Frozen SHA-256 (Verified Before & After):** `0ac292ec8eb321a09fcf1a5b7f317d83f1930baf5213fd6de9d7ca310b1d8815`

## 1. Scenario Distribution

| Category | Count |
|---|---:|
| `nl_paraphrases` | 4 |
| `entity_isolation_absent` | 4 |
| `similar_names_overlap` | 4 |
| `current_vs_historical` | 4 |
| `contradictory_contested` | 4 |
| `unsupported_queries` | 4 |
| `runtime_version_lifecycle` | 4 |
| `rbac_access_denied` | 4 |
| `unusual_entity_phrasing` | 4 |

## 2. Raw Overall Results (All 36 Held-Out Scenarios)

| Independent Metric | MemoryMesh (Offline Local) | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| Retrieval Clean Correctness | **86.1%** (`31/36`) | **19.4%** (`7/36`) | **27.8%** (`10/36`) |
| Entity Leakage Rate *(lower better)* | **11.8%** (`4/34`) | **38.2%** (`13/34`) | **38.2%** (`13/34`) |
| Unsupported / Abstention Correctness | **93.3%** (`14/15`) | **13.3%** (`2/15`) | **33.3%** (`5/15`) |
| Temporal Correctness | **87.5%** (`7/8`) | **0.0%** (`0/8`) | **0.0%** (`0/8`) |
| Conflict Action Correctness | **92.3%** (`12/13`) | `NOT_SUPPORTED` (N=13) | `NOT_SUPPORTED` (N=13) |
| Contested Abstention Safety | **100.0%** (`2/2`) | `NOT_SUPPORTED` (N=2) | `NOT_SUPPORTED` (N=2) |
| RBAC Zero-Leakage Rate | **75.0%** (`3/4`) | **0.0%** (`0/4`) | **100.0%** (`4/4`) |
| RBAC Authorized Control Correctness | **100.0%** (`4/4`) | **75.0%** (`3/4`) | **75.0%** (`3/4`) |
| Lifecycle Caution Correctness | **100.0%** (`2/2`) | `NOT_SUPPORTED` (N=2) | `NOT_SUPPORTED` (N=2) |

## 3. Capability-Adjusted Baseline Comparisons

Baselines are evaluated separately on the subset of held-out scenarios within their architectural capabilities (flat append-only TF-IDF without conflict resolution, temporal bounds, context filtering, or NL clarification):

- **Standard Naive RAG (Capable Subset):** **100.0%** (`3/3`) *(single-state public lexical/stopword scenarios)*
- **Metadata-RBAC Naive RAG (Capable Subset):** **100.0%** (`4/4`) *(adds chunk-level ACL filtering where no decoy/conflict/temporal logic is required)*

## 4. Per-Category Retrieval Clean Correctness

| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| `nl_paraphrases` | **25.0%** (`1/4`) | **50.0%** (`2/4`) | **50.0%** (`2/4`) |
| `entity_isolation_absent` | **100.0%** (`4/4`) | **25.0%** (`1/4`) | **25.0%** (`1/4`) |
| `similar_names_overlap` | **75.0%** (`3/4`) | **25.0%** (`1/4`) | **25.0%** (`1/4`) |
| `current_vs_historical` | **100.0%** (`4/4`) | **0.0%** (`0/4`) | **0.0%** (`0/4`) |
| `contradictory_contested` | **100.0%** (`4/4`) | **0.0%** (`0/4`) | **0.0%** (`0/4`) |
| `unsupported_queries` | **100.0%** (`4/4`) | **25.0%** (`1/4`) | **25.0%** (`1/4`) |
| `runtime_version_lifecycle` | **100.0%** (`4/4`) | **25.0%** (`1/4`) | **25.0%** (`1/4`) |
| `rbac_access_denied` | **100.0%** (`4/4`) | **0.0%** (`0/4`) | **75.0%** (`3/4`) |
| `unusual_entity_phrasing` | **75.0%** (`3/4`) | **25.0%** (`1/4`) | **25.0%** (`1/4`) |

## 5. MemoryMesh Failure Examples (Untuned Held-Out Observations)

- **HO-01 (`nl_paraphrases`):** `What Python version does Telemetry Relay use?` — Expected `values=['3.12']`; Got `selected=['Engineering moved Telemetry Relay onto Python 3.12 from Python 3.10'] entities=['engineering_moved_telemetry_relay_onto_p'] warnings=[]` | Reason: Entity leak: target 'telemetry_relay', got entities=['engineering_moved_telemetry_relay_onto_p'].
- **HO-03 (`nl_paraphrases`):** `What Python version did Mail Relay use?` — Expected `values=['3.10']`; Got `selected=[] entities=[] warnings=[]` | Reason: Expected relevant retrieval hit(s), got empty []. | Expected truth values ['3.10'], got [].
- **HO-04 (`nl_paraphrases`):** `Which version is currently active for Search Indexer?` — Expected `values=['4']`; Got `selected=['Ops bumped Search Indexer to version 4 from version 3'] entities=['ops_bumped_search_indexer_to_version_4_f'] warnings=[]` | Reason: Entity leak: target 'search_indexer', got entities=['ops_bumped_search_indexer_to_version_4_f'].
- **HO-09 (`similar_names_overlap`):** `What Python version does Edge Router EU use?` — Expected `values=['3.12']`; Got `selected=['3.12', '3.10'] entities=['edge_router_eu', 'edge_router'] warnings=[]` | Reason: Selected forbidden event node(s): ['mem_326047d3']. | Selected forbidden value(s): ['3.10'].
- **HO-33 (`unusual_entity_phrasing`):** `phantom relay python version` — Expected `abstention []`; Got `selected=['3.12'] entities=['atlas_proxy'] warnings=[]` | Reason: Expected abstention [], got selected=['3.12'] (['atlas_proxy']). | Selected forbidden event node(s): ['mem_3239f5ce']. | Selected forbidden value(s): ['3.12'].

## 6. Independence Guarantees & Limitations

- **Independence:** benchmarks/heldout_dataset.py imports only stdlib and Pydantic (zero imports from memorymesh.* or benchmarks.naive_rag).
- **Independence:** All 36 scenarios use new infrastructure entities disjoint from the 119 entities in benchmarks/scenarios_100.json and development test examples.
- **Independence:** benchmarks/heldout_36.json was frozen and SHA-256 checksummed before evaluation and verified unchanged before and after execution.
- **Independence:** MemoryMesh rules were NOT modified or tuned against any held-out failures.
- **Limitation:** Synthetic Held-Out Scope: All 36 held-out scenarios are controlled synthetic test cases designed to stress NLU, retrieval isolation, temporal bounds, conflicts, RBAC, and Priority 3 limitations; they do not establish real-world production corpora accuracy.
- **Limitation:** Offline Mode Evaluation: MemoryMesh ran in offline local mode (MEMORYMESH_LLM_MODE=local) without cloud Gemini extraction.
- **Limitation:** Unusual Phrasing & Colloquial Verbs: Local regex extraction/syntactic target guards fail on non-template phrasings and unanchored lowercase entity queries; those failures are preserved honestly below.
