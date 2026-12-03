# MemoryMesh Task D Benchmark Report

- **Generated (UTC):** `2026-12-02T18:00:07.330479+00:00`
- **Dataset Version:** `1.0.0` (100 scenarios, 25 RBAC)

## Algorithm & Evaluation Transparency
- MemoryMesh performs structured claim extraction/ingestion, transactional conflict resolution (SUPERSEDE/REJECT/CONTEST/MODIFY/MERGE/COEXIST), temporal interval filtering [valid_from, valid_to), BFS dependency cascades (NEEDS_REVIEW), composite scoring (lexical+context+confidence+recency), and RBAC gating across retrieval, graph, and audit.
- Standard Naive RAG and Metadata-RBAC Naive RAG are independent stdlib-only append-only TF-IDF cosine baselines with newest-first tie-breaking; they perform no conflict resolution, deduplication, temporal filtering, context filtering, or warning generation, and explicitly mark graph & audit as NOT_SUPPORTED.
- Retrieval relevance accuracy@k is evaluated independently from warning compliance; baselines are never penalized for unsupported warning, graph, audit, or update-resolution capabilities.
- In DUP-13 and DUP-14, MemoryMesh merges restricted duplicates into 1 MemoryNode (emitting 1 redacted ACCESS_DENIED record), whereas Naive RAG stores and filters individual chunks (3 and 2 chunks).
- Offline Raw-NL evaluation runs deterministically with memorymesh_llm_mode='local' over the 86 empirically supported scenarios; the 14 complex prose/naming scenarios are reported as NOT_SUPPORTED.
- Synthetic Benchmark Limitation: All 100 scenarios are deterministic synthetic test cases created to verify rule accuracy, temporal intervals, conflict resolution, and RBAC isolation; benchmark scores do not establish general real-world production accuracy on unseen noisy text.
- Raw-NL Boundary: On the Raw-NL track (86 supported), claim extraction parses entity/attribute/value/context_scope from prose via _extract_locally(), while valid_from timestamps, depends_on_ids, is_modification flags, allowed_roles, and query as_of/context_filter remain supplied by scenario metadata (NL temporal/context parsing is evaluated separately in benchmarks/temporal_context_eval.py).
- Duplicate Metric Scope: retrieval_duplicate_rate includes unauthorized RBAC duplicate scenarios (where filtering yields 0 hits) in its denominator, whereas public_retrieval_duplicate_rate isolates public duplicate scenarios.

## Track: `structured` (100 evaluated, 0 NOT_SUPPORTED)

| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| Retrieval Accuracy@k (Clean) | 100.0% | 13.0% | 36.0% |
| Answerable Accuracy@k | 100.0% | 18.6% | 18.6% |
| Raw Recall@k (Presence) | 100.0% | 70.0% | 93.0% |
| Abstention Accuracy | 100.0% | 0.0% | 76.7% |
| Warning Compliance Rate | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Correction Rate Proxy | 100.0% | 12.5% | 12.5% |
| Conflict Precision (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Conflict Recall (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Conflict F1 (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Update Action Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Final Status Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Historical Stale Scenario Rate | 0.0% | 90.5% | 73.8% |
| Time-Travel Violation Rate | 0.0% | 100.0% | 50.0% |
| Cascade Unwarned Rate | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Storage Duplicate Reduction | 58.5% | 0.0% | 0.0% |
| Retrieval Duplicate Rate | 0.0% | 100.0% | 84.6% |
| Public Retrieval Duplicate Rate | 0.0% | 100.0% | 100.0% |
| RBAC Answer Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Selected Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Excluded Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Warnings Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Graph Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Audit Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Positive Control Retrieval | 100.0% | 32.0% | 32.0% |
| Predictive Calibration (Brier / ECE) | NOT_SUPPORTED | NOT_SUPPORTED | NOT_SUPPORTED |
| Latency Mean / P50 / P95 (ms) | 0.088 / 0.087 / 0.118 | 0.024 / 0.022 / 0.033 | 0.018 / 0.019 / 0.030 |

### Per-Category Accuracy@k (`structured`)

| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| context_switching | 100.0% | 0.0% | 13.3% |
| contradictory | 100.0% | 0.0% | 25.0% |
| dependency_update | 100.0% | 13.3% | 40.0% |
| duplicate | 100.0% | 73.3% | 93.3% |
| outdated_stale | 100.0% | 0.0% | 25.0% |
| uncertain_unverified | 100.0% | 0.0% | 26.7% |

### Baseline Breakdown & Evaluation Limitations (`structured`)

- **Standard Naive RAG (`13/100` clean hits, `87` failures):** Passed `13/70` answerable queries and `0/30` abstention queries; fails due to returning outdated/superseded chunks (historical stale scenario rate `90.5%`), cross-context leaks, unquarantined conflicts, and unauthorized answers (`100.0%` answer leakage).
- **Metadata-RBAC Naive RAG (`36/100` clean hits, `64` failures):** `23` of its `36` passing scenarios come from empty RBAC abstentions (`23/30` abstention accuracy), while on the remaining `77` non-abstention scenarios it passes `13/77` (`16.9%`; `13/70` on strictly answerable queries). On public duplicates without RBAC hiding, its duplicate rate is `100.0%` (vs `84.6%` overall when empty unauthorized RBAC queries stay in the denominator).
- **Limitations Scope:** Benchmark scenarios are synthetic and deterministic under `memorymesh_llm_mode='local'`; high structured scores reflect rule/engine consistency on benchmarked scenario patterns rather than general real-world production accuracy.

### Conflict & Resolution Outcome Metrics (`structured` — MemoryMesh)

_Zero-denominator convention: Overall/per-outcome metrics return 0.0 when denominator <= 0; category-wise metrics return null (N/A) when denominator == 0 (e.g. zero ground-truth support and zero predicted positives) and preserve 0.0 whenever a denominator > 0; unsupported baselines report NOT_SUPPORTED._

| Outcome (Action) | Conflict? | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contradiction (`contest`) | Yes | 11 | 11 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| supersession (`supersede`) | Yes | 37 | 37 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| rejection (`reject`) | Yes | 16 | 16 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| coexistence (`coexist`) | No | 15 | 15 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| modification (`modify`) | No | 6 | 6 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| merge_dedup (`merge`) | No | 27 | 27 | 0 | 0 | 100.0% | 100.0% | 100.0% |

### Conflict Detection by Category (`structured` — MemoryMesh)

| Category | Subsequent Events | Conflict Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| context_switching | 15 | 0 | 0 | 0 | 0 | N/A | N/A | N/A |
| contradictory | 21 | 21 | 21 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| dependency_update | 15 | 14 | 14 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| duplicate | 26 | 0 | 0 | 0 | 0 | N/A | N/A | N/A |
| outdated_stale | 20 | 15 | 15 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| uncertain_unverified | 15 | 14 | 14 | 0 | 0 | 100.0% | 100.0% | 100.0% |

### Provenance Confidence Diagnostic (`structured` — MemoryMesh)

_Note (`predictive_calibration_supported=false`, Brier=NOT_SUPPORTED, ECE=NOT_SUPPORTED): MemoryNode.confidence is a source-authority and corroboration trust heuristic, not a calibrated predictive probability. Therefore predictive_calibration_supported=false and Brier/ECE are NOT_SUPPORTED; this diagnostic reports observed node lifecycle outcomes grouped by SourceAuthority tier and provenance confidence band._

- **Sample Counts:** 231 ingested events deduplicated to 207 unique MemoryNodes.

| Source Authority Tier | Weight | Nodes | Mean Score | Active | Historical | Contested | Rejected | Needs Review | Active Survival Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `verified_system` | 1.00 | 112 | 0.9900 | 91 | 5 | 0 | 0 | 16 | 81.2% |
| `authenticated_user` | 0.85 | 14 | 0.8509 | 5 | 3 | 6 | 0 | 0 | 35.7% |
| `documentation` | 0.75 | 35 | 0.7560 | 7 | 27 | 0 | 1 | 0 | 20.0% |
| `chat_claim` | 0.50 | 17 | 0.5000 | 5 | 7 | 2 | 3 | 0 | 29.4% |
| `unverified_external` | 0.25 | 29 | 0.2500 | 2 | 7 | 8 | 12 | 0 | 6.9% |

| Provenance Confidence Band | Nodes | Mean Score | Active | Historical | Contested | Rejected | Needs Review | Active Survival Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.3)` | 29 | 0.2500 | 2 | 7 | 8 | 12 | 0 | 6.9% |
| `[0.3, 0.6)` | 17 | 0.5000 | 5 | 7 | 2 | 3 | 0 | 29.4% |
| `[0.6, 0.8)` | 34 | 0.7546 | 6 | 27 | 0 | 1 | 0 | 17.6% |
| `[0.8, 0.9)` | 15 | 0.8478 | 6 | 3 | 6 | 0 | 0 | 40.0% |
| `[0.9, 1.0]` | 112 | 0.9900 | 91 | 5 | 0 | 0 | 16 | 81.2% |

## Track: `raw_nl` (86 evaluated, 14 NOT_SUPPORTED)

| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| Retrieval Accuracy@k (Clean) | 100.0% | 15.1% | 40.7% |
| Answerable Accuracy@k | 100.0% | 22.8% | 22.8% |
| Raw Recall@k (Presence) | 100.0% | 66.3% | 91.9% |
| Abstention Accuracy | 100.0% | 0.0% | 75.9% |
| Warning Compliance Rate | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Correction Rate Proxy | 100.0% | 14.7% | 14.7% |
| Conflict Precision (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Conflict Recall (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Conflict F1 (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Update Action Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Final Status Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Historical Stale Scenario Rate | 0.0% | 88.9% | 72.2% |
| Time-Travel Violation Rate | 0.0% | 100.0% | 50.0% |
| Cascade Unwarned Rate | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Storage Duplicate Reduction | 58.5% | 0.0% | 0.0% |
| Retrieval Duplicate Rate | 0.0% | 100.0% | 84.6% |
| Public Retrieval Duplicate Rate | 0.0% | 100.0% | 100.0% |
| RBAC Answer Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Selected Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Excluded Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Warnings Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Graph Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Audit Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Positive Control Retrieval | 100.0% | 33.3% | 33.3% |
| Predictive Calibration (Brier / ECE) | NOT_SUPPORTED | NOT_SUPPORTED | NOT_SUPPORTED |
| Latency Mean / P50 / P95 (ms) | 0.085 / 0.085 / 0.122 | 0.022 / 0.021 / 0.034 | 0.018 / 0.021 / 0.031 |

### Per-Category Accuracy@k (`raw_nl`)

| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| context_switching | 100.0% | 0.0% | 20.0% |
| contradictory | 100.0% | 0.0% | 29.4% |
| dependency_update | 100.0% | 14.3% | 42.9% |
| duplicate | 100.0% | 73.3% | 93.3% |
| outdated_stale | 100.0% | 0.0% | 23.5% |
| uncertain_unverified | 100.0% | 0.0% | 30.8% |

### Baseline Breakdown & Evaluation Limitations (`raw_nl`)

- **Standard Naive RAG (`13/86` clean hits, `73` failures):** Passed `13/57` answerable queries and `0/29` abstention queries; fails due to returning outdated/superseded chunks (historical stale scenario rate `88.9%`), cross-context leaks, unquarantined conflicts, and unauthorized answers (`100.0%` answer leakage).
- **Metadata-RBAC Naive RAG (`35/86` clean hits, `51` failures):** `22` of its `35` passing scenarios come from empty RBAC abstentions (`22/29` abstention accuracy), while on the remaining `64` non-abstention scenarios it passes `13/64` (`20.3%`; `13/57` on strictly answerable queries). On public duplicates without RBAC hiding, its duplicate rate is `100.0%` (vs `84.6%` overall when empty unauthorized RBAC queries stay in the denominator).
- **Limitations Scope:** Benchmark scenarios are synthetic and deterministic under `memorymesh_llm_mode='local'`; high structured scores reflect rule/engine consistency on benchmarked scenario patterns rather than general real-world production accuracy.

### Conflict & Resolution Outcome Metrics (`raw_nl` — MemoryMesh)

_Zero-denominator convention: Overall/per-outcome metrics return 0.0 when denominator <= 0; category-wise metrics return null (N/A) when denominator == 0 (e.g. zero ground-truth support and zero predicted positives) and preserve 0.0 whenever a denominator > 0; unsupported baselines report NOT_SUPPORTED._

| Outcome (Action) | Conflict? | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| contradiction (`contest`) | Yes | 10 | 10 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| supersession (`supersede`) | Yes | 32 | 32 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| rejection (`reject`) | Yes | 13 | 13 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| coexistence (`coexist`) | No | 10 | 10 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| modification (`modify`) | No | 5 | 5 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| merge_dedup (`merge`) | No | 27 | 27 | 0 | 0 | 100.0% | 100.0% | 100.0% |

### Conflict Detection by Category (`raw_nl` — MemoryMesh)

| Category | Subsequent Events | Conflict Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| context_switching | 10 | 0 | 0 | 0 | 0 | N/A | N/A | N/A |
| contradictory | 18 | 18 | 18 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| dependency_update | 14 | 13 | 13 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| duplicate | 26 | 0 | 0 | 0 | 0 | N/A | N/A | N/A |
| outdated_stale | 17 | 13 | 13 | 0 | 0 | 100.0% | 100.0% | 100.0% |
| uncertain_unverified | 12 | 11 | 11 | 0 | 0 | 100.0% | 100.0% | 100.0% |

### Provenance Confidence Diagnostic (`raw_nl` — MemoryMesh)

_Note (`predictive_calibration_supported=false`, Brier=NOT_SUPPORTED, ECE=NOT_SUPPORTED): MemoryNode.confidence is a source-authority and corroboration trust heuristic, not a calibrated predictive probability. Therefore predictive_calibration_supported=false and Brier/ECE are NOT_SUPPORTED; this diagnostic reports observed node lifecycle outcomes grouped by SourceAuthority tier and provenance confidence band._

- **Sample Counts:** 201 ingested events deduplicated to 177 unique MemoryNodes.

| Source Authority Tier | Weight | Nodes | Mean Score | Active | Historical | Contested | Rejected | Needs Review | Active Survival Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `verified_system` | 1.00 | 91 | 0.9900 | 72 | 4 | 0 | 0 | 15 | 79.1% |
| `authenticated_user` | 0.85 | 14 | 0.8509 | 5 | 3 | 6 | 0 | 0 | 35.7% |
| `documentation` | 0.75 | 32 | 0.7566 | 7 | 24 | 0 | 1 | 0 | 21.9% |
| `chat_claim` | 0.50 | 17 | 0.5000 | 5 | 7 | 2 | 3 | 0 | 29.4% |
| `unverified_external` | 0.25 | 23 | 0.2500 | 2 | 4 | 8 | 9 | 0 | 8.7% |

| Provenance Confidence Band | Nodes | Mean Score | Active | Historical | Contested | Rejected | Needs Review | Active Survival Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.3)` | 23 | 0.2500 | 2 | 4 | 8 | 9 | 0 | 8.7% |
| `[0.3, 0.6)` | 17 | 0.5000 | 5 | 7 | 2 | 3 | 0 | 29.4% |
| `[0.6, 0.8)` | 31 | 0.7550 | 6 | 24 | 0 | 1 | 0 | 19.4% |
| `[0.8, 0.9)` | 15 | 0.8478 | 6 | 3 | 6 | 0 | 0 | 40.0% |
| `[0.9, 1.0]` | 91 | 0.9900 | 72 | 4 | 0 | 0 | 15 | 79.1% |

### Offline Raw-NL NOT_SUPPORTED (14)
- **STALE-08**: Multi-clause temporal prose falls back to attribute='fact' under offline _extract_locally().
- **STALE-13**: Unpossessive prose does not extract attribute='review_tier' in offline _extract_locally().
- **STALE-19**: Offline _extract_locally() matches 'Prod' in entity name 'Prod Vault' and injects context_scope={'env': 'prod'}.
- **CONTRA-07**: Multi-clause prose uses attribute='fact' offline instead of 'settlement_fee'.
- **CONTRA-09**: Offline _extract_locally() matches 'Prod' in entity name 'Prod Cluster' and injects context_scope={'env': 'prod'}.
- **CONTRA-13**: Unpossessive prose does not parse attribute='encryption_mode' under offline _extract_locally().
- **UNCERT-05**: Unpossessive rumor prose falls back to attribute='fact' offline.
- **UNCERT-10**: Initial prose rumors use attribute='fact' offline and miss CONTEST before e3.
- **CTX-07**: Offline _extract_locally() only extracts 'env' scopes, not 'region'.
- **CTX-08**: Offline _extract_locally() only extracts 'env' scopes, not 'channel'.
- **CTX-09**: Offline _extract_locally() only extracts 'env' scopes, not 'tier'.
- **CTX-10**: Multi-key context {'env', 'region'} is not extracted by offline _extract_locally().
- **CTX-11**: Multi-key context {'env', 'region'} is not extracted by offline _extract_locally().
- **DEP-06**: Multi-clause relocation sentence does not match _extract_locally() cleanly.
