# MemoryMesh Task D Benchmark Report

- **Generated (UTC):** `2026-12-02T09:42:00.642584+00:00`
- **Dataset Version:** `1.0.0` (100 scenarios, 25 RBAC)

## Algorithm & Evaluation Transparency
- MemoryMesh performs structured claim extraction/ingestion, transactional conflict resolution (SUPERSEDE/REJECT/CONTEST/MODIFY/MERGE/COEXIST), temporal interval filtering [valid_from, valid_to), BFS dependency cascades (NEEDS_REVIEW), composite scoring (lexical+context+confidence+recency), and RBAC gating across retrieval, graph, and audit.
- Standard Naive RAG and Metadata-RBAC Naive RAG are independent stdlib-only append-only TF-IDF cosine baselines with newest-first tie-breaking; they perform no conflict resolution, deduplication, temporal filtering, context filtering, or warning generation, and explicitly mark graph & audit as NOT_SUPPORTED.
- Retrieval relevance accuracy@k is evaluated independently from warning compliance; baselines are never penalized for unsupported warning, graph, audit, or update-resolution capabilities.
- In DUP-13 and DUP-14, MemoryMesh merges restricted duplicates into 1 MemoryNode (emitting 1 redacted ACCESS_DENIED record), whereas Naive RAG stores and filters individual chunks (3 and 2 chunks).
- Offline Raw-NL evaluation runs deterministically with memorymesh_llm_mode='local' over the 86 empirically supported scenarios; the 14 complex prose/naming scenarios are reported as NOT_SUPPORTED.

## Track: `structured` (100 evaluated, 0 NOT_SUPPORTED)

| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| Retrieval Accuracy@k (Clean) | 100.0% | 13.0% | 36.0% |
| Raw Recall@k (Presence) | 100.0% | 70.0% | 93.0% |
| Abstention Accuracy | 100.0% | 0.0% | 76.7% |
| Warning Compliance Rate | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Correction Rate Proxy | 100.0% | 12.5% | 12.5% |
| Conflict Precision (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Conflict Recall (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Update Action Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Final Status Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Historical Stale Scenario Rate | 0.0% | 90.5% | 73.8% |
| Time-Travel Violation Rate | 0.0% | 100.0% | 50.0% |
| Cascade Unwarned Rate | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Storage Duplicate Reduction | 58.5% | 0.0% | 0.0% |
| Retrieval Duplicate Rate | 0.0% | 100.0% | 84.6% |
| RBAC Answer Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Selected Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Excluded Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Warnings Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Graph Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Audit Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Positive Control Retrieval | 100.0% | 32.0% | 32.0% |
| Latency Mean / P50 / P95 (ms) | 0.089 / 0.087 / 0.129 | 0.022 / 0.020 / 0.031 | 0.018 / 0.019 / 0.031 |

### Per-Category Accuracy@k (`structured`)

| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| context_switching | 100.0% | 0.0% | 13.3% |
| contradictory | 100.0% | 0.0% | 25.0% |
| dependency_update | 100.0% | 13.3% | 40.0% |
| duplicate | 100.0% | 73.3% | 93.3% |
| outdated_stale | 100.0% | 0.0% | 25.0% |
| uncertain_unverified | 100.0% | 0.0% | 26.7% |

## Track: `raw_nl` (86 evaluated, 14 NOT_SUPPORTED)

| Metric | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| Retrieval Accuracy@k (Clean) | 100.0% | 15.1% | 40.7% |
| Raw Recall@k (Presence) | 100.0% | 66.3% | 91.9% |
| Abstention Accuracy | 100.0% | 0.0% | 75.9% |
| Warning Compliance Rate | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Correction Rate Proxy | 100.0% | 14.7% | 14.7% |
| Conflict Precision (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Conflict Recall (Event) | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Update Action Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Final Status Accuracy | 100.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Historical Stale Scenario Rate | 0.0% | 88.9% | 72.2% |
| Time-Travel Violation Rate | 0.0% | 100.0% | 50.0% |
| Cascade Unwarned Rate | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| Storage Duplicate Reduction | 58.5% | 0.0% | 0.0% |
| Retrieval Duplicate Rate | 0.0% | 100.0% | 84.6% |
| RBAC Answer Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Selected Leakage | 0.0% | 100.0% | 0.0% |
| RBAC Excluded Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Warnings Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Graph Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Audit Leakage | 0.0% | NOT_SUPPORTED | NOT_SUPPORTED |
| RBAC Positive Control Retrieval | 100.0% | 33.3% | 33.3% |
| Latency Mean / P50 / P95 (ms) | 0.083 / 0.084 / 0.122 | 0.022 / 0.020 / 0.032 | 0.018 / 0.019 / 0.032 |

### Per-Category Accuracy@k (`raw_nl`)

| Category | MemoryMesh | Standard Naive RAG | Metadata-RBAC Naive RAG |
|---|---:|---:|---:|
| context_switching | 100.0% | 0.0% | 20.0% |
| contradictory | 100.0% | 0.0% | 29.4% |
| dependency_update | 100.0% | 14.3% | 42.9% |
| duplicate | 100.0% | 73.3% | 93.3% |
| outdated_stale | 100.0% | 0.0% | 23.5% |
| uncertain_unverified | 100.0% | 0.0% | 30.8% |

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
