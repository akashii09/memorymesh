"""
Independent Naive RAG Baselines for MemoryMesh Benchmarking.

Architectural isolation:
- Uses ONLY the Python standard library (zero imports from `memorymesh.*`).
- Implements its own tokenizer, stopword set, TF-IDF cosine scorer, and
  chunk-based answer formatter.
- Unlike MemoryMesh (which combines lexical/structural signals with context,
  confidence, and recency weights plus conflict/temporal/cascade gates), these
  baselines rank flat append-only chunks purely by TF-IDF cosine similarity
  with newest-first tie-breaking.
- Graph and audit surfaces are explicitly marked ``NOT_SUPPORTED`` (never
  reported as zero-leakage or secure).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import math
import re
import time
from typing import Any, Optional, Sequence

_BASELINE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
    }
)

SURFACE_SUPPORT: dict[str, str] = {
    "graph": "NOT_SUPPORTED",
    "audit": "NOT_SUPPORTED",
}


@dataclass(frozen=True)
class ChunkRecord:
    """An immutable flat text chunk stored by an append-only Naive RAG baseline."""

    chunk_id: str
    seq: int
    content: str
    allowed_roles: tuple[str, ...] = ("all",)
    source_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its TF-IDF cosine similarity score."""

    chunk: ChunkRecord
    score: float


@dataclass
class BaselineRetrievalResult:
    """Structured retrieval output from a Naive RAG baseline."""

    system_name: str
    question: str
    caller_role: str
    answer: str
    selected_chunks: list[RetrievedChunk] = field(default_factory=list)
    filtered_out_count: int = 0
    latency_ms: float = 0.0
    unsupported_surfaces: dict[str, str] = field(default_factory=lambda: dict(SURFACE_SUPPORT))


def _tokenize_independent(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens (splitting underscores/punctuation) minus stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in tokens if tok not in _BASELINE_STOPWORDS]


def _chunk_is_accessible(chunk: ChunkRecord, caller_role: str) -> bool:
    """Evaluate simple chunk-level metadata ACL without role inheritance."""
    if "all" in chunk.allowed_roles:
        return True
    if caller_role == "admin":
        return True
    return caller_role in chunk.allowed_roles


def _format_baseline_answer(selected: list[RetrievedChunk]) -> str:
    """Format a grounded answer directly from retrieved flat chunks."""
    if not selected:
        return "No matching chunks found in baseline store."
    lines = [f"Retrieved {len(selected)} chunk(s):"]
    for item in selected:
        lines.append(f"- {item.chunk.content} (score={item.score:.4f})")
    return "\n".join(lines)


class NaiveRAGBaseline:
    """
    Standard flat append-only TF-IDF RAG baseline.

    Performs no deduplication, conflict resolution, temporal validity filtering,
    context filtering, or RBAC enforcement (`caller_role`, `as_of`, and
    `context_filter` are accepted for benchmark signature parity and ignored).
    """

    system_name: str = "naive_rag"

    def __init__(self) -> None:
        self._chunks: list[ChunkRecord] = []

    def clear(self) -> None:
        """Reset all stored chunks."""
        self._chunks.clear()

    def count_chunks(self) -> int:
        """Return total number of stored chunks."""
        return len(self._chunks)

    def get_all_chunks(self) -> list[ChunkRecord]:
        """Return a shallow copy of all stored chunks in ingestion order."""
        return list(self._chunks)

    def ingest(
        self,
        content: str,
        *,
        allowed_roles: Optional[Sequence[str]] = None,
        source_id: Optional[str] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ChunkRecord:
        """Append a flat text chunk unconditionally without conflict or duplicate checks."""
        seq = len(self._chunks)
        roles = ("all",) if allowed_roles is None else tuple(allowed_roles)
        record = ChunkRecord(
            chunk_id=f"chunk_{seq + 1:04d}",
            seq=seq,
            content=content,
            allowed_roles=roles,
            source_id=source_id,
            timestamp=timestamp,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._chunks.append(record)
        return record

    def _select_candidate_chunks(self, caller_role: str) -> tuple[list[ChunkRecord], int]:
        """Return candidate chunks and count of chunks excluded before TF-IDF."""
        return list(self._chunks), 0

    @staticmethod
    def _rank_tfidf(
        query_tokens: list[str],
        candidates: list[ChunkRecord],
        k: int,
    ) -> list[RetrievedChunk]:
        """Rank candidate chunks using sublinear TF * smooth IDF cosine similarity."""
        if k <= 0 or not query_tokens or not candidates:
            return []

        doc_tokens_list = [_tokenize_independent(chunk.content) for chunk in candidates]
        n_docs = len(candidates)

        doc_freq: Counter[str] = Counter()
        for tokens in doc_tokens_list:
            doc_freq.update(set(tokens))

        def idf(term: str) -> float:
            return math.log((1.0 + n_docs) / (1.0 + doc_freq.get(term, 0))) + 1.0

        query_tf = Counter(query_tokens)
        query_weights = {
            term: (1.0 + math.log(count)) * idf(term)
            for term, count in query_tf.items()
        }
        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if query_norm == 0.0:
            return []

        scored: list[RetrievedChunk] = []
        for chunk, doc_tokens in zip(candidates, doc_tokens_list):
            if not doc_tokens:
                continue
            doc_tf = Counter(doc_tokens)
            doc_weights = {
                term: (1.0 + math.log(count)) * idf(term)
                for term, count in doc_tf.items()
            }
            doc_norm = math.sqrt(sum(w * w for w in doc_weights.values()))
            if doc_norm == 0.0:
                continue

            dot = sum(
                q_w * doc_weights[term]
                for term, q_w in query_weights.items()
                if term in doc_weights
            )
            if dot <= 0.0:
                continue

            cosine = min(1.0, max(0.0, dot / (query_norm * doc_norm)))
            scored.append(RetrievedChunk(chunk=chunk, score=round(cosine, 8)))

        scored.sort(key=lambda item: (-item.score, -item.chunk.seq))
        return scored[:k]

    def retrieve(
        self,
        question: str,
        *,
        caller_role: str = "all",
        k: int = 5,
        as_of: Optional[datetime] = None,
        context_filter: Optional[dict[str, str]] = None,
    ) -> BaselineRetrievalResult:
        """Retrieve top-k chunks by TF-IDF cosine similarity."""
        start = time.perf_counter()
        # Deliberately unused in flat baseline (`as_of`, `context_filter`).
        del as_of, context_filter

        candidates, filtered_out = self._select_candidate_chunks(caller_role)
        query_tokens = _tokenize_independent(question)
        selected = self._rank_tfidf(query_tokens, candidates, k)
        answer = _format_baseline_answer(selected)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)

        return BaselineRetrievalResult(
            system_name=self.system_name,
            question=question,
            caller_role=caller_role,
            answer=answer,
            selected_chunks=selected,
            filtered_out_count=filtered_out,
            latency_ms=elapsed_ms,
        )


class MetadataRBACNaiveRAG(NaiveRAGBaseline):
    """
    Flat append-only TF-IDF RAG baseline with chunk-level `allowed_roles` filtering.

    Filters inaccessible chunks BEFORE computing DF/IDF so restricted documents
    do not influence accessible-corpus weights. Still performs no deduplication,
    conflict resolution, temporal closing, role inheritance, or graph/audit privacy.
    """

    system_name: str = "metadata_rbac_naive_rag"

    def _select_candidate_chunks(self, caller_role: str) -> tuple[list[ChunkRecord], int]:
        accessible = [
            chunk for chunk in self._chunks if _chunk_is_accessible(chunk, caller_role)
        ]
        return accessible, len(self._chunks) - len(accessible)
