"""
Context-Aware & Explainable Retriever for MemoryMesh.

Sits between MemoryGraphStore and LLMAdapter to answer questions safely:
1. RBAC Gate (runs FIRST — never leaks unauthorized metadata or content).
2. Temporal Interval Gate (consistent [valid_from, valid_to) time-travel).
3. Reliability Gate (excludes REJECTED and CONTESTED nodes, warns on relevant conflicts).
4. Context Scope Gate (excludes conflicting scopes, supports partial context matches).
5. Transparent Scoring (text relevance + context match + confidence + updated_at recency).
6. Resilient Synthesis (calls LLMAdapter, falls back offline if synthesis fails).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import re
import time
from typing import Optional

from pydantic import BaseModel, Field

from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import MemoryNode, MemoryStatus, utc_now
from memorymesh.store import MemoryGraphStore

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "current",
        "currently",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)

NEEDS_REVIEW_PENALTY = 0.85


class ExclusionReason(str, Enum):
    """Machine-readable reason why a candidate memory was excluded from selection."""

    ACCESS_DENIED = "access_denied"
    HISTORICAL_OUTDATED = "historical_outdated"
    NOT_YET_VALID = "not_yet_valid"
    REJECTED_LOW_AUTHORITY = "rejected_low_authority"
    CONTESTED_CONFLICT = "contested_conflict"
    CONTEXT_MISMATCH = "context_mismatch"
    LOW_RELEVANCE = "low_relevance"


class ScoredMemory(BaseModel):
    """A selected memory together with its transparent scoring breakdown."""

    node: MemoryNode
    final_score: float
    text_score: float
    context_bonus: float
    recency_score: float
    warning: Optional[str] = None


class ExcludedMemory(BaseModel):
    """
    Audit record for a memory that was filtered out during retrieval.
    When reason is ACCESS_DENIED, all identifying details are strictly redacted.
    """

    node_id: str
    summary: str
    status: str
    reason: ExclusionReason
    detail: str


class RetrievalResult(BaseModel):
    """Complete explainable output returned by MemoryRetriever.retrieve()."""

    question: str
    caller_role: str
    as_of: datetime
    context_filter: Optional[dict[str, str]] = None
    answer: str
    selected_memories: list[ScoredMemory] = Field(default_factory=list)
    excluded_memories: list[ExcludedMemory] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class MemoryRetriever:
    """Performs permissioned, temporal, context-aware, explainable retrieval."""

    def __init__(
        self,
        store: MemoryGraphStore,
        llm_adapter: Optional[LLMAdapter] = None,
    ) -> None:
        self.store = store
        self.llm = llm_adapter or LLMAdapter()

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        """Extract normalized keyword tokens, splitting snake_case and punctuation."""
        raw_tokens = re.findall(r"[a-z0-9]+", text.lower().replace("_", " "))
        return {t for t in raw_tokens if t and t not in _STOP_WORDS}

    @classmethod
    def _text_relevance(cls, query_tokens: set[str], node: MemoryNode) -> float:
        """
        Compute lexical relevance (0.0 to 1.0) between query tokens and a MemoryNode.
        Combines query-term coverage with a bonus for matching entity/attribute tokens.
        """
        if not query_tokens:
            return 0.0

        node_tokens = (
            cls._tokenize(node.content)
            | cls._tokenize(node.entity)
            | cls._tokenize(node.attribute)
            | cls._tokenize(node.value)
        )
        if not node_tokens:
            return 0.0

        overlap = query_tokens & node_tokens
        if not overlap:
            return 0.0

        coverage = len(overlap) / len(query_tokens)
        entity_attr_tokens = cls._tokenize(node.entity) | cls._tokenize(node.attribute)
        structural_hits = len(query_tokens & entity_attr_tokens)
        structural_bonus = 0.15 * min(1.0, structural_hits / max(1, len(entity_attr_tokens)))

        return round(min(1.0, coverage + structural_bonus), 4)

    @staticmethod
    def _has_context_conflict(
        node_scope: dict[str, str],
        context_filter: Optional[dict[str, str]],
    ) -> bool:
        """
        Return True if any shared key between node_scope and context_filter disagrees.
        Allows partial context matching when non-conflicting keys overlap or extend.
        """
        if not context_filter or not node_scope:
            return False
        return any(
            key in context_filter and context_filter[key] != value
            for key, value in node_scope.items()
        )

    @staticmethod
    def _context_bonus(
        node_scope: dict[str, str],
        context_filter: Optional[dict[str, str]],
    ) -> float:
        """Score how well node_scope aligns with context_filter (exact > partial > unscoped)."""
        if not context_filter or not node_scope:
            return 0.5
        if node_scope == context_filter:
            return 1.0
        matched_keys = sum(1 for k, v in context_filter.items() if node_scope.get(k) == v)
        if matched_keys > 0:
            return round(0.75 + 0.20 * (matched_keys / len(context_filter)), 4)
        return 0.5

    @staticmethod
    def _recency_score(node: MemoryNode, reference_time: datetime) -> float:
        """
        Compute freshness from node.updated_at (not valid_from, which is domain validity time).
        Returns a score in (0.0, 1.0], decaying smoothly over a 30-day half-scale.
        """
        age_seconds = max(0.0, (reference_time - node.updated_at).total_seconds())
        age_days = age_seconds / 86400.0
        return round(1.0 / (1.0 + age_days / 30.0), 4)

    @staticmethod
    def _offline_fallback_answer(
        selected_nodes: list[MemoryNode],
        safe_excluded_count: int,
        review_warnings: list[str],
    ) -> str:
        """Deterministic offline summary used if LLMAdapter synthesis fails."""
        if not selected_nodes:
            return "No currently valid, authorized memory answers this question."

        lines = [
            f"Offline retrieval summary ({len(selected_nodes)} memory record(s)):"
        ]
        for node in selected_nodes:
            prefix = "[NEEDS_REVIEW - NOT VERIFIED] " if node.status == MemoryStatus.NEEDS_REVIEW else ""
            lines.append(
                f"- {prefix}{node.content} (confidence={node.confidence:.2f}, "
                f"source={node.provenance.source_type.value})"
            )
        if safe_excluded_count:
            lines.append(
                f"Note: {safe_excluded_count} outdated/rejected/contested record(s) were excluded."
            )
        for warning in review_warnings:
            lines.append(f"Warning: {warning}")
        return "\n".join(lines)

    def retrieve(
        self,
        question: str,
        caller_role: str = "all",
        as_of: Optional[datetime] = None,
        context_filter: Optional[dict[str, str]] = None,
        k: int = 5,
    ) -> RetrievalResult:
        """
        Retrieve top-k authorized, temporally valid, context-compatible memories
        alongside a complete Explainability Trace and grounded answer.
        """
        start_time = time.perf_counter()
        target_time = as_of or utc_now()
        freshness_ref = utc_now()
        query_tokens = self._tokenize(question)

        # Handle empty / stop-word-only queries safely without leaking or crashing
        if not query_tokens:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            return RetrievalResult(
                question=question,
                caller_role=caller_role,
                as_of=target_time,
                context_filter=context_filter,
                answer="Empty or non-specific query provided; please enter a specific question.",
                latency_ms=elapsed_ms,
            )

        excluded: list[ExcludedMemory] = []
        safe_excluded_nodes: list[MemoryNode] = []
        scored_candidates: list[ScoredMemory] = []
        warnings: list[str] = []
        contested_topics: set[str] = set()

        for node in self.store.get_all_nodes():
            # Gate 1: RBAC FIRST (never inspect or leak unauthorized metadata/content)
            if not node.is_accessible_to(caller_role):
                excluded.append(
                    ExcludedMemory(
                        node_id="[REDACTED]",
                        summary="[REDACTED - insufficient permissions]",
                        status="restricted",
                        reason=ExclusionReason.ACCESS_DENIED,
                        detail=f"Caller role '{caller_role}' lacks permission to access this memory.",
                    )
                )
                continue

            # Gate 2: Temporal validity interval [valid_from, valid_to) irrespective of current status
            if target_time < node.valid_from:
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.NOT_YET_VALID,
                        detail=f"Valid starting {node.valid_from.isoformat()}, after query time {target_time.isoformat()}.",
                    )
                )
                safe_excluded_nodes.append(node)
                continue

            if node.valid_to is not None and target_time >= node.valid_to:
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.HISTORICAL_OUTDATED,
                        detail=f"Validity ended at {node.valid_to.isoformat()} (superseded).",
                    )
                )
                safe_excluded_nodes.append(node)
                continue

            # Gate 3: Reliability / Conflict status gate
            if node.status == MemoryStatus.REJECTED:
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.REJECTED_LOW_AUTHORITY,
                        detail=node.decision_reason or "Rejected due to lower source authority.",
                    )
                )
                safe_excluded_nodes.append(node)
                continue

            if node.status == MemoryStatus.CONTESTED:
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.CONTESTED_CONFLICT,
                        detail=node.decision_reason or "Quarantined as CONTESTED awaiting reviewer resolution.",
                    )
                )
                safe_excluded_nodes.append(node)
                # Only warn about contested disputes if relevant and context-compatible
                if (
                    not self._has_context_conflict(node.context_scope, context_filter)
                    and self._text_relevance(query_tokens, node) > 0.0
                ):
                    contested_topics.add(f"{node.entity}.{node.attribute}")
                continue

            # Gate 4: Context Scope compatibility gate
            if self._has_context_conflict(node.context_scope, context_filter):
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.CONTEXT_MISMATCH,
                        detail=f"Memory scope {node.context_scope} conflicts with filter {context_filter}.",
                    )
                )
                continue

            # Gate 5: Lexical / structural relevance gate + composite scoring
            text_score = self._text_relevance(query_tokens, node)
            if text_score == 0.0:
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.LOW_RELEVANCE,
                        detail="No keyword overlap with the query.",
                    )
                )
                continue

            ctx_bonus = self._context_bonus(node.context_scope, context_filter)
            recency = self._recency_score(node, freshness_ref)
            raw_score = (
                0.55 * text_score
                + 0.20 * ctx_bonus
                + 0.15 * node.confidence
                + 0.10 * recency
            )

            node_warning: Optional[str] = None
            if node.status == MemoryStatus.NEEDS_REVIEW:
                raw_score *= NEEDS_REVIEW_PENALTY
                node_warning = (
                    f"NEEDS_REVIEW ({node.id}): {node.decision_reason or 'Upstream dependency changed.'}"
                )

            scored_candidates.append(
                ScoredMemory(
                    node=node,
                    final_score=round(raw_score, 4),
                    text_score=text_score,
                    context_bonus=ctx_bonus,
                    recency_score=recency,
                    warning=node_warning,
                )
            )

        # Rank descending by final_score, breaking ties by confidence then updated_at
        scored_candidates.sort(
            key=lambda s: (s.final_score, s.node.confidence, s.node.updated_at),
            reverse=True,
        )
        selected = scored_candidates[: max(0, k)]

        # Collect conflict & review warnings
        for topic in sorted(contested_topics):
            warnings.append(
                f"Conflict Alert: Unresolved CONTESTED memories exist for '{topic}' awaiting reviewer resolution."
            )

        review_warnings: list[str] = []
        for item in selected:
            if item.warning:
                warnings.append(item.warning)
                review_warnings.append(item.warning)

        selected_nodes = [item.node for item in selected]

        # Synthesize grounded answer safely (never passes ACCESS_DENIED nodes!)
        if k <= 0:
            answer = "Requested k <= 0; no memories selected."
        else:
            try:
                answer = self.llm.synthesize_answer(
                    question=question,
                    valid_memories=selected_nodes,
                    superseded_or_rejected=safe_excluded_nodes,
                )
                if not answer or not answer.strip():
                    raise ValueError("Empty synthesis response")
            except Exception:
                warnings.append(
                    "Synthesis Fallback: LLM answer synthesis was unavailable; returned deterministic offline summary."
                )
                answer = self._offline_fallback_answer(
                    selected_nodes=selected_nodes,
                    safe_excluded_count=len(safe_excluded_nodes),
                    review_warnings=review_warnings,
                )

            # Guarantee NEEDS_REVIEW warnings remain attached to the final answer text
            if review_warnings and "NEEDS_REVIEW" not in answer:
                warning_block = "\n".join(f"Review Warning: {w}" for w in review_warnings)
                answer = f"{answer}\n\n{warning_block}"

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return RetrievalResult(
            question=question,
            caller_role=caller_role,
            as_of=target_time,
            context_filter=context_filter,
            answer=answer,
            selected_memories=selected,
            excluded_memories=excluded,
            warnings=warnings,
            latency_ms=elapsed_ms,
        )
