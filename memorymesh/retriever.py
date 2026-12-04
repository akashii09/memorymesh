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
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import MemoryNode, MemoryStatus, utc_now
from memorymesh.nl_parser import (
    _slug as nl_slug,
    parse_context_scope,
    parse_temporal_expression,
    strip_temporal_and_context_clauses,
)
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

# Bounded, explainable concept-to-attribute mappings (never maps generic 'upgrade' to python_version)
_SEMANTIC_CONCEPT_TO_ATTRS: dict[str, frozenset[str]] = {
    "runtime": frozenset({"python_version", "base_runtime", "runtime"}),
    "interpreter": frozenset({"python_version", "base_runtime", "runtime"}),
    "language": frozenset({"python_version", "runtime"}),
    "python": frozenset({"python_version", "base_runtime", "runtime"}),
    "version": frozenset({"version", "python_version", "api_version"}),
    "release": frozenset({"version", "api_version", "release"}),
}

_LIFECYCLE_FALLBACK_VALUES = frozenset(
    {"upgraded", "updated", "migrated", "restarted", "deployed", "patched"}
)

_BROAD_MULTI_ENTITY_RE = re.compile(
    r"\b(all|every|which\s+(?:services|servers|systems|nodes|accounts|endpoints|apis)|"
    r"list|across|compare|multiple|both|services|servers)\b",
    flags=re.I,
)

_GENERIC_ENTITY_NOUNS = frozenset(
    {"service", "services", "server", "servers", "system", "systems", "node", "nodes", "version", "runtime"}
)

_NON_PROPERTY_QUERY_TOKENS = frozenset(
    {
        "tell", "about", "info", "information", "details", "detail", "describe",
        "show", "give", "summary", "check", "current", "currently", "now", "active",
        "use", "uses", "used", "using", "run", "runs", "ran", "running", "have", "has", "had",
        "did", "was", "were", "been", "being", "will", "would", "could", "should", "can", "please",
        "previously", "earlier", "formerly", "originally", "historically", "before", "past", "prior",
        "still", "yet", "recently", "presently", "ago",
    }
)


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
    match_type: Literal["exact_lexical", "metadata_semantic", "lexical_fallback"] = "exact_lexical"
    match_explanation: Optional[str] = None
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
    clarification_needed: Optional[str] = None
    temporal_interpretation: Optional[dict[str, Any]] = None
    inferred_context_filter: Optional[dict[str, str]] = None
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
        """Extract normalized keyword tokens, splitting snake_case and stripping possessive 's."""
        cleaned = re.sub(r"(?:'s|’s)\b", "", text.lower().replace("_", " "))
        raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
        return {t for t in raw_tokens if t and t not in _STOP_WORDS}

    @staticmethod
    def _normalize_phrase(text: str) -> str:
        """Normalize text to space-separated lowercase alphanumeric tokens for phrase matching."""
        return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("_", " ")))

    @classmethod
    def _matches_exact_entity(cls, question_norm: str, node: MemoryNode) -> bool:
        """Return True if the normalized node.entity appears as an exact phrase in question_norm."""
        entity_phrase = cls._normalize_phrase(node.entity)
        if not entity_phrase:
            return False
        return bool(
            re.search(rf"(?<![a-z0-9]){re.escape(entity_phrase)}(?![a-z0-9])", question_norm)
        )

    @classmethod
    def _extract_query_target_entity(cls, question: str) -> Optional[str]:
        """
        Extract an explicitly named singular target entity slug from common query shapes
        so absent/restricted/historical entities never fall back to another entity's claim.
        Returns None for broad multi-entity or unscoped keyword queries.
        """
        if _BROAD_MULTI_ENTITY_RE.search(question):
            return None

        cleaned = strip_temporal_and_context_clauses(question).strip().rstrip("?!.")
        patterns = (
            r"\b(?:does|did|do)\s+(?P<ent>[A-Za-z0-9][A-Za-z0-9 _-]{0,50}?)\s+"
            r"(?:use|uses|used|run|runs|ran|have|has|had|require|requires|support|supports|target|targets)\b",
            r"^(?:what|which)\s+(?:is|was|are)\s+(?P<ent>[A-Za-z0-9][A-Za-z0-9 _-]{0,50}?)(?:'s|’s)\b",
            r"(?P<ent>[A-Za-z0-9][A-Za-z0-9 _-]{0,50}?)(?:'s|’s)\s+[A-Za-z0-9 _-]{1,40}$",
            r"\b(?:of|for|on)\s+(?:the\s+)?(?P<ent>[A-Za-z0-9][A-Za-z0-9 _-]{0,50}?)$",
            r"^(?:what|which)\s+(?:is|was)\s+(?P<ent>[A-Z][A-Za-z0-9_-]*(?:\s+[A-Z0-9][A-Za-z0-9_-]*)*)\s+"
            r"(?:phone|runtime|python|version|status|freeze|tier|token|limit|host|mode|policy|sla|rate|address)\b",
            r"^(?:(?:tell|show|give)\s+me\s+|get\s+|check\s+)?(?P<ent>[A-Za-z0-9][A-Za-z0-9 _-]{0,50}?)\s+"
            r"(?:python\s+version|base\s+runtime|runtime|version|batch\s+size|tls\s+policy|rate\s+limit|failover\s+region|signing\s+secret)$",
        )
        for pat in patterns:
            m = re.search(pat, cleaned, flags=re.I if "A-Z" not in pat else 0)
            if not m:
                continue
            raw_ent = m.group("ent").strip()
            # Strip trailing temporal adverbs that may appear before end of clause
            raw_ent = re.sub(r"\b(?:currently|now|today)\b$", "", raw_ent, flags=re.I).strip()
            slug = nl_slug(raw_ent)
            if not slug or slug == "unknown":
                continue
            tokens = cls._tokenize(slug)
            if not tokens or tokens.issubset(_GENERIC_ENTITY_NOUNS):
                continue
            return slug
        return None

    @classmethod
    def _matches_target_entity(cls, target_entity_slug: str, node: MemoryNode) -> bool:
        """
        Check whether `node.entity` matches `target_entity_slug`.
        Requires all non-generic tokens of `target_entity_slug` to appear in `node.entity`,
        preserving partial-entity ambiguity checks (e.g., 'gateway' -> 'payment_gateway')
        while blocking unrelated entities (e.g., 'gateway_service' never matches 'server_a').
        """
        target_tokens = cls._tokenize(target_entity_slug)
        node_tokens = cls._tokenize(node.entity)
        if not target_tokens or not node_tokens:
            return False
        distinguishing = target_tokens - _GENERIC_ENTITY_NOUNS
        required = distinguishing if distinguishing else target_tokens
        return required.issubset(node_tokens)

    @classmethod
    def _score_relevance_details(
        cls,
        question: str,
        query_tokens: set[str],
        node: MemoryNode,
        *,
        exact_entity_hit: bool,
        is_broad_query: bool = False,
    ) -> tuple[float, Literal["exact_lexical", "metadata_semantic", "lexical_fallback"], Optional[str], Optional[str]]:
        """
        Evaluate explainable lexical + bounded semantic attribute relevance.
        Returns `(text_score, match_type, match_explanation, cautious_warning)`.
        """
        direct_score = cls._text_relevance(query_tokens, node)
        node_tokens = (
            cls._tokenize(node.content)
            | cls._tokenize(node.entity)
            | cls._tokenize(node.attribute)
            | cls._tokenize(node.value)
        )
        asked_concepts = {t for t in query_tokens if t in _SEMANTIC_CONCEPT_TO_ATTRS}
        attr_lower = node.attribute.lower()
        attr_tokens = cls._tokenize(node.attribute)
        matched_concepts = [
            tok for tok in sorted(asked_concepts) if attr_lower in _SEMANTIC_CONCEPT_TO_ATTRS[tok]
        ]
        entity_overlap = exact_entity_hit or bool(query_tokens & cls._tokenize(node.entity))
        has_current_cue = bool(re.search(r"\b(current|currently|now|active|right now)\b", question, flags=re.I))

        if matched_concepts:
            if not is_broad_query and not entity_overlap:
                distinguishing_subject = (
                    (query_tokens - asked_concepts) - _NON_PROPERTY_QUERY_TOKENS - _GENERIC_ENTITY_NOUNS
                )
                if distinguishing_subject and not (distinguishing_subject & node_tokens):
                    return 0.0, "exact_lexical", None, None

            has_non_lexical_concept = any(c not in attr_tokens for c in matched_concepts)
            bonus = 0.25 if has_non_lexical_concept else (0.08 if has_current_cue and node.status == MemoryStatus.ACTIVE else 0.0)
            base = direct_score if direct_score > 0.0 else (0.55 if entity_overlap else 0.0)
            if base == 0.0:
                return 0.0, "exact_lexical", None, None
            final_text = round(min(1.0, base + bonus), 4)
            if has_non_lexical_concept:
                return (
                    final_text,
                    "metadata_semantic",
                    f"Matched entity '{node.entity}' and semantic concept '{matched_concepts[0]}' -> attribute '{node.attribute}'.",
                    None,
                )
            if has_current_cue and node.status == MemoryStatus.ACTIVE:
                return (
                    final_text,
                    "metadata_semantic",
                    f"Matched entity '{node.entity}', attribute '{node.attribute}', and active current-state cue.",
                    None,
                )
            return (
                final_text,
                "exact_lexical",
                f"Direct lexical/structural match on '{node.entity}.{node.attribute}'.",
                None,
            )

        if asked_concepts and not (asked_concepts & node_tokens):
            if (
                entity_overlap
                and direct_score > 0.0
                and attr_lower == "state"
                and node.value.strip().lower() in _LIFECYCLE_FALLBACK_VALUES
            ):
                asked_fmt = ", ".join(sorted(asked_concepts))
                fallback_score = round(min(0.45, direct_score), 4)
                return (
                    fallback_score,
                    "lexical_fallback",
                    f"Fallback on '{node.entity}' lifecycle event ('{node.content}'); requested attribute ({asked_fmt}) is not specified.",
                    f"Partial Match (Not Specified): Retrieved '{node.entity}' record ('{node.content}'), which does not specify {asked_fmt}.",
                )
            return 0.0, "exact_lexical", None, None

        if direct_score == 0.0:
            return 0.0, "exact_lexical", None, None

        entity_tokens = cls._tokenize(node.entity)
        meaningful_non_ent_q = (query_tokens - entity_tokens) - _NON_PROPERTY_QUERY_TOKENS
        if meaningful_non_ent_q:
            non_entity_node_tokens = node_tokens - entity_tokens
            if not (meaningful_non_ent_q & non_entity_node_tokens):
                return 0.0, "exact_lexical", None, None

        return (
            direct_score,
            "exact_lexical",
            f"Direct lexical/structural match on '{node.entity}.{node.attribute}'.",
            None,
        )

    @classmethod
    def _detect_ambiguous_entities(
        cls,
        question: str,
        query_tokens: set[str],
        selected: list[ScoredMemory],
    ) -> Optional[str]:
        """
        Detect when a singular/specific query without an exact entity phrase match hits
        multiple distinct entities via shared partial entity tokens with differing values.
        Preserves legitimate broad multi-entity queries (e.g., 'which services use Python?').
        """
        if len({s.node.entity.lower() for s in selected}) < 2:
            return None
        if re.search(r"\b(all|every|which|list|across|compare|multiple|both|services|servers)\b", question.lower()):
            return None

        # Check whether a single non-trivial entity token in the query matched >= 2 distinct entities
        token_to_entities: dict[str, set[str]] = {}
        attr_to_values: dict[str, set[str]] = {}
        for s in selected:
            ent = s.node.entity.lower()
            for tok in query_tokens & cls._tokenize(s.node.entity):
                token_to_entities.setdefault(tok, set()).add(ent)
            attr_to_values.setdefault(s.node.attribute.lower(), set()).add(
                s.node.value.strip().lower()
            )

        shared_entities = {
            ent
            for ents in token_to_entities.values()
            if len(ents) >= 2
            for ent in ents
        }
        conflicting_attrs = [
            attr for attr, vals in attr_to_values.items() if len(vals) > 1
        ]
        if len(shared_entities) >= 2 and conflicting_attrs:
            ents_fmt = ", ".join(sorted(shared_entities))
            attrs_fmt = ", ".join(sorted(conflicting_attrs))
            return (
                f"NEEDS_REVIEW (Entity Ambiguity): Query partially matched multiple distinct "
                f"entities ({ents_fmt}) with differing '{attrs_fmt}' values; specify the exact entity."
            )
        return None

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
            if node.status == MemoryStatus.NEEDS_REVIEW:
                prefix = "[NEEDS_REVIEW - NOT VERIFIED] "
            elif node.status == MemoryStatus.HISTORICAL:
                v_to = node.valid_to.isoformat() if node.valid_to is not None else "unknown"
                prefix = f"[HISTORICAL {node.valid_from.isoformat()} -> {v_to}] "
            else:
                prefix = ""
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
        *,
        reference_time: Optional[datetime] = None,
        auto_parse_nl: bool = False,
    ) -> RetrievalResult:
        """
        Retrieve top-k authorized, temporally valid, context-compatible memories
        alongside a complete Explainability Trace and grounded answer.

        When `auto_parse_nl=True`, explicit/grounded temporal expressions and explicit
        context scopes in `question` are parsed safely without guessing ambiguous or
        ungrounded expressions.
        """
        start_time = time.perf_counter()
        target_time = as_of or reference_time or utc_now()
        freshness_ref = utc_now()
        effective_context = context_filter
        temporal_info: Optional[dict[str, Any]] = None
        inferred_ctx: Optional[dict[str, str]] = None
        historical_mode = False

        if auto_parse_nl:
            t_res = parse_temporal_expression(question, reference_time=reference_time)
            temporal_info = t_res.model_dump(mode="json")
            if as_of is None:
                if t_res.needs_clarification:
                    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
                    return RetrievalResult(
                        question=question,
                        caller_role=caller_role,
                        as_of=target_time,
                        context_filter=effective_context,
                        answer=f"Clarification needed: {t_res.reason}",
                        warnings=[f"Temporal Clarification Needed: {t_res.reason}"],
                        clarification_needed=t_res.reason,
                        temporal_interpretation=temporal_info,
                        latency_ms=elapsed_ms,
                    )
                if t_res.status == "grounded" and t_res.resolved_time is not None:
                    target_time = t_res.resolved_time
                elif t_res.status == "historical_unanchored":
                    historical_mode = True

            if context_filter is None:
                c_res = parse_context_scope(question)
                if c_res.ambiguous:
                    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
                    return RetrievalResult(
                        question=question,
                        caller_role=caller_role,
                        as_of=target_time,
                        context_filter=None,
                        answer=f"Clarification needed: {c_res.reason}",
                        warnings=[f"Context Clarification Needed: {c_res.reason}"],
                        clarification_needed=c_res.reason,
                        temporal_interpretation=temporal_info,
                        latency_ms=elapsed_ms,
                    )
                if c_res.context_scope:
                    effective_context = c_res.context_scope
                    inferred_ctx = dict(c_res.context_scope)

        query_tokens = self._tokenize(question)

        # Handle empty / stop-word-only queries safely without leaking or crashing
        if not query_tokens:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            return RetrievalResult(
                question=question,
                caller_role=caller_role,
                as_of=target_time,
                context_filter=effective_context,
                answer="Empty or non-specific query provided; please enter a specific question.",
                temporal_interpretation=temporal_info,
                inferred_context_filter=inferred_ctx,
                latency_ms=elapsed_ms,
            )

        excluded: list[ExcludedMemory] = []
        safe_excluded_nodes: list[MemoryNode] = []
        scored_candidates: list[ScoredMemory] = []
        warnings: list[str] = []
        contested_topics: set[str] = set()
        accessible_active_keys: set[tuple[str, str]] = set()

        question_norm = self._normalize_phrase(question)
        is_broad_query = bool(_BROAD_MULTI_ENTITY_RE.search(question))
        fallback_warnings_by_id: dict[str, str] = {}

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
            if historical_mode:
                if node.status != MemoryStatus.HISTORICAL:
                    if (
                        node.status == MemoryStatus.ACTIVE
                        and not self._has_context_conflict(node.context_scope, effective_context)
                    ):
                        accessible_active_keys.add((node.entity.lower(), node.attribute.lower()))
                    excluded.append(
                        ExcludedMemory(
                            node_id=node.id,
                            summary=node.content,
                            status=node.status.value,
                            reason=ExclusionReason.LOW_RELEVANCE,
                            detail="Historical query ('previously') excluded non-historical record.",
                        )
                    )
                    continue
            else:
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
                    not self._has_context_conflict(node.context_scope, effective_context)
                    and self._text_relevance(query_tokens, node) > 0.0
                ):
                    contested_topics.add(f"{node.entity}.{node.attribute}")
                continue

            # Gate 4: Context Scope compatibility gate
            if self._has_context_conflict(node.context_scope, effective_context):
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.CONTEXT_MISMATCH,
                        detail=f"Memory scope {node.context_scope} conflicts with filter {effective_context}.",
                    )
                )
                continue

            # Gate 5: Lexical / structural / cautious semantic relevance gate + composite scoring
            exact_entity_hit = self._matches_exact_entity(question_norm, node)
            text_score, match_type, match_explanation, partial_warning = self._score_relevance_details(
                question,
                query_tokens,
                node,
                exact_entity_hit=exact_entity_hit,
                is_broad_query=is_broad_query,
            )
            if text_score == 0.0:
                excluded.append(
                    ExcludedMemory(
                        node_id=node.id,
                        summary=node.content,
                        status=node.status.value,
                        reason=ExclusionReason.LOW_RELEVANCE,
                        detail="No keyword or semantic attribute overlap with the query.",
                    )
                )
                continue

            ctx_bonus = self._context_bonus(node.context_scope, effective_context)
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
            if partial_warning:
                fallback_warnings_by_id[node.id] = partial_warning

            scored_candidates.append(
                ScoredMemory(
                    node=node,
                    final_score=round(raw_score, 4),
                    text_score=text_score,
                    context_bonus=ctx_bonus,
                    recency_score=recency,
                    match_type=match_type,
                    match_explanation=match_explanation,
                    warning=node_warning,
                )
            )

        # Strict Entity Isolation:
        # 1) If any authorized node (including historical/contested/rejected) matches an exact
        #    entity phrase in the query, restrict strictly to those exact entities.
        exact_authorized_entities = {
            n.entity.lower()
            for n in [*(s.node for s in scored_candidates), *safe_excluded_nodes]
            if self._matches_exact_entity(question_norm, n)
        }
        if len(exact_authorized_entities) > 1:
            norm_phrases = {e: self._normalize_phrase(e) for e in exact_authorized_entities}
            exact_authorized_entities = {
                e
                for e, phrase in norm_phrases.items()
                if not any(
                    other_e != e
                    and len(other_phrase) > len(phrase)
                    and re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", other_phrase)
                    for other_e, other_phrase in norm_phrases.items()
                )
            }
        exact_entity_candidates: list[ScoredMemory] = []
        if exact_authorized_entities:
            exact_entity_candidates = [
                s for s in scored_candidates if s.node.entity.lower() in exact_authorized_entities
            ]
            for s in scored_candidates:
                if s.node.entity.lower() not in exact_authorized_entities:
                    excluded.append(
                        ExcludedMemory(
                            node_id=s.node.id,
                            summary=s.node.content,
                            status=s.node.status.value,
                            reason=ExclusionReason.LOW_RELEVANCE,
                            detail=(
                                f"Entity '{s.node.entity}' does not match the specific entity "
                                "requested in the query."
                            ),
                        )
                    )
            scored_candidates = exact_entity_candidates
        elif not is_broad_query:
            # 2) Even if the requested entity has zero accessible nodes (absent/access-denied),
            #    never fall back to another entity's claim just because generic keywords overlap.
            target_entity = self._extract_query_target_entity(question)
            if target_entity is not None:
                matched_target: list[ScoredMemory] = []
                for s in scored_candidates:
                    if self._matches_target_entity(target_entity, s.node):
                        matched_target.append(s)
                    else:
                        excluded.append(
                            ExcludedMemory(
                                node_id=s.node.id,
                                summary=s.node.content,
                                status=s.node.status.value,
                                reason=ExclusionReason.LOW_RELEVANCE,
                                detail=(
                                    f"Entity '{s.node.entity}' does not match the specific entity "
                                    "requested in the query."
                                ),
                            )
                        )
                scored_candidates = matched_target

        # If an entity already has genuine exact/semantic matches, drop cautious lexical_fallback items
        entities_with_direct_match = {
            s.node.entity.lower()
            for s in scored_candidates
            if s.match_type != "lexical_fallback"
        }
        if entities_with_direct_match:
            filtered_candidates: list[ScoredMemory] = []
            for s in scored_candidates:
                if s.match_type == "lexical_fallback" and s.node.entity.lower() in entities_with_direct_match:
                    fallback_warnings_by_id.pop(s.node.id, None)
                    excluded.append(
                        ExcludedMemory(
                            node_id=s.node.id,
                            summary=s.node.content,
                            status=s.node.status.value,
                            reason=ExclusionReason.LOW_RELEVANCE,
                            detail="Superseded in ranking by direct attribute match for the same entity.",
                        )
                    )
                else:
                    filtered_candidates.append(s)
            scored_candidates = filtered_candidates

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
        partial_warnings: list[str] = []
        for item in selected:
            if item.warning:
                warnings.append(item.warning)
                review_warnings.append(item.warning)
            if item.node.id in fallback_warnings_by_id:
                p_warn = fallback_warnings_by_id[item.node.id]
                warnings.append(p_warn)
                partial_warnings.append(p_warn)

        if not exact_entity_candidates and selected:
            ambiguity_warning = self._detect_ambiguous_entities(question, query_tokens, selected)
            if ambiguity_warning:
                warnings.append(ambiguity_warning)
                review_warnings.append(ambiguity_warning)

        historical_notices: list[str] = []
        if historical_mode and scored_candidates:
            total_hist = len(scored_candidates)
            if total_hist > 1:
                if len(selected) < total_hist:
                    msg = (
                        f"Historical Truncation: {total_hist} historical version(s) matched, "
                        f"showing top {len(selected)} (k={k}); inspect validity windows before treating one as complete."
                    )
                else:
                    msg = (
                        f"Multiple Historical Versions: {total_hist} historical versions matched; "
                        f"check validity windows for chronological order."
                    )
                warnings.append(msg)
                historical_notices.append(msg)

            selected_keys = {(item.node.entity.lower(), item.node.attribute.lower()) for item in selected}
            if selected_keys & accessible_active_keys:
                msg = (
                    "Current Active Exists: A newer accessible ACTIVE record exists for the same "
                    "entity/attribute; these historical records do not reflect current state."
                )
                warnings.append(msg)
                historical_notices.append(msg)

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

            # Guarantee NEEDS_REVIEW and cautious Partial Match warnings remain attached to the final answer text
            if review_warnings and "NEEDS_REVIEW" not in answer:
                warning_block = "\n".join(f"Review Warning: {w}" for w in review_warnings)
                answer = f"{answer}\n\n{warning_block}"

            if partial_warnings:
                missing_partial = [p for p in partial_warnings if p not in answer]
                if missing_partial:
                    answer = f"{answer}\n\n" + "\n".join(missing_partial)

            if historical_notices:
                missing_hist = [h for h in historical_notices if h not in answer]
                if missing_hist:
                    answer = f"{answer}\n\n" + "\n".join(missing_hist)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return RetrievalResult(
            question=question,
            caller_role=caller_role,
            as_of=target_time,
            context_filter=effective_context,
            answer=answer,
            selected_memories=selected,
            excluded_memories=excluded,
            warnings=warnings,
            temporal_interpretation=temporal_info,
            inferred_context_filter=inferred_ctx,
            latency_ms=elapsed_ms,
        )
