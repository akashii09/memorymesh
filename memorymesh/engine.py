"""
Conflict Resolution, Confidence & Dependency Cascade Engine for MemoryMesh.

This module sits on top of MemoryGraphStore and decides *what should happen*
whenever new information arrives:
- ADD_NEW: No existing active/contested memory for (entity, attribute).
- COEXIST: Same (entity, attribute), but different context_scope (e.g. staging vs prod).
- MERGE: Same value & context -> deduplicate and boost confidence ONLY for distinct sources.
- SUPERSEDE: Conflicting value from a strictly higher-authority source -> replace & cascade.
- REJECT: Conflicting value from a strictly lower-authority source -> reject & preserve truth.
- CONTEST: Conflicting value from an equal-authority source -> quarantine BOTH as CONTESTED.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import re
from typing import Optional

from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    EdgeType,
    IngestionResult,
    MemoryEdge,
    MemoryNode,
    MemoryStatus,
    ResolutionAction,
    ResolutionSummary,
    SourceAuthority,
    SourceProvenance,
    utc_now,
)
from memorymesh.nl_parser import extract_nl_claim
from memorymesh.store import MemoryGraphStore

MAX_CONFIDENCE = 0.99
CORROBORATION_RATE = 0.08
_VERSION_RE = re.compile(r"^v?\d+(?:\.\d+)*$")
_NEGATION_RE = re.compile(
    r"\b(?:not|no longer|deprecated|invalid|instead|replaced|removed|cancelled|canceled)\b"
)
_MODIFY_PUNCTUATION = (",", ";", ":", "(")

ALLOWED_RESOLVER_ROLES = frozenset({
    "admin",
    "compliance_auditor",
    "reviewer",
})

ELEVATED_INGEST_ROLES = frozenset({
    "admin",
    "compliance_auditor",
    "devops_lead",
    "security_admin",
    "reviewer",
})

ELEVATED_AUTHORITIES = frozenset({
    SourceAuthority.UNVERIFIED_EXTERNAL,
    SourceAuthority.CHAT_CLAIM,
    SourceAuthority.DOCUMENTATION,
    SourceAuthority.AUTHENTICATED_USER,
})

LOW_PRIVILEGE_AUTHORITIES = frozenset({
    SourceAuthority.UNVERIFIED_EXTERNAL,
    SourceAuthority.CHAT_CLAIM,
})

class MemoryEngine:
    """Orchestrates conflict-aware ingestion, confidence updates, and dependency cascades."""

    def __init__(
        self,
        store: MemoryGraphStore,
        llm_adapter: Optional[LLMAdapter] = None,
        authorized_reviewers: Optional[dict[str, str]] = None,
    ) -> None:
        self.store = store
        self.llm = llm_adapter or LLMAdapter()
        self.authorized_reviewers = dict(authorized_reviewers or {})
        self.allowed_resolver_roles = ALLOWED_RESOLVER_ROLES

    @staticmethod
    def boost_confidence(current_confidence: float) -> float:
        """
        Apply diminishing-returns confidence formula:
            new_conf = old_conf + 0.08 * (1.0 - old_conf), capped at 0.99
        """
        updated = current_confidence + CORROBORATION_RATE * (1.0 - current_confidence)
        return round(min(MAX_CONFIDENCE, updated), 4)

    @staticmethod
    def _normalize(text: str) -> str:
        """Normalize strings for clean value comparisons."""
        return " ".join(text.split()).lower()

    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:
        """Normalize naive or offset datetimes to timezone-aware UTC."""
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    @classmethod
    def _is_conservative_refinement(cls, old_value: str, new_value: str) -> bool:
        """
        Return True only for unambiguous, non-contradictory value refinements:
        1. Dotted version specificity (e.g. '3.12' -> '3.12.4', never '3.1' -> '3.10').
        2. Punctuation-delimited additive clauses (e.g. '123 Main St' -> '123 Main St, Apt 4B').
        Ambiguous space-separated extensions (e.g. 'Gold' -> 'Gold Plus') return False
        and require explicit `is_modification=True`.
        """
        old_norm = cls._normalize(old_value)
        new_norm = cls._normalize(new_value)
        if not old_norm or not new_norm or old_norm == new_norm:
            return False

        # Pattern 1: Semantic/dotted version narrowing (e.g. 3.12 -> 3.12.4)
        if _VERSION_RE.match(old_norm) and _VERSION_RE.match(new_norm):
            return new_norm.startswith(f"{old_norm}.")

        # Pattern 2: Punctuation-delimited clause refinement (e.g. "123 Main St, Apt 4B")
        if not new_norm.startswith(old_norm):
            return False

        raw_suffix = new_norm[len(old_norm) :]
        stripped_suffix = raw_suffix.lstrip()
        if not stripped_suffix or stripped_suffix[0] not in _MODIFY_PUNCTUATION:
            return False

        detail_text = stripped_suffix.lstrip(" ,;:()").strip()
        if not detail_text or _NEGATION_RE.search(raw_suffix):
            return False

        return True

    @staticmethod
    def _resolve_modify_roles(
        explicit_roles: Optional[list[str]],
        existing_nodes: list[MemoryNode],
    ) -> list[str]:
        """
        Preserve existing RBAC restrictions when `allowed_roles` is omitted (`None`).
        If any existing node is restricted, never widen access to ['all'].
        """
        if explicit_roles is not None:
            return explicit_roles

        restricted_nodes = [n for n in existing_nodes if "all" not in n.allowed_roles]
        if not restricted_nodes:
            return ["all"]

        # Preserve order from the first restricted node while intersecting allowed roles
        common_roles = set.intersection(*(set(n.allowed_roles) for n in restricted_nodes))
        return [r for r in restricted_nodes[0].allowed_roles if r in common_roles]

    def add_dependency(self, child_node_id: str, parent_node_id: str, reason: str) -> MemoryEdge:
        """Link `child_node_id` --[DEPENDS_ON]--> `parent_node_id` for cascade tracking."""
        edge = MemoryEdge(
            source_node_id=child_node_id,
            target_node_id=parent_node_id,
            edge_type=EdgeType.DEPENDS_ON,
            reason=reason,
        )
        return self.store.add_edge(edge)

    def _authorize_reviewer(self, reviewer_id: str) -> str:
        """Verify reviewer identity and resolver permissions."""

        role = self.authorized_reviewers.get(reviewer_id)

        if role is None:
            self.store.log_audit(
                "UNAUTHORIZED_RESOLVE",
                None,
                f"Rejected attempt by unknown reviewer '{reviewer_id}'.",
            )
            raise PermissionError(f"Unknown reviewer '{reviewer_id}'.")

        if role not in self.allowed_resolver_roles:
            self.store.log_audit(
                "FORBIDDEN_RESOLVE",
                None,
                f"Rejected attempt by '{reviewer_id}' with role '{role}'.",
            )
            raise PermissionError(
                f"Reviewer '{reviewer_id}' is not authorized to resolve memories."
            )

        return role

    @staticmethod
    def _allowed_authorities_for_role(caller_role: str) -> frozenset[SourceAuthority]:
        """Return permitted SourceAuthority tiers for `caller_role`."""
        if caller_role == "admin":
            return frozenset(SourceAuthority)
        if caller_role in ELEVATED_INGEST_ROLES:
            return ELEVATED_AUTHORITIES
        return LOW_PRIVILEGE_AUTHORITIES

    def _authorize_ingest_request(
        self,
        caller_role: str,
        provenance: SourceProvenance,
        explicit_allowed_roles: Optional[list[str]],
    ) -> None:
        """
        Enforce provenance, verification, and target ACL write permissions for `caller_role`.
        Logs UNAUTHORIZED_INGEST without leaking claim contents or restricted roles.
        """
        if caller_role == "admin":
            return

        if provenance.verified:
            self.store.log_audit(
                "UNAUTHORIZED_INGEST",
                None,
                f"Rejected ingest by role '{caller_role}': verified provenance requires admin.",
            )
            raise PermissionError(
                f"Caller role '{caller_role}' is not authorized to assert verified provenance."
            )

        allowed_sources = self._allowed_authorities_for_role(caller_role)
        if provenance.source_type not in allowed_sources:
            self.store.log_audit(
                "UNAUTHORIZED_INGEST",
                None,
                (
                    f"Rejected ingest by role '{caller_role}': "
                    f"source_type '{provenance.source_type.value}' is not permitted."
                ),
            )
            raise PermissionError(
                f"Caller role '{caller_role}' is not authorized to assign "
                f"source_type '{provenance.source_type.value}'."
            )

        if explicit_allowed_roles is not None:
            if caller_role in ("all", "public"):
                writable = "all" in explicit_allowed_roles
            else:
                writable = (
                    "all" in explicit_allowed_roles
                    or caller_role in explicit_allowed_roles
                )
            if not writable:
                self.store.log_audit(
                    "UNAUTHORIZED_INGEST",
                    None,
                    f"Rejected ingest by role '{caller_role}': cannot write restricted target roles.",
                )
                raise PermissionError(
                    f"Caller role '{caller_role}' is not authorized to write memories "
                    f"with inaccessible allowed_roles."
                )

    def _authorize_same_scope_write(
        self,
        caller_role: Optional[str],
        same_scope: list[MemoryNode],
        explicit_allowed_roles: Optional[list[str]],
        *,
        log_failure: bool = True,
    ) -> None:
        """
        Prevent non-admin callers from overwriting, superseding, modifying, or widening
        existing same-scope restricted memories.
        """
        if caller_role is None or caller_role == "admin" or not same_scope:
            return

        if any(not node.is_accessible_to(caller_role) for node in same_scope):
            if log_failure:
                self.store.log_audit(
                    "UNAUTHORIZED_INGEST",
                    None,
                    f"Rejected write by role '{caller_role}' targeting inaccessible [REDACTED] memory.",
                )
            raise PermissionError(
                f"Caller role '{caller_role}' is not authorized to modify or overwrite restricted memories."
            )

        restricted_nodes = [n for n in same_scope if "all" not in n.allowed_roles]
        if restricted_nodes and explicit_allowed_roles is not None:
            common_roles = set.intersection(*(set(n.allowed_roles) for n in restricted_nodes))
            requested_roles = set(explicit_allowed_roles)
            if "all" in requested_roles or not requested_roles.issubset(common_roles):
                if log_failure:
                    self.store.log_audit(
                        "UNAUTHORIZED_INGEST",
                        None,
                        f"Rejected role widening attempt by role '{caller_role}' on [REDACTED] memory.",
                    )
                raise PermissionError(
                    f"Caller role '{caller_role}' cannot widen access roles on restricted memories."
                )

    def ingest(
        self,
        content: str,
        provenance: SourceProvenance,
        entity: Optional[str] = None,
        attribute: Optional[str] = None,
        value: Optional[str] = None,
        context_scope: Optional[dict[str, str]] = None,
        allowed_roles: Optional[list[str]] = None,
        valid_from: Optional[datetime] = None,
        depends_on_ids: Optional[list[str]] = None,
        is_modification: bool = False,
        reference_time: Optional[datetime] = None,
        parse_nl: bool = False,
        caller_role: Optional[str] = None,
    ) -> IngestionResult:
        """
        Ingest a new memory statement and resolve any duplicates, context splits,
        modifications, or contradictions against the current MemoryGraphStore.

        When `parse_nl=True`, uses deterministic NL temporal and context parsing
        (refusing to invent dates or guess ambiguous scopes).
        When `caller_role` is provided, enforces write, provenance, and role-widening RBAC.
        """
        explicit_allowed_roles = list(allowed_roles) if allowed_roles is not None else None
        if caller_role is not None:
            self._authorize_ingest_request(caller_role, provenance, explicit_allowed_roles)
            if depends_on_ids:
                for dep_id in depends_on_ids:
                    dep_node = self.store.get_node(dep_id)
                    if dep_node is None:
                        raise ValueError(f"Unknown dependency node_id '{dep_id}'.")
                    if caller_role != "admin" and not dep_node.is_accessible_to(caller_role):
                        self.store.log_audit(
                            "UNAUTHORIZED_INGEST",
                            None,
                            (
                                f"Rejected ingest by role '{caller_role}': "
                                "cannot link to [REDACTED] restricted dependency."
                            ),
                        )
                        raise PermissionError(
                            f"Caller role '{caller_role}' cannot link to restricted dependency."
                        )

        if parse_nl:
            nl_claim = extract_nl_claim(content, reference_time=reference_time)
            if entity is None and nl_claim.needs_clarification:
                raise ValueError(
                    nl_claim.clarification_reason or "Ambiguous statement requires clarification."
                )
            if context_scope is None and nl_claim.context.ambiguous:
                raise ValueError(nl_claim.context.reason)
            if valid_from is None:
                if nl_claim.temporal.needs_clarification:
                    raise ValueError(nl_claim.temporal.reason)
                if nl_claim.temporal.status == "historical_unanchored":
                    raise ValueError(
                        "Historical statement without an explicit or grounded date requires `valid_from`."
                    )
                if nl_claim.temporal.resolved_time is not None:
                    event_time = nl_claim.temporal.resolved_time
                elif reference_time is not None:
                    event_time = self._ensure_utc(reference_time)
                else:
                    event_time = utc_now()
            else:
                event_time = self._ensure_utc(valid_from)

            claim_entity = entity or nl_claim.entity
            claim_attr = attribute or nl_claim.attribute
            claim_value = value or nl_claim.value
            claim_scope = context_scope if context_scope is not None else nl_claim.context_scope
        else:
            event_time = self._ensure_utc(valid_from) if valid_from is not None else utc_now()

            # 1. Extract structured claim (entity, attribute, value, context_scope)
            if entity and attribute and value and context_scope is not None:
                claim_entity = entity
                claim_attr = attribute
                claim_value = value
                claim_scope = context_scope
            else:
                extracted = self.llm.extract_claim(content)
                claim_entity = entity or extracted["entity"]
                claim_attr = attribute or extracted["attribute"]
                claim_value = value or extracted["value"]
                claim_scope = context_scope if context_scope is not None else extracted.get("context_scope", {})
        roles = explicit_allowed_roles if explicit_allowed_roles is not None else ["all"]

        # Seed corroborating_sources with the originating source_id so self-repeats are ignored
        if provenance.source_id not in provenance.corroborating_sources:
            provenance = provenance.model_copy(
                update={"corroborating_sources": [*provenance.corroborating_sources, provenance.source_id]}
            )

        initial_conf = round(min(MAX_CONFIDENCE, provenance.source_type.weight()), 4)

        # Pre-check same-scope write RBAC outside transaction so rejected audit records persist
        in_outer_tx = bool(getattr(self.store, "_in_transaction", False))
        if caller_role is not None and not in_outer_tx:
            pre_candidates = [
                n
                for n in self.store.find_by_entity_attribute(claim_entity, claim_attr)
                if n.status in (MemoryStatus.ACTIVE, MemoryStatus.CONTESTED, MemoryStatus.NEEDS_REVIEW)
                and n.context_scope == claim_scope
            ]
            self._authorize_same_scope_write(
                caller_role,
                pre_candidates,
                explicit_allowed_roles,
                log_failure=True,
            )

        # Start the SQLite write transaction *after* claim extraction so optional
        # external LLM network calls never hold a database lock.
        tx_context = nullcontext() if in_outer_tx else self.store.transaction()
        with tx_context:
            return self._ingest_within_transaction(
                content=content,
                provenance=provenance,
                claim_entity=claim_entity,
                claim_attr=claim_attr,
                claim_value=claim_value,
                claim_scope=claim_scope,
                roles=roles,
                explicit_allowed_roles=explicit_allowed_roles,
                event_time=event_time,
                initial_conf=initial_conf,
                depends_on_ids=depends_on_ids,
                is_modification=is_modification,
                caller_role=caller_role,
            )

    def _ingest_within_transaction(
        self,
        content: str,
        provenance: SourceProvenance,
        claim_entity: str,
        claim_attr: str,
        claim_value: str,
        claim_scope: dict[str, str],
        roles: list[str],
        explicit_allowed_roles: Optional[list[str]],
        event_time: datetime,
        initial_conf: float,
        depends_on_ids: Optional[list[str]],
        is_modification: bool,
        caller_role: Optional[str] = None,
    ) -> IngestionResult:
        """Execute conflict detection and all graph writes inside one atomic transaction."""
        # 2. Find existing active, contested, or needs_review candidates for (entity, attribute)
        all_candidates = self.store.find_by_entity_attribute(claim_entity, claim_attr)
        candidates = [
            node
            for node in all_candidates
            if node.status in (MemoryStatus.ACTIVE, MemoryStatus.CONTESTED, MemoryStatus.NEEDS_REVIEW)
        ]

        # Branch A: Brand-new memory (no active/contested candidates exist)
        if not candidates:
            new_node = self._create_and_link_dependencies(
                content=content,
                entity=claim_entity,
                attribute=claim_attr,
                value=claim_value,
                context_scope=claim_scope,
                allowed_roles=roles,
                valid_from=event_time,
                status=MemoryStatus.ACTIVE,
                confidence=initial_conf,
                provenance=provenance,
                decision_reason="Added as new active memory (no prior competing claim).",
                depends_on_ids=depends_on_ids,
            )
            return IngestionResult(
                action=ResolutionAction.ADD_NEW,
                primary_node=new_node,
                explanation=new_node.decision_reason or "",
            )

        # Separate candidates into same-context vs different-context
        same_scope = [n for n in candidates if n.context_scope == claim_scope]
        self._authorize_same_scope_write(
            caller_role,
            same_scope,
            explicit_allowed_roles,
            log_failure=False,
        )

        # Branch B: Different context scope -> COEXIST alongside existing memories
        if not same_scope:
            new_node = self._create_and_link_dependencies(
                content=content,
                entity=claim_entity,
                attribute=claim_attr,
                value=claim_value,
                context_scope=claim_scope,
                allowed_roles=roles,
                valid_from=event_time,
                status=MemoryStatus.ACTIVE,
                confidence=initial_conf,
                provenance=provenance,
                decision_reason=f"Coexists in distinct context scope {claim_scope}.",
                depends_on_ids=depends_on_ids,
            )
            edges: list[MemoryEdge] = []
            for existing in candidates:
                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=new_node.id,
                        target_node_id=existing.id,
                        edge_type=EdgeType.COEXISTS_WITH,
                        reason=f"Different contexts: {claim_scope} vs {existing.context_scope}",
                    )
                )
                edges.append(edge)

            return IngestionResult(
                action=ResolutionAction.COEXIST,
                primary_node=new_node,
                affected_nodes=candidates,
                edges_created=edges,
                explanation=f"New claim coexists with {len(candidates)} memory(ies) due to distinct context scope.",
            )

        # Branch C: Same value in same context -> check CONTESTED guard, authority upgrade, or MERGE
        incoming_weight = provenance.source_type.weight()
        max_existing_weight = max(n.provenance.source_type.weight() for n in same_scope)
        has_contested = any(n.status == MemoryStatus.CONTESTED for n in same_scope)

        matching_value_nodes = [
            n for n in same_scope if self._normalize(n.value) == self._normalize(claim_value)
        ]
        if matching_value_nodes:
            if has_contested:
                if incoming_weight > max_existing_weight:
                    return self._resolve_contested_by_confirmation(
                        content=content,
                        provenance=provenance,
                        claim_entity=claim_entity,
                        claim_attr=claim_attr,
                        claim_value=claim_value,
                        claim_scope=claim_scope,
                        explicit_allowed_roles=explicit_allowed_roles,
                        event_time=event_time,
                        initial_conf=initial_conf,
                        depends_on_ids=depends_on_ids,
                        same_scope=same_scope,
                        matching_value_nodes=matching_value_nodes,
                    )
                return self._handle_contested_same_value_non_higher(
                    content=content,
                    provenance=provenance,
                    claim_entity=claim_entity,
                    claim_attr=claim_attr,
                    claim_value=claim_value,
                    claim_scope=claim_scope,
                    roles=self._resolve_modify_roles(explicit_allowed_roles, same_scope),
                    event_time=event_time,
                    initial_conf=initial_conf,
                    depends_on_ids=depends_on_ids,
                    same_scope=same_scope,
                    matching_value_nodes=matching_value_nodes,
                    incoming_weight=incoming_weight,
                    max_existing_weight=max_existing_weight,
                )

            target = matching_value_nodes[0]
            if incoming_weight > target.provenance.source_type.weight():
                return self._upgrade_active_by_confirmation(
                    content=content,
                    provenance=provenance,
                    claim_entity=claim_entity,
                    claim_attr=claim_attr,
                    claim_value=claim_value,
                    claim_scope=claim_scope,
                    explicit_allowed_roles=explicit_allowed_roles,
                    event_time=event_time,
                    initial_conf=initial_conf,
                    depends_on_ids=depends_on_ids,
                    target=target,
                )

            known_sources = set(target.provenance.corroborating_sources)
            known_sources.add(target.provenance.source_id)

            if provenance.source_id in known_sources:
                # Same source repeating itself: do NOT inflate confidence or corroboration_count
                explanation = (
                    f"Duplicate claim from the same source '{provenance.source_id}'; "
                    f"confidence kept at {target.confidence:.4f}."
                )
                if "all" in target.allowed_roles:
                    audit_detail = explanation
                else:
                    audit_detail = (
                        f"Duplicate claim on [REDACTED] restricted memory; "
                        f"confidence kept at {target.confidence:.4f}."
                    )
                self.store.log_audit("DEDUP_SAME_SOURCE", target.id, audit_detail)
                return IngestionResult(
                    action=ResolutionAction.MERGE,
                    primary_node=target,
                    explanation=explanation,
                )

            # Distinct equal/lower source corroborates ACTIVE claim -> boost confidence & track source
            old_conf = target.confidence
            target.confidence = self.boost_confidence(old_conf)
            target.corroboration_count += 1
            target.provenance.corroborating_sources.append(provenance.source_id)
            target.decision_reason = (
                f"Corroborated by distinct source '{provenance.source_id}' "
                f"(confidence {old_conf:.4f} -> {target.confidence:.4f})."
            )
            self.store.update_node(target)
            if "all" in target.allowed_roles:
                merge_detail = target.decision_reason
            else:
                merge_detail = (
                    f"Corroborated [REDACTED] restricted memory by distinct source '{provenance.source_id}' "
                    f"(confidence {old_conf:.4f} -> {target.confidence:.4f})."
                )
            self.store.log_audit("CORROBORATE_MERGE", target.id, merge_detail)
            return IngestionResult(
                action=ResolutionAction.MERGE,
                primary_node=target,
                explanation=target.decision_reason,
            )

        # Branch D: Same context, different value -> check REJECT, MODIFY, SUPERSEDE, or CONTEST

        # Lower-authority sources must never modify or supersede higher-authority memories
        if incoming_weight >= max_existing_weight:
            auto_refinement = (
                not has_contested
                and any(self._is_conservative_refinement(n.value, claim_value) for n in same_scope)
            )
            if is_modification and has_contested:
                raise ValueError(
                    "Cannot modify contested memories; resolve the conflict first."
                )

            if not has_contested and (is_modification or auto_refinement):
                for old_node in same_scope:
                    old_valid_from = self._ensure_utc(old_node.valid_from)
                    if event_time < old_valid_from:
                        raise ValueError(
                            f"Modification timestamp {event_time.isoformat()} precedes existing memory "
                            f"{old_node.id} valid_from {old_valid_from.isoformat()}."
                        )

                modify_roles = self._resolve_modify_roles(explicit_allowed_roles, same_scope)
                new_node = self._create_and_link_dependencies(
                    content=content,
                    entity=claim_entity,
                    attribute=claim_attr,
                    value=claim_value,
                    context_scope=claim_scope,
                    allowed_roles=modify_roles,
                    valid_from=event_time,
                    status=MemoryStatus.ACTIVE,
                    confidence=initial_conf,
                    provenance=provenance,
                    decision_reason=(
                        f"Modified {len(same_scope)} existing memory(ies) with refined value '{claim_value}'."
                    ),
                    depends_on_ids=depends_on_ids,
                )

                affected_mod: list[MemoryNode] = []
                edges_mod: list[MemoryEdge] = []
                alerts_mod: list[str] = []

                for old_node in same_scope:
                    old_node.status = MemoryStatus.HISTORICAL
                    old_node.valid_to = event_time
                    old_node.decision_reason = (
                        f"Modified by {new_node.id} ({provenance.source_type.value}) at {event_time.isoformat()}."
                    )
                    self.store.update_node(old_node)
                    affected_mod.append(old_node)

                    edge = self.store.add_edge(
                        MemoryEdge(
                            source_node_id=new_node.id,
                            target_node_id=old_node.id,
                            edge_type=EdgeType.MODIFIES,
                            reason=f"Refined '{old_node.value}' -> '{claim_value}'",
                        )
                    )
                    edges_mod.append(edge)

                    cascaded_nodes, alerts = self._cascade_dependents(
                        old_node, new_node, change_verb="modified"
                    )
                    affected_mod.extend(cascaded_nodes)
                    alerts_mod.extend(alerts)

                return IngestionResult(
                    action=ResolutionAction.MODIFY,
                    primary_node=new_node,
                    affected_nodes=affected_mod,
                    edges_created=edges_mod,
                    cascade_alerts=alerts_mod,
                    explanation=new_node.decision_reason or "",
                )

        # D1: Incoming source has STRICTLY HIGHER authority -> SUPERSEDE existing memories
        if incoming_weight > max_existing_weight:
            self._validate_chronological_order(
                event_time,
                same_scope,
                action_label="Supersession",
            )
            supersede_roles = self._resolve_modify_roles(explicit_allowed_roles, same_scope)
            new_node = self._create_and_link_dependencies(
                content=content,
                entity=claim_entity,
                attribute=claim_attr,
                value=claim_value,
                context_scope=claim_scope,
                allowed_roles=supersede_roles,
                valid_from=event_time,
                status=MemoryStatus.ACTIVE,
                confidence=initial_conf,
                provenance=provenance,
                decision_reason=(
                    f"Superseded {len(same_scope)} lower-authority memory(ies) "
                    f"(authority {incoming_weight:.2f} > {max_existing_weight:.2f})."
                ),
                depends_on_ids=depends_on_ids,
            )

            affected: list[MemoryNode] = []
            edges_created: list[MemoryEdge] = []
            cascade_alerts: list[str] = []

            for old_node in same_scope:
                old_node.status = MemoryStatus.HISTORICAL
                old_node.valid_to = event_time
                old_node.decision_reason = (
                    f"Superseded by {new_node.id} ({provenance.source_type.value}) at {event_time.isoformat()}."
                )
                self.store.update_node(old_node)
                affected.append(old_node)

                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=new_node.id,
                        target_node_id=old_node.id,
                        edge_type=EdgeType.SUPERSEDES,
                        reason=f"Higher authority {provenance.source_type.value} replaced {old_node.value} with {claim_value}",
                    )
                )
                edges_created.append(edge)

                # Trigger dependency cascade on downstream memories
                cascaded_nodes, alerts = self._cascade_dependents(old_node, new_node)
                affected.extend(cascaded_nodes)
                cascade_alerts.extend(alerts)

            return IngestionResult(
                action=ResolutionAction.SUPERSEDE,
                primary_node=new_node,
                affected_nodes=affected,
                edges_created=edges_created,
                cascade_alerts=cascade_alerts,
                explanation=new_node.decision_reason or "",
            )

        # D2: Incoming source has STRICTLY LOWER authority -> REJECT incoming claim
        if incoming_weight < max_existing_weight:
            reject_roles = self._resolve_modify_roles(explicit_allowed_roles, same_scope)
            rejected_node = self._create_and_link_dependencies(
                content=content,
                entity=claim_entity,
                attribute=claim_attr,
                value=claim_value,
                context_scope=claim_scope,
                allowed_roles=reject_roles,
                valid_from=event_time,
                status=MemoryStatus.REJECTED,
                confidence=initial_conf,
                provenance=provenance,
                decision_reason=(
                    f"Rejected: source authority ({incoming_weight:.2f}) is lower than "
                    f"existing memory authority ({max_existing_weight:.2f})."
                ),
                depends_on_ids=depends_on_ids,
            )

            edges_created = []
            for existing in same_scope:
                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=rejected_node.id,
                        target_node_id=existing.id,
                        edge_type=EdgeType.CONTRADICTS,
                        reason=f"Lower-authority claim '{claim_value}' rejected against '{existing.value}'",
                    )
                )
                edges_created.append(edge)

            return IngestionResult(
                action=ResolutionAction.REJECT,
                primary_node=rejected_node,
                affected_nodes=same_scope,
                edges_created=edges_created,
                explanation=rejected_node.decision_reason or "",
            )

        # D3: Equal-Authority Conflict Policy (Decision 1A) -> Quarantine BOTH as CONTESTED
        contest_roles = self._resolve_modify_roles(explicit_allowed_roles, same_scope)
        contested_new = self._create_and_link_dependencies(
            content=content,
            entity=claim_entity,
            attribute=claim_attr,
            value=claim_value,
            context_scope=claim_scope,
            allowed_roles=contest_roles,
            valid_from=event_time,
            status=MemoryStatus.CONTESTED,
            confidence=initial_conf,
            provenance=provenance,
            decision_reason=(
                f"Quarantined as CONTESTED (human review required): conflicts with equal-authority memory "
                f"({provenance.source_type.value}, weight={incoming_weight:.2f})."
            ),
            depends_on_ids=depends_on_ids,
        )

        affected_contested: list[MemoryNode] = []
        edges_contested: list[MemoryEdge] = []
        for existing in same_scope:
            existing.status = MemoryStatus.CONTESTED
            existing.decision_reason = (
                f"Quarantined as CONTESTED (human review required) due to equal-authority conflict with {contested_new.id}."
            )
            self.store.update_node(existing)
            affected_contested.append(existing)

            edge = self.store.add_edge(
                MemoryEdge(
                    source_node_id=contested_new.id,
                    target_node_id=existing.id,
                    edge_type=EdgeType.CONTRADICTS,
                    reason=(
                        f"Equal-authority conflict ({provenance.source_type.value}): "
                        f"'{existing.value}' vs '{claim_value}'"
                    ),
                )
            )
            edges_contested.append(edge)

        return IngestionResult(
            action=ResolutionAction.CONTEST,
            primary_node=contested_new,
            affected_nodes=affected_contested,
            edges_created=edges_contested,
            explanation=(
                f"Quarantined {len(affected_contested) + 1} equal-authority conflicting "
                f"memories as CONTESTED; neither was superseded — human review required."
            ),
        )

    def _authorize_resolution_targets(
        self,
        reviewer_id: str,
        reviewer_role: str,
        winner: MemoryNode,
        losers: list[MemoryNode],
        *,
        log_failure: bool = True,
    ) -> None:
        """
        Verify reviewer has read/resolve access to BOTH winner and all competing losers.
        Never includes restricted IDs, values, entities, or roles in errors or audit logs.
        """
        if not winner.is_accessible_to(reviewer_role):
            if log_failure:
                self.store.log_audit(
                    "FORBIDDEN_RESOLVE",
                    None,
                    f"Reviewer '{reviewer_id}' ({reviewer_role}) lacks access to [REDACTED] winner node.",
                )
            raise PermissionError(
                f"Reviewer '{reviewer_id}' is not authorized to resolve this memory."
            )

        if any(not loser.is_accessible_to(reviewer_role) for loser in losers):
            if log_failure:
                self.store.log_audit(
                    "FORBIDDEN_RESOLVE",
                    None,
                    f"Reviewer '{reviewer_id}' ({reviewer_role}) lacks access to [REDACTED] competing node(s).",
                )
            raise PermissionError(
                f"Reviewer '{reviewer_id}' is not authorized to resolve conflicts involving restricted memories."
            )

    def resolve_contested(self, winner_node_id: str, reviewer_id: str) -> MemoryNode:
        """
        Human-in-the-loop resolution for CONTESTED memories.
        Returns the promoted ACTIVE winner MemoryNode.
        """
        return self.resolve_contested_detailed(
            winner_node_id=winner_node_id,
            reviewer_id=reviewer_id,
        ).winner_node

    def resolve_contested_detailed(
        self, winner_node_id: str, reviewer_id: str
    ) -> ResolutionSummary:
        """
        Human-in-the-loop resolution for CONTESTED memories returning full details.

        Authenticates the reviewer and validates target accessibility first (outside the
        transaction so rejected attempts remain in audit_log), then atomically promotes
        the winner to ACTIVE, marks competing same-scope CONTESTED nodes as HISTORICAL,
        creates SUPERSEDES edges, flags downstream dependents as NEEDS_REVIEW, and logs.
        """
        # 1. Authenticate & authorize reviewer outside the transaction so failed attempts persist
        reviewer_role = self._authorize_reviewer(reviewer_id)

        in_outer_tx = bool(getattr(self.store, "_in_transaction", False))
        if not in_outer_tx:
            pre_winner = self.store.get_node(winner_node_id)
            if pre_winner is not None:
                pre_losers = [
                    node
                    for node in self.store.find_by_entity_attribute(
                        pre_winner.entity, pre_winner.attribute
                    )
                    if node.id != pre_winner.id
                    and node.status == MemoryStatus.CONTESTED
                    and node.context_scope == pre_winner.context_scope
                ]
                self._authorize_resolution_targets(
                    reviewer_id,
                    reviewer_role,
                    pre_winner,
                    pre_losers,
                    log_failure=True,
                )

        tx_context = nullcontext() if in_outer_tx else self.store.transaction()
        with tx_context:
            # 2. Fetch and validate the requested winner node
            winner = self.store.get_node(winner_node_id)
            if winner is None:
                raise ValueError(f"Memory node '{winner_node_id}' does not exist.")

            # 3. Find competing CONTESTED nodes with same (entity, attribute, context_scope)
            candidates = self.store.find_by_entity_attribute(winner.entity, winner.attribute)
            other_contested = [
                node
                for node in candidates
                if node.id != winner.id
                and node.status == MemoryStatus.CONTESTED
                and node.context_scope == winner.context_scope
            ]
            # Re-verify accessibility inside transaction before inspecting status/losers
            self._authorize_resolution_targets(
                reviewer_id,
                reviewer_role,
                winner,
                other_contested,
                log_failure=False,
            )

            if winner.status != MemoryStatus.CONTESTED:
                raise ValueError(
                    f"Memory node '{winner_node_id}' has status '{winner.status.value}', "
                    f"but must be 'contested' to resolve."
                )
            if not other_contested:
                raise ValueError(
                    f"No competing contested memories found for '{winner_node_id}' "
                    f"in context scope {winner.context_scope}."
                )

            winner_norm = self._normalize(winner.value)
            agreeing_nodes = [
                n for n in other_contested if self._normalize(n.value) == winner_norm
            ]
            contradicting_losers = [
                n for n in other_contested if self._normalize(n.value) != winner_norm
            ]
            losers = [*contradicting_losers, *agreeing_nodes]

            winner_vf = self._ensure_utc(winner.valid_from)

            # 4. Promote winner to ACTIVE (merge distinct agreeing sources without faking verified)
            if agreeing_nodes:
                merged_sources = self._collect_distinct_sources(
                    [winner, *agreeing_nodes], winner.provenance
                )
                winner.provenance = winner.provenance.model_copy(
                    update={"corroborating_sources": merged_sources}
                )
                winner.corroboration_count = max(
                    winner.corroboration_count, len(merged_sources)
                )

            winner.status = MemoryStatus.ACTIVE
            winner.decision_reason = (
                f"Resolved contested conflict by '{reviewer_id}' (role='{reviewer_role}'); "
                f"superseded {len(contradicting_losers)} competing memory(ies)"
                + (
                    f" and merged {len(agreeing_nodes)} corroborating claim(s)."
                    if agreeing_nodes
                    else "."
                )
            )
            self.store.update_node(winner)

            edges_created: list[MemoryEdge] = []
            cascade_alerts: list[str] = []

            # 5a. Archive agreeing sibling claims as HISTORICAL via CORROBORATES (no contradictory cascade)
            for sibling in agreeing_nodes:
                sibling_vf = self._ensure_utc(sibling.valid_from)
                sibling.status = MemoryStatus.HISTORICAL
                sibling.valid_to = winner_vf if winner_vf > sibling_vf else sibling_vf
                sibling.decision_reason = (
                    f"Marked HISTORICAL as corroborating claim after conflict resolution by '{reviewer_id}' "
                    f"(role='{reviewer_role}'); agreed with winner {winner.id}."
                )
                self.store.update_node(sibling)

                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=winner.id,
                        target_node_id=sibling.id,
                        edge_type=EdgeType.CORROBORATES,
                        reason=(
                            f"Manual conflict resolution by '{reviewer_id}' ({reviewer_role}): "
                            f"'{winner.value}' corroborated matching claim '{sibling.value}'"
                        ),
                    )
                )
                edges_created.append(edge)

            # 5b. Archive contradicting losing nodes as HISTORICAL preserving timeline accuracy,
            #     link SUPERSEDES edges, and cascade NEEDS_REVIEW to dependents.
            for loser in contradicting_losers:
                loser_vf = self._ensure_utc(loser.valid_from)
                loser.status = MemoryStatus.HISTORICAL
                # If newer claim wins -> loser was valid up to winner.valid_from ([loser_vf, winner_vf)).
                # If older/same-time claim wins -> close loser's active window at loser_vf ([loser_vf, loser_vf))
                # so time-travel queries never return an overridden claim after its timestamp.
                loser.valid_to = winner_vf if winner_vf > loser_vf else loser_vf
                loser.decision_reason = (
                    f"Marked HISTORICAL after conflict resolution by '{reviewer_id}' "
                    f"(role='{reviewer_role}'); superseded by {winner.id}."
                )
                self.store.update_node(loser)

                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=winner.id,
                        target_node_id=loser.id,
                        edge_type=EdgeType.SUPERSEDES,
                        reason=(
                            f"Manual conflict resolution by '{reviewer_id}' ({reviewer_role}): "
                            f"'{winner.value}' superseded '{loser.value}'"
                        ),
                    )
                )
                edges_created.append(edge)

                flagged_deps, dep_alerts = self._cascade_dependents(loser, winner)
                restricted_dep_ids = {
                    d.id for d in flagged_deps if not d.is_accessible_to(reviewer_role)
                }
                for alert in dep_alerts:
                    if not any(rid in alert for rid in restricted_dep_ids):
                        cascade_alerts.append(alert)

            # 6. Record clear resolution audit entry inside the same atomic transaction
            involved_nodes = (winner, *losers)
            all_public = all("all" in n.allowed_roles for n in involved_nodes)
            if all_public:
                loser_ids = ", ".join(loser.id for loser in losers)
                audit_detail = (
                    f"Reviewer '{reviewer_id}' (role='{reviewer_role}') resolved contested memory: "
                    f"winner={winner.id}, losers=[{loser_ids}]"
                )
                audit_node_id = winner.id
            else:
                audit_node_id = self._multi_node_audit_node_id(involved_nodes)
                audit_detail = (
                    f"Reviewer '{reviewer_id}' (role='{reviewer_role}') resolved [REDACTED] restricted contested memory."
                )
            self.store.log_audit("RESOLVE_CONTESTED", audit_node_id, audit_detail)

            loser_summary = ", ".join(f"'{l.value}' ({l.id})" for l in contradicting_losers)
            agree_summary = ", ".join(f"'{a.value}' ({a.id})" for a in agreeing_nodes)
            explanation = (
                f"Reviewer '{reviewer_id}' ({reviewer_role}) promoted '{winner.value}' ({winner.id}) "
                f"to ACTIVE for {winner.entity}.{winner.attribute} and archived {len(contradicting_losers)} competing "
                f"claim(s) [{loser_summary}] as HISTORICAL via SUPERSEDES"
                + (
                    f" (and corroborated {len(agreeing_nodes)} matching claim(s) [{agree_summary}] via CORROBORATES)."
                    if agreeing_nodes
                    else "."
                )
            )

        return ResolutionSummary(
            status="resolved",
            winner_node=winner,
            loser_nodes=losers,
            edges_created=edges_created,
            cascade_alerts=cascade_alerts,
            explanation=explanation,
        )

    def verify_node(self, node_id: str, reviewer_id: str) -> MemoryNode:
        """
        Mark a NEEDS_REVIEW downstream memory as verified and return it to ACTIVE.
        Enforces reviewer authorization and node-level RBAC before inspecting status.
        """
        reviewer_role = self._authorize_reviewer(reviewer_id)

        in_outer_tx = bool(getattr(self.store, "_in_transaction", False))
        if not in_outer_tx:
            pre_node = self.store.get_node(node_id)
            if pre_node is not None and not pre_node.is_accessible_to(reviewer_role):
                self.store.log_audit(
                    "FORBIDDEN_VERIFY",
                    None,
                    f"Reviewer '{reviewer_id}' ({reviewer_role}) lacks access to [REDACTED] node.",
                )
                raise PermissionError(
                    f"Reviewer '{reviewer_id}' is not authorized to verify this memory."
                )

        tx_context = nullcontext() if in_outer_tx else self.store.transaction()
        with tx_context:
            node = self.store.get_node(node_id)
            if node is None:
                raise ValueError(f"Memory node '{node_id}' does not exist.")
            if not node.is_accessible_to(reviewer_role):
                raise PermissionError(
                    f"Reviewer '{reviewer_id}' is not authorized to verify this memory."
                )
            if node.status != MemoryStatus.NEEDS_REVIEW:
                raise ValueError(
                    f"Memory node '{node_id}' has status '{node.status.value}', "
                    f"but must be 'needs_review' to verify."
                )

            node.status = MemoryStatus.ACTIVE
            node.decision_reason = (
                f"Verified after upstream review by '{reviewer_id}' (role='{reviewer_role}')."
            )
            self.store.update_node(node)
            if "all" in node.allowed_roles:
                audit_detail = (
                    f"Reviewer '{reviewer_id}' ({reviewer_role}) verified {node.entity}.{node.attribute} "
                    f"({node.id}) back to ACTIVE."
                )
            else:
                audit_detail = (
                    f"Reviewer '{reviewer_id}' ({reviewer_role}) verified [REDACTED] restricted memory to ACTIVE."
                )
            self.store.log_audit("VERIFY_NODE", node.id, audit_detail)
            return node

    @staticmethod
    def _multi_node_audit_node_id(nodes: tuple[MemoryNode, ...]) -> Optional[str]:
        """
        Return a representative node_id for a restricted multi-node audit event only if
        all involved nodes share identical normalized allowed_roles; otherwise return None
        so mixed-permission events remain hidden from all non-admin callers.
        """
        role_sets = {
            frozenset({"all"}) if "all" in n.allowed_roles else frozenset(n.allowed_roles)
            for n in nodes
        }
        if len(role_sets) == 1 and nodes:
            return nodes[0].id
        return None

    def _cascade_dependents(
        self,
        superseded_node: MemoryNode,
        replacement_node: MemoryNode,
        change_verb: str = "superseded",
    ) -> tuple[list[MemoryNode], list[str]]:
        """
        Flag active downstream memories that depend on `superseded_node` as NEEDS_REVIEW.
        Shared by automatic SUPERSEDE/MODIFY ingestion and manual resolve_contested().
        """
        flagged_nodes: list[MemoryNode] = []
        cascade_alerts: list[str] = []

        for dep in self.store.get_dependents(superseded_node.id):
            if dep.id == replacement_node.id:
                continue
            if dep.status not in (MemoryStatus.HISTORICAL, MemoryStatus.REJECTED):
                dep.status = MemoryStatus.NEEDS_REVIEW
                dep.decision_reason = (
                    f"Upstream memory {superseded_node.id} "
                    f"({superseded_node.entity}.{superseded_node.attribute}) "
                    f"was {change_verb} by {replacement_node.id}."
                )
                self.store.update_node(dep)
                flagged_nodes.append(dep)
                cascade_alerts.append(
                    f"Cascade alert: '{dep.content}' ({dep.id}) marked NEEDS_REVIEW."
                )

        return flagged_nodes, cascade_alerts

    def _create_and_link_dependencies(
        self,
        content: str,
        entity: str,
        attribute: str,
        value: str,
        context_scope: dict[str, str],
        allowed_roles: list[str],
        valid_from: datetime,
        status: MemoryStatus,
        confidence: float,
        provenance: SourceProvenance,
        decision_reason: str,
        depends_on_ids: Optional[list[str]] = None,
    ) -> MemoryNode:
        """Helper to build, save, and attach any DEPENDS_ON edges for a new MemoryNode."""
        node = MemoryNode(
            content=content,
            entity=entity,
            attribute=attribute,
            value=value,
            context_scope=context_scope,
            allowed_roles=allowed_roles,
            valid_from=valid_from,
            status=status,
            confidence=confidence,
            provenance=provenance,
            decision_reason=decision_reason,
        )
        self.store.add_node(node)

        if depends_on_ids:
            for parent_id in depends_on_ids:
                self.add_dependency(
                    child_node_id=node.id,
                    parent_node_id=parent_id,
                    reason=f"{node.entity}.{node.attribute} depends on {parent_id}",
                )

        return node

    @staticmethod
    def _collect_distinct_sources(
        existing_nodes: list[MemoryNode],
        incoming_provenance: SourceProvenance,
    ) -> list[str]:
        """Collect distinct source IDs from matching nodes plus the incoming source."""
        seen: list[str] = []
        for node in existing_nodes:
            for src in [node.provenance.source_id, *node.provenance.corroborating_sources]:
                if src not in seen:
                    seen.append(src)
        for src in [incoming_provenance.source_id, *incoming_provenance.corroborating_sources]:
            if src not in seen:
                seen.append(src)
        return seen

    def _validate_chronological_order(
        self,
        event_time: datetime,
        nodes: list[MemoryNode],
        action_label: str = "Confirmation",
    ) -> None:
        """Reject timestamps strictly earlier than an existing node's valid_from."""
        for old_node in nodes:
            old_valid_from = self._ensure_utc(old_node.valid_from)
            if event_time < old_valid_from:
                raise ValueError(
                    f"{action_label} timestamp {event_time.isoformat()} precedes existing memory "
                    f"{old_node.id} valid_from {old_valid_from.isoformat()}."
                )

    def _resolve_contested_by_confirmation(
        self,
        content: str,
        provenance: SourceProvenance,
        claim_entity: str,
        claim_attr: str,
        claim_value: str,
        claim_scope: dict[str, str],
        explicit_allowed_roles: Optional[list[str]],
        event_time: datetime,
        initial_conf: float,
        depends_on_ids: Optional[list[str]],
        same_scope: list[MemoryNode],
        matching_value_nodes: list[MemoryNode],
    ) -> IngestionResult:
        """
        Resolve a CONTESTED dispute when a strictly higher-authority source confirms
        one of the disputed values:
        - Promotes a new ACTIVE authoritative node preserving incoming provenance.
        - Closes all CONTESTED nodes as HISTORICAL at `event_time`.
        - Links CORROBORATES -> matching node(s) and SUPERSEDES -> losing node(s).
        - Cascades NEEDS_REVIEW to dependents of losing disputed node(s).
        """
        self._validate_chronological_order(event_time, same_scope)
        resolved_roles = self._resolve_modify_roles(explicit_allowed_roles, same_scope)

        merged_sources = self._collect_distinct_sources(matching_value_nodes, provenance)
        upgraded_prov = provenance.model_copy(update={"corroborating_sources": merged_sources})
        max_matching_conf = max(n.confidence for n in matching_value_nodes)
        resolved_conf = round(min(MAX_CONFIDENCE, max(initial_conf, max_matching_conf)), 4)

        new_node = self._create_and_link_dependencies(
            content=content,
            entity=claim_entity,
            attribute=claim_attr,
            value=claim_value,
            context_scope=claim_scope,
            allowed_roles=resolved_roles,
            valid_from=event_time,
            status=MemoryStatus.ACTIVE,
            confidence=resolved_conf,
            provenance=upgraded_prov,
            decision_reason=(
                f"Resolved contested conflict via higher-authority confirmation "
                f"({provenance.source_type.value}, source='{provenance.source_id}')."
            ),
            depends_on_ids=depends_on_ids,
        )
        if len(merged_sources) > 1:
            new_node.corroboration_count = len(merged_sources)
            self.store.update_node(new_node)

        affected: list[MemoryNode] = []
        edges_created: list[MemoryEdge] = []
        cascade_alerts: list[str] = []
        matching_ids = {n.id for n in matching_value_nodes}
        loser_ids: list[str] = []

        for old_node in same_scope:
            old_node.status = MemoryStatus.HISTORICAL
            old_node.valid_to = event_time

            if old_node.id in matching_ids:
                old_node.decision_reason = (
                    f"Confirmed by higher-authority {new_node.id} "
                    f"({provenance.source_type.value}) at {event_time.isoformat()}."
                )
                self.store.update_node(old_node)
                affected.append(old_node)

                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=new_node.id,
                        target_node_id=old_node.id,
                        edge_type=EdgeType.CORROBORATES,
                        reason=(
                            f"Higher-authority {provenance.source_type.value} confirmed "
                            f"disputed value '{claim_value}'"
                        ),
                    )
                )
                edges_created.append(edge)
            else:
                loser_ids.append(old_node.id)
                old_node.decision_reason = (
                    f"Superseded after higher-authority confirmation {new_node.id} "
                    f"({provenance.source_type.value}) at {event_time.isoformat()}."
                )
                self.store.update_node(old_node)
                affected.append(old_node)

                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=new_node.id,
                        target_node_id=old_node.id,
                        edge_type=EdgeType.SUPERSEDES,
                        reason=(
                            f"Higher-authority {provenance.source_type.value} confirmed "
                            f"'{claim_value}' and superseded '{old_node.value}'"
                        ),
                    )
                )
                edges_created.append(edge)

                cascaded_nodes, alerts = self._cascade_dependents(old_node, new_node)
                affected.extend(cascaded_nodes)
                cascade_alerts.extend(alerts)

        involved_nodes = (new_node, *same_scope)
        all_public = all("all" in n.allowed_roles for n in involved_nodes)
        if all_public:
            audit_detail = (
                f"Source '{provenance.source_id}' ({provenance.source_type.value}) confirmed "
                f"value='{claim_value}', closing losers={loser_ids}."
            )
            audit_node_id = new_node.id
        else:
            audit_node_id = self._multi_node_audit_node_id(involved_nodes)
            audit_detail = (
                f"Source '{provenance.source_id}' ({provenance.source_type.value}) resolved "
                f"[REDACTED] restricted contested memory."
            )
        self.store.log_audit("RESOLVE_CONTESTED_BY_AUTHORITY", audit_node_id, audit_detail)

        return IngestionResult(
            action=ResolutionAction.SUPERSEDE,
            primary_node=new_node,
            affected_nodes=affected,
            edges_created=edges_created,
            cascade_alerts=cascade_alerts,
            explanation=new_node.decision_reason or "",
        )

    def _handle_contested_same_value_non_higher(
        self,
        content: str,
        provenance: SourceProvenance,
        claim_entity: str,
        claim_attr: str,
        claim_value: str,
        claim_scope: dict[str, str],
        roles: list[str],
        event_time: datetime,
        initial_conf: float,
        depends_on_ids: Optional[list[str]],
        same_scope: list[MemoryNode],
        matching_value_nodes: list[MemoryNode],
        incoming_weight: float,
        max_existing_weight: float,
    ) -> IngestionResult:
        """
        Preserve existing CONTESTED nodes' status, decision_reason, and confidence
        when an equal- or lower-authority source repeats one of the disputed values.
        """
        if incoming_weight < max_existing_weight:
            rejected_node = self._create_and_link_dependencies(
                content=content,
                entity=claim_entity,
                attribute=claim_attr,
                value=claim_value,
                context_scope=claim_scope,
                allowed_roles=roles,
                valid_from=event_time,
                status=MemoryStatus.REJECTED,
                confidence=initial_conf,
                provenance=provenance,
                decision_reason=(
                    f"Rejected: source authority ({incoming_weight:.2f}) is lower than "
                    f"existing contested memory authority ({max_existing_weight:.2f})."
                ),
                depends_on_ids=depends_on_ids,
            )
            edges_rejected: list[MemoryEdge] = []
            for existing in same_scope:
                if self._normalize(existing.value) != self._normalize(claim_value):
                    edge = self.store.add_edge(
                        MemoryEdge(
                            source_node_id=rejected_node.id,
                            target_node_id=existing.id,
                            edge_type=EdgeType.CONTRADICTS,
                            reason=(
                                f"Lower-authority claim '{claim_value}' rejected against "
                                f"contested '{existing.value}'"
                            ),
                        )
                    )
                    edges_rejected.append(edge)

            return IngestionResult(
                action=ResolutionAction.REJECT,
                primary_node=rejected_node,
                affected_nodes=same_scope,
                edges_created=edges_rejected,
                explanation=rejected_node.decision_reason or "",
            )

        # Equal-authority repetition: never resolve, never inflate existing node's confidence
        target = matching_value_nodes[0]
        known_sources = set(target.provenance.corroborating_sources)
        known_sources.add(target.provenance.source_id)

        if provenance.source_id in known_sources:
            explanation = (
                f"Duplicate claim from '{provenance.source_id}' on CONTESTED memory {target.id}; "
                f"dispute and confidence ({target.confidence:.4f}) preserved."
            )
            if "all" in target.allowed_roles:
                audit_detail = explanation
            else:
                audit_detail = (
                    f"Duplicate claim on [REDACTED] restricted CONTESTED memory; "
                    f"dispute and confidence ({target.confidence:.4f}) preserved."
                )
            self.store.log_audit("CONTEST_DUPLICATE_IGNORED", target.id, audit_detail)
            return IngestionResult(
                action=ResolutionAction.CONTEST,
                primary_node=target,
                affected_nodes=[n for n in same_scope if n.id != target.id],
                explanation=explanation,
            )

        contested_new = self._create_and_link_dependencies(
            content=content,
            entity=claim_entity,
            attribute=claim_attr,
            value=claim_value,
            context_scope=claim_scope,
            allowed_roles=roles,
            valid_from=event_time,
            status=MemoryStatus.CONTESTED,
            confidence=initial_conf,
            provenance=provenance,
            decision_reason=(
                f"Quarantined as CONTESTED (human review required): matches disputed claim '{claim_value}' "
                f"while equal-authority conflict remains unresolved."
            ),
            depends_on_ids=depends_on_ids,
        )
        edges_contested: list[MemoryEdge] = []
        for existing in same_scope:
            if self._normalize(existing.value) == self._normalize(claim_value):
                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=contested_new.id,
                        target_node_id=existing.id,
                        edge_type=EdgeType.CORROBORATES,
                        reason=f"Additional equal-authority claim matching contested '{claim_value}'",
                    )
                )
            else:
                edge = self.store.add_edge(
                    MemoryEdge(
                        source_node_id=contested_new.id,
                        target_node_id=existing.id,
                        edge_type=EdgeType.CONTRADICTS,
                        reason=(
                            f"Equal-authority conflict ({provenance.source_type.value}): "
                            f"'{existing.value}' vs '{claim_value}'"
                        ),
                    )
                )
            edges_contested.append(edge)

        return IngestionResult(
            action=ResolutionAction.CONTEST,
            primary_node=contested_new,
            affected_nodes=same_scope,
            edges_created=edges_contested,
            explanation=(
                f"Claim '{claim_value}' remains CONTESTED; equal-authority source "
                f"cannot resolve an active dispute — human review required."
            ),
        )

    def _upgrade_active_by_confirmation(
        self,
        content: str,
        provenance: SourceProvenance,
        claim_entity: str,
        claim_attr: str,
        claim_value: str,
        claim_scope: dict[str, str],
        explicit_allowed_roles: Optional[list[str]],
        event_time: datetime,
        initial_conf: float,
        depends_on_ids: Optional[list[str]],
        target: MemoryNode,
    ) -> IngestionResult:
        """
        When a strictly higher-authority source confirms an existing ACTIVE/NEEDS_REVIEW
        claim with the same value, promote a new ACTIVE node carrying authoritative
        provenance and verification while preserving the prior node as HISTORICAL.
        """
        self._validate_chronological_order(event_time, [target])
        resolved_roles = self._resolve_modify_roles(explicit_allowed_roles, [target])

        known_sources = set(target.provenance.corroborating_sources)
        known_sources.add(target.provenance.source_id)
        merged_sources = self._collect_distinct_sources([target], provenance)
        upgraded_prov = provenance.model_copy(update={"corroborating_sources": merged_sources})

        base_conf = (
            target.confidence
            if provenance.source_id in known_sources
            else self.boost_confidence(target.confidence)
        )
        upgraded_conf = round(min(MAX_CONFIDENCE, max(initial_conf, base_conf)), 4)

        new_node = self._create_and_link_dependencies(
            content=content,
            entity=claim_entity,
            attribute=claim_attr,
            value=claim_value,
            context_scope=claim_scope,
            allowed_roles=resolved_roles,
            valid_from=event_time,
            status=MemoryStatus.ACTIVE,
            confidence=upgraded_conf,
            provenance=upgraded_prov,
            decision_reason=(
                f"Upgraded provenance to higher-authority source '{provenance.source_id}' "
                f"({provenance.source_type.value}, verified={provenance.verified}); "
                f"confidence {target.confidence:.4f} -> {upgraded_conf:.4f}."
            ),
            depends_on_ids=depends_on_ids,
        )
        if len(merged_sources) > 1:
            new_node.corroboration_count = len(merged_sources)
            self.store.update_node(new_node)

        target.status = MemoryStatus.HISTORICAL
        target.valid_to = event_time
        target.decision_reason = (
            f"Confirmed and upgraded by higher-authority {new_node.id} "
            f"({provenance.source_type.value}) at {event_time.isoformat()}."
        )
        self.store.update_node(target)

        edge = self.store.add_edge(
            MemoryEdge(
                source_node_id=new_node.id,
                target_node_id=target.id,
                edge_type=EdgeType.CORROBORATES,
                reason=(
                    f"Higher-authority {provenance.source_type.value} confirmed "
                    f"existing value '{claim_value}'"
                ),
            )
        )

        return IngestionResult(
            action=ResolutionAction.MERGE,
            primary_node=new_node,
            affected_nodes=[target],
            edges_created=[edge],
            explanation=new_node.decision_reason or "",
        )
