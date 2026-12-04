"""
Hybrid LLM & Local Reasoning Adapter for MemoryMesh.

Design principle:
- Works 100% locally with ZERO API keys (deterministic parser + grounded templates).
- When GEMINI_API_KEY is present in `.env`, upgrades natural-language claim extraction
  and grounded answer synthesis using Google Gemini (prioritized over OpenAI).
- Automatically falls back to local mode if an API call times out or fails, so live
  hackathon demos never crash!
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import requests

from memorymesh.config import Settings, get_settings
from memorymesh.models import MemoryNode, MemoryStatus
from memorymesh.nl_parser import (
    _LEAD_ACTOR_PREFIX,
    _resolve_subject_entity,
    extract_nl_claim,
    extract_nl_claims,
)


class LLMAdapter:
    """Unified interface for Local, Gemini (Priority 1), and OpenAI (Priority 2) calls."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    @property
    def provider(self) -> str:
        """Return currently active provider: 'gemini', 'openai', or 'local'."""
        return self.settings.active_provider()

    def extract_claim(self, text: str, context_entity: Optional[str] = None) -> dict[str, Any]:
        """
        Convert a raw English sentence into a structured claim:
        {
            "entity": "...",
            "attribute": "...",
            "value": "...",
            "context_scope": {...}
        }
        Uses Gemini if configured, otherwise runs the fast local pattern extractor.
        """
        if self.provider == "gemini":
            gemini_result = self._extract_with_gemini(text)
            if gemini_result is not None:
                return gemini_result
        elif self.provider == "openai":
            openai_result = self._extract_with_openai(text)
            if openai_result is not None:
                return openai_result

        return self._extract_locally(text, context_entity=context_entity)

    def extract_claim_details(
        self,
        text: str,
        context_entity: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return rich structured claim + migration/temporal/historical metadata locally."""
        extracted = extract_nl_claim(text, context_entity=context_entity)
        return extracted.model_dump()

    def extract_claim_sequence(self, statements: list[str]) -> list[dict[str, Any]]:
        """Extract rich related claims across an ordered sequence of statements."""
        return [item.model_dump() for item in extract_nl_claims(statements)]

    def synthesize_answer(
        self,
        question: str,
        valid_memories: list[MemoryNode],
        superseded_or_rejected: Optional[list[MemoryNode]] = None,
    ) -> str:
        """
        Generate a clear, grounded answer from retrieved memories.
        Uses Gemini when configured, or a deterministic grounded summary locally.
        """
        if not valid_memories:
            return "No currently valid, authorized memory answers this question."

        if self.provider == "gemini":
            answer = self._answer_with_gemini(question, valid_memories, superseded_or_rejected or [])
            if answer:
                return answer
        elif self.provider == "openai":
            answer = self._answer_with_openai(question, valid_memories, superseded_or_rejected or [])
            if answer:
                return answer

        # Deterministic grounded response (zero hallucination risk)
        needs_review_nodes = [m for m in valid_memories if m.status == MemoryStatus.NEEDS_REVIEW]
        historical_nodes = [m for m in valid_memories if m.status == MemoryStatus.HISTORICAL]
        active_nodes = [m for m in valid_memories if m.status == MemoryStatus.ACTIVE]

        if needs_review_nodes and historical_nodes:
            header = (
                f"Based on {len(valid_memories)} retrieved memory record(s) "
                f"(includes HISTORICAL and NEEDS_REVIEW items requiring verification):"
            )
        elif needs_review_nodes:
            header = (
                f"Based on {len(valid_memories)} retrieved memory record(s) "
                f"(WARNING: {len(needs_review_nodes)} marked NEEDS_REVIEW and NOT verified):"
            )
        elif historical_nodes and not active_nodes:
            header = (
                f"Based on {len(valid_memories)} HISTORICAL memory record(s) "
                f"(superseded; no longer currently active):"
            )
        elif historical_nodes:
            header = (
                f"Based on {len(valid_memories)} retrieved memory record(s) "
                f"(includes HISTORICAL records):"
            )
        else:
            header = f"Based on {len(valid_memories)} active memory record(s):"

        lines = [header]
        for m in valid_memories:
            scope = f" [{m.context_scope}]" if m.context_scope else ""
            if m.status == MemoryStatus.NEEDS_REVIEW:
                tag = "[NEEDS_REVIEW - NOT VERIFIED]"
                reason = m.decision_reason or "Upstream dependency changed; verify before relying on this."
                lines.append(
                    f"- {tag} {m.content}{scope} (confidence={m.confidence:.2f}, "
                    f"source={m.provenance.source_type.value}) | Review warning: {reason}"
                )
            elif m.status == MemoryStatus.HISTORICAL:
                v_from = m.valid_from.isoformat()
                v_to = m.valid_to.isoformat() if m.valid_to is not None else "unknown"
                lines.append(
                    f"- [HISTORICAL {v_from} -> {v_to}] {m.content}{scope} "
                    f"(confidence={m.confidence:.2f}, source={m.provenance.source_type.value})"
                )
            else:
                lines.append(
                    f"- {m.content}{scope} (confidence={m.confidence:.2f}, source={m.provenance.source_type.value})"
                )
        if superseded_or_rejected:
            lines.append(
                f"Note: {len(superseded_or_rejected)} outdated/rejected/contested record(s) were excluded."
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Local Deterministic Extractor (Works 100% Offline)
    # ------------------------------------------------------------------
    def _extract_locally(self, text: str, context_entity: Optional[str] = None) -> dict[str, Any]:
        """
        Rule-based claim parser for common engineering & enterprise facts.
        Example: "Server A migrated to Python 3.12 in prod"
          -> entity="server_a", attribute="python_version", value="3.12", context_scope={"env": "prod"}
        """
        cleaned = text.strip().rstrip(".")
        lower = cleaned.lower()

        # Detect context tags like staging / prod / production / dev / work / personal
        context_scope: dict[str, str] = {}
        if re.search(r"\b(prod|production)\b", lower):
            context_scope["env"] = "prod"
        elif re.search(r"\bstaging\b", lower):
            context_scope["env"] = "staging"
        elif re.search(r"\b(dev|development)\b", lower):
            context_scope["env"] = "dev"

        # Remove trailing environment qualifier for cleaner value extraction
        text_no_env = re.sub(r"\s+in\s+(prod|production|staging|dev|development)\b", "", cleaned, flags=re.I).strip()

        # Pattern 0: "<Actor?> migrated/upgraded/moved/switched <Entity> from Python <old> to Python <new>"
        # or intransitive/passive "<Entity> (has/was)? migrated/switched from Python <old> to Python <new>"
        py_mig_match = re.match(
            rf"^{_LEAD_ACTOR_PREFIX}?(?:have\s+|has\s+)?(?:migrated|upgraded|moved|switched|transitioned)\s+"
            r"(?P<ent>.+?)\s+from\s+python\s+(?P<old>[\d.]+)\s+to\s+(?:python\s+)?(?P<val>[\d.]+)$",
            text_no_env,
            flags=re.I,
        ) or re.match(
            r"^(?P<ent>.+?)\s+(?:(?:has|have|was|were)\s+)?(?:migrated|upgraded|moved|switched|transitioned)\s+"
            r"from\s+python\s+(?P<old>[\d.]+)\s+to\s+(?:python\s+)?(?P<val>[\d.]+)$",
            text_no_env,
            flags=re.I,
        )
        if py_mig_match:
            ent_slug, _, _, _ = _resolve_subject_entity(py_mig_match.group("ent"), context_entity)
            return {
                "entity": ent_slug,
                "attribute": "python_version",
                "value": py_mig_match.group("val"),
                "context_scope": context_scope,
            }

        # Pattern 0a2: "<Actor?> moved/migrated/upgraded <Entity> from version <old> to version <new>"
        ver_mig_match = re.match(
            rf"^{_LEAD_ACTOR_PREFIX}?(?:have\s+|has\s+)?(?:migrated|upgraded|moved|switched|updated|transitioned)\s+"
            r"(?P<ent>.+?)\s+from\s+(?:version\s+|v)(?P<old>[A-Za-z0-9._-]+)\s+to\s+(?:version\s+|v)?(?P<val>[A-Za-z0-9._-]+)$",
            text_no_env,
            flags=re.I,
        ) or re.match(
            r"^(?P<ent>.+?)\s+(?:(?:has|have|was|were)\s+)?(?:migrated|upgraded|moved|switched|updated|transitioned)\s+"
            r"from\s+(?:version\s+|v)(?P<old>[A-Za-z0-9._-]+)\s+to\s+(?:version\s+|v)?(?P<val>[A-Za-z0-9._-]+)$",
            text_no_env,
            flags=re.I,
        )
        if ver_mig_match:
            ent_slug, _, _, _ = _resolve_subject_entity(ver_mig_match.group("ent"), context_entity)
            return {
                "entity": ent_slug,
                "attribute": "version",
                "value": ver_mig_match.group("val").strip(),
                "context_scope": context_scope,
            }

        # Pattern 0b: "<Actor> migrated/upgraded/moved/switched <Entity> to Python <val>"
        py_lead_match = re.match(
            rf"^{_LEAD_ACTOR_PREFIX}(?:have\s+|has\s+)?(?:migrated|upgraded|moved|switched)\s+"
            r"(?P<ent>.+?)\s+to\s+python\s+(?P<val>[\d.]+)$",
            text_no_env,
            flags=re.I,
        )
        if py_lead_match:
            ent_slug, _, _, _ = _resolve_subject_entity(py_lead_match.group("ent"), context_entity)
            return {
                "entity": ent_slug,
                "attribute": "python_version",
                "value": py_lead_match.group("val"),
                "context_scope": context_scope,
            }

        # Pattern 1: "<Entity> uses/is now running/migrated to/upgraded to/runs/still used/targets Python <version>"
        py_match = re.match(
            r"^(?P<ent>.+?)\s+(?:"
            r"(?:is|are|was|were)\s+(?:(?:now|still)\s+)?(?:running(?:\s+on)?|using)"
            r"|now\s+(?:runs(?:\s+on)?|uses)|uses|used|used to (?:use|run)|still\s+(?:uses|used|runs|ran)"
            r"|migrated to|upgraded to|moved to|runs on|runs|ran|switched to|targets"
            r")\s+python\s+(?P<val>[\d.]+)$",
            text_no_env,
            flags=re.I,
        )
        if py_match:
            ent_slug, _, _, _ = _resolve_subject_entity(py_match.group("ent"), context_entity)
            return {
                "entity": ent_slug,
                "attribute": "python_version",
                "value": py_match.group("val"),
                "context_scope": context_scope,
            }

        # Pattern 2: "<Entity>'s <attribute> is/was/changed to/updated to/upgraded to/set to/is now <value>"
        possessive_match = re.match(
            r"^(?P<ent>.+?)'s\s+(?P<attr>.+?)\s+(?:is|was|changed to|updated to|upgraded to|set to|is now)\s+(?P<val>.+)$",
            text_no_env,
            flags=re.I,
        )
        if possessive_match:
            return {
                "entity": self._slug(possessive_match.group("ent")),
                "attribute": self._slug(possessive_match.group("attr")),
                "value": possessive_match.group("val").strip(),
                "context_scope": context_scope,
            }

        # Pattern 2b: Passive lifecycle event "<Entity> was/has been/is upgraded|updated|migrated|..."
        lifecycle_match = re.match(
            r"^(?P<ent>[A-Za-z0-9_ -]+?)\s+(?:was|has been|is)\s+"
            r"(?P<ev>upgraded|updated|migrated|restarted|deployed|patched|deprecated)$",
            text_no_env,
            flags=re.I,
        )
        if lifecycle_match:
            ent_slug, _, _, _ = _resolve_subject_entity(lifecycle_match.group("ent"), context_entity)
            return {
                "entity": ent_slug,
                "attribute": "state",
                "value": lifecycle_match.group("ev").strip().lower(),
                "context_scope": context_scope,
            }

        # Pattern 3: "<Entity> <verb> <value>" fallback
        generic_match = re.match(
            r"^(?P<ent>[A-Za-z0-9_ -]+?)\s+(?:is|uses|has|migrated to|requires)\s+(?P<val>.+)$",
            text_no_env,
            flags=re.I,
        )
        if generic_match:
            return {
                "entity": self._slug(generic_match.group("ent")),
                "attribute": "state",
                "value": generic_match.group("val").strip(),
                "context_scope": context_scope,
            }

        return {
            "entity": self._slug(text_no_env[:40]),
            "attribute": "fact",
            "value": text_no_env,
            "context_scope": context_scope,
        }

    @staticmethod
    def _slug(value: str) -> str:
        """Normalize names like 'Server A' -> 'server_a'."""
        return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_") or "unknown"

    # ------------------------------------------------------------------
    # Priority 1: Google Gemini REST Integration
    # ------------------------------------------------------------------
    def _extract_with_gemini(self, text: str) -> Optional[dict[str, Any]]:
        """Call Gemini API to extract structured (entity, attribute, value, context_scope)."""
        prompt = (
            "Extract a single structured fact from the text below as valid JSON with keys: "
            '"entity" (lowercase snake_case), "attribute" (lowercase snake_case), '
            '"value" (string), and "context_scope" (object of string key/values, e.g. {"env":"prod"} or {}).\n'
            f"Text: {text}"
        )
        raw = self._call_gemini(prompt, expect_json=True)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if all(k in data for k in ("entity", "attribute", "value")):
                data.setdefault("context_scope", {})
                return data
        except json.JSONDecodeError:
            return None
        return None

    def _answer_with_gemini(
        self,
        question: str,
        valid_memories: list[MemoryNode],
        excluded: list[MemoryNode],
    ) -> Optional[str]:
        """Ask Gemini to answer strictly from authorized MemoryMesh nodes."""
        valid_lines: list[str] = []
        for m in valid_memories:
            if m.status == MemoryStatus.NEEDS_REVIEW:
                valid_lines.append(
                    f"- [{m.id}] [NEEDS_REVIEW - NOT VERIFIED] {m.content} "
                    f"(confidence={m.confidence:.2f}, source={m.provenance.source_type.value}, "
                    f"review_warning={m.decision_reason})"
                )
            elif m.status == MemoryStatus.HISTORICAL:
                v_from = m.valid_from.isoformat()
                v_to = m.valid_to.isoformat() if m.valid_to is not None else "unknown"
                valid_lines.append(
                    f"- [{m.id}] [HISTORICAL {v_from} -> {v_to}] {m.content} "
                    f"(confidence={m.confidence:.2f}, source={m.provenance.source_type.value})"
                )
            else:
                valid_lines.append(
                    f"- [{m.id}] {m.content} (confidence={m.confidence:.2f}, source={m.provenance.source_type.value})"
                )
        valid_block = "\n".join(valid_lines)
        excluded_block = "\n".join(
            f"- [{m.id}] {m.content} (status={m.status.value}, reason={m.decision_reason})"
            for m in excluded
        )
        prompt = (
            "You are MemoryMesh, a conflict-aware AI memory assistant.\n"
            "Answer the user question using ONLY the RETRIEVED MEMORIES below.\n"
            "NEVER attribute a fact from one entity (e.g., gateway_service or inventory_service) "
            "to a different entity asked about (e.g., payment_gateway).\n"
            "If RETRIEVED MEMORIES span multiple distinct entities, clearly identify which entity "
            "each value belongs to and qualify ambiguous entity matches as needing review rather than asserting an unsupported value.\n"
            "If any memory is marked [NEEDS_REVIEW - NOT VERIFIED], you MUST attach its review warning "
            "and MUST NEVER present it as a verified fact.\n"
            "If any memory is marked [HISTORICAL ...], clearly state its historical validity window "
            "and NEVER present it as currently active.\n"
            "Briefly mention if any outdated or rejected memories were ignored.\n\n"
            f"Question: {question}\n\n"
            f"RETRIEVED MEMORIES:\n{valid_block}\n\n"
            f"EXCLUDED (HISTORICAL/REJECTED/CONTESTED):\n{excluded_block or 'None'}"
        )
        return self._call_gemini(prompt, expect_json=False)

    def _call_gemini(self, prompt: str, expect_json: bool = False) -> Optional[str]:
        """Make a safe REST call to Google Gemini; return None on any network/API error."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent"
        )
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
        }
        if expect_json:
            payload["generationConfig"] = {"responseMimeType": "application/json"}

        try:
            resp = requests.post(
                url,
                headers={"x-goog-api-key": self.settings.gemini_api_key},
                json=payload,
                timeout=12,
            )
            resp.raise_for_status()
            body = resp.json()
            return body["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Priority 2: OpenAI REST Integration (Optional Fallback)
    # ------------------------------------------------------------------
    def _extract_with_openai(self, text: str) -> Optional[dict[str, Any]]:
        """Optional OpenAI structured claim extraction."""
        prompt = (
            "Return JSON with keys entity (snake_case), attribute (snake_case), value (string), "
            f"context_scope (object) for: {text}"
        )
        raw = self._call_openai(prompt)
        if not raw:
            return None
        try:
            data = json.loads(raw)
            if all(k in data for k in ("entity", "attribute", "value")):
                data.setdefault("context_scope", {})
                return data
        except json.JSONDecodeError:
            return None
        return None

    def _answer_with_openai(
        self,
        question: str,
        valid_memories: list[MemoryNode],
        excluded: list[MemoryNode],
    ) -> Optional[str]:
        """Optional OpenAI grounded synthesis."""
        valid_lines = [
            (
                f"- [NEEDS_REVIEW - NOT VERIFIED] {m.content} (review_warning={m.decision_reason})"
                if m.status == MemoryStatus.NEEDS_REVIEW
                else f"- {m.content}"
            )
            for m in valid_memories
        ]
        valid_block = "\n".join(valid_lines)
        prompt = (
            "Answer using only these memories. Never present NEEDS_REVIEW items as verified facts; "
            "include their review warnings:\n"
            f"{valid_block}\n\nQuestion: {question}"
        )
        return self._call_openai(prompt)

    def _call_openai(self, prompt: str) -> Optional[str]:
        """Safe OpenAI chat-completions REST call."""
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                json={
                    "model": self.settings.openai_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
                timeout=12,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return None
