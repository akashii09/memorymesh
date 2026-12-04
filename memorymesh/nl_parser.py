"""
Deterministic Natural-Language Temporal & Context Reasoning for MemoryMesh (Sprint 3).

Design guarantees:
- Works 100% offline with zero external dependencies.
- Never silently reads machine wall-clock time (`datetime.now()`) for relative
  expressions: relative dates ('last month', 'since Monday', 'yesterday', etc.)
  require an explicit `reference_time`, otherwise they are marked ungrounded.
- Never guesses missing or ambiguous context scopes or vague dates ('recently',
  'Q3' without year, conflicting scopes like 'prod or staging').
"""

from __future__ import annotations

import calendar
from datetime import datetime, timedelta, timezone
import re
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

_MONTH_NAMES: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_ENV_ALIASES: dict[str, str] = {
    "prod": "prod",
    "production": "prod",
    "staging": "staging",
    "dev": "dev",
    "development": "dev",
}


class TemporalParseResult(BaseModel):
    """Structured result of parsing temporal expressions from natural language."""

    status: Literal[
        "grounded",
        "current_unanchored",
        "historical_unanchored",
        "ungrounded",
        "ambiguous",
        "none",
    ]
    temporal_role: Literal[
        "current",
        "past_point",
        "since_anchor",
        "historical_reference",
        "unspecified",
    ]
    expression: Optional[str] = None
    resolved_time: Optional[datetime] = None
    needs_clarification: bool = False
    reason: str = ""


class ContextParseResult(BaseModel):
    """Structured result of extracting explicit context scopes without guessing."""

    context_scope: dict[str, str] = Field(default_factory=dict)
    ambiguous: bool = False
    needs_clarification: bool = False
    reason: str = ""


class NLClaimExtraction(BaseModel):
    """Combined claim + temporal + context extraction output."""

    entity: str
    attribute: str
    value: str
    context_scope: dict[str, str] = Field(default_factory=dict)
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    status_hint: Literal["active", "historical", "unspecified"] = "unspecified"
    relationship: Optional[str] = None
    historical_context: bool = False
    anaphoric_subject: bool = False
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    temporal: TemporalParseResult
    context: ContextParseResult


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _subtract_one_month(ref: datetime) -> datetime:
    """Subtract one calendar month from `ref`, clamping day to target month's length."""
    year = ref.year
    month = ref.month - 1
    if month == 0:
        month = 12
        year -= 1
    max_day = calendar.monthrange(year, month)[1]
    day = min(ref.day, max_day)
    return ref.replace(year=year, month=month, day=day)


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_") or "unknown"


def parse_temporal_expression(
    text: str,
    reference_time: Optional[datetime] = None,
) -> TemporalParseResult:
    """
    Parse explicit or relative temporal expressions deterministically.

    Relative expressions ('last month', 'since Monday', 'yesterday', 'last week',
    'today', 'N days/weeks ago') are grounded ONLY when `reference_time` is provided;
    otherwise they return status='ungrounded' with needs_clarification=True.
    Ambiguous expressions ('recently', 'Q3' without year, slash dates, month-day
    without year) are never guessed.
    """
    ref_utc = _ensure_utc(reference_time) if reference_time is not None else None
    has_historical_cue = bool(
        re.search(
            r"\b(previously|previous|prior|formerly|historically|used to|in the past|still used)\b",
            text,
            flags=re.I,
        )
    )
    has_current_cue = bool(
        re.search(r"\b(currently|right now|as of now|now)\b", text, flags=re.I)
    )

    # 1. Explicit ISO date: YYYY-MM-DD
    iso_match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        try:
            dt = datetime(y, m, d, tzinfo=timezone.utc)
        except ValueError:
            return TemporalParseResult(
                status="ambiguous",
                temporal_role="past_point",
                expression=iso_match.group(0),
                needs_clarification=True,
                reason=f"Invalid calendar date '{iso_match.group(0)}'.",
            )
        return TemporalParseResult(
            status="grounded",
            temporal_role="historical_reference" if has_historical_cue else "past_point",
            expression=iso_match.group(0),
            resolved_time=dt,
            needs_clarification=False,
            reason=f"Grounded explicit ISO date '{iso_match.group(0)}'.",
        )

    # 2. Explicit written date: "October 15, 2026" or "15 October 2026"
    month_pattern = "|".join(_MONTH_NAMES.keys())
    mdy_match = re.search(
        rf"\b(?P<mon>{month_pattern})\s+(?P<day>\d{{1,2}})(?:,|\s)+(?P<year>\d{{4}})\b",
        text,
        flags=re.I,
    )
    dmy_match = re.search(
        rf"\b(?P<day>\d{{1,2}})\s+(?P<mon>{month_pattern})(?:,|\s)+(?P<year>\d{{4}})\b",
        text,
        flags=re.I,
    )
    written_match = mdy_match or dmy_match
    if written_match:
        mon = _MONTH_NAMES[written_match.group("mon").lower()]
        day = int(written_match.group("day"))
        year = int(written_match.group("year"))
        try:
            dt = datetime(year, mon, day, tzinfo=timezone.utc)
        except ValueError:
            return TemporalParseResult(
                status="ambiguous",
                temporal_role="past_point",
                expression=written_match.group(0),
                needs_clarification=True,
                reason=f"Invalid written date '{written_match.group(0)}'.",
            )
        return TemporalParseResult(
            status="grounded",
            temporal_role="historical_reference" if has_historical_cue else "past_point",
            expression=written_match.group(0),
            resolved_time=dt,
            needs_clarification=False,
            reason=f"Grounded explicit date '{written_match.group(0)}'.",
        )

    # 3. Explicit year-month YYYY-MM
    ym_match = re.search(r"\b(\d{4})-(\d{2})\b", text)
    if ym_match:
        y, m = int(ym_match.group(1)), int(ym_match.group(2))
        try:
            dt = datetime(y, m, 1, tzinfo=timezone.utc)
        except ValueError:
            return TemporalParseResult(
                status="ambiguous",
                temporal_role="past_point",
                expression=ym_match.group(0),
                needs_clarification=True,
                reason=f"Invalid year-month '{ym_match.group(0)}'.",
            )
        return TemporalParseResult(
            status="grounded",
            temporal_role="past_point",
            expression=ym_match.group(0),
            resolved_time=dt,
            needs_clarification=False,
            reason=f"Grounded year-month '{ym_match.group(0)}' to start of month.",
        )

    # 4. Ambiguous / ungroundable expressions (never guess!)
    slash_date = re.search(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", text)
    if slash_date:
        return TemporalParseResult(
            status="ambiguous",
            temporal_role="past_point",
            expression=slash_date.group(0),
            needs_clarification=True,
            reason=f"Slash date '{slash_date.group(0)}' is ambiguous (MM/DD vs DD/MM or missing year).",
        )

    partial_md = re.search(
        rf"\b(?:on|since|before|after|as of)\s+(?:(?P<mon>{month_pattern})\s+\d{{1,2}}|\d{{1,2}}\s+(?P<mon2>{month_pattern}))\b",
        text,
        flags=re.I,
    )
    if partial_md:
        return TemporalParseResult(
            status="ambiguous",
            temporal_role="past_point",
            expression=partial_md.group(0),
            needs_clarification=True,
            reason=f"Date expression '{partial_md.group(0)}' is missing a year and cannot be grounded safely.",
        )

    vague_match = re.search(
        r"\b(recently|lately|a while back|sometime earlier|earlier this year|last quarter|next quarter|"
        r"next month|next week|this week|a few days ago|a few weeks ago|several days ago|soon|some time ago)\b",
        text,
        flags=re.I,
    )
    if vague_match:
        return TemporalParseResult(
            status="ambiguous",
            temporal_role="unspecified",
            expression=vague_match.group(0),
            needs_clarification=True,
            reason=f"Vague temporal expression '{vague_match.group(0)}' cannot be mapped to a timestamp.",
        )

    quarter_no_year = re.search(r"\bQ[1-4]\b", text, flags=re.I)
    if quarter_no_year and not re.search(r"\b\d{4}\b", text):
        return TemporalParseResult(
            status="ambiguous",
            temporal_role="unspecified",
            expression=quarter_no_year.group(0),
            needs_clarification=True,
            reason=f"Quarter reference '{quarter_no_year.group(0)}' lacks a calendar year.",
        )

    # 5. Relative "since <Weekday>"
    since_wd = re.search(
        r"\bsince\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        text,
        flags=re.I,
    )
    if since_wd:
        expr = since_wd.group(0)
        if ref_utc is None:
            return TemporalParseResult(
                status="ungrounded",
                temporal_role="since_anchor",
                expression=expr,
                needs_clarification=True,
                reason=f"Relative expression '{expr}' requires an explicit reference_time.",
            )
        target_wd = _WEEKDAYS[since_wd.group(1).lower()]
        days_back = (ref_utc.weekday() - target_wd) % 7
        anchor_day = (ref_utc - timedelta(days=days_back)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return TemporalParseResult(
            status="grounded",
            temporal_role="since_anchor",
            expression=expr,
            resolved_time=anchor_day,
            needs_clarification=False,
            reason=f"Grounded '{expr}' relative to {ref_utc.isoformat()} -> {anchor_day.isoformat()}.",
        )

    # 6. Relative "last month"
    last_month = re.search(r"\blast month\b", text, flags=re.I)
    if last_month:
        expr = last_month.group(0)
        if ref_utc is None:
            return TemporalParseResult(
                status="ungrounded",
                temporal_role="past_point",
                expression=expr,
                needs_clarification=True,
                reason="Relative expression 'last month' requires an explicit reference_time.",
            )
        resolved = _subtract_one_month(ref_utc)
        return TemporalParseResult(
            status="grounded",
            temporal_role="past_point",
            expression=expr,
            resolved_time=resolved,
            needs_clarification=False,
            reason=f"Grounded 'last month' relative to {ref_utc.isoformat()} -> {resolved.isoformat()}.",
        )

    # 7. Relative "last week" / "yesterday" / "today" / "N days|weeks ago"
    rel_ago = re.search(r"\b(\d+)\s+(day|days|week|weeks)\s+ago\b", text, flags=re.I)
    if rel_ago:
        expr = rel_ago.group(0)
        if ref_utc is None:
            return TemporalParseResult(
                status="ungrounded",
                temporal_role="past_point",
                expression=expr,
                needs_clarification=True,
                reason=f"Relative expression '{expr}' requires an explicit reference_time.",
            )
        qty = int(rel_ago.group(1))
        unit = rel_ago.group(2).lower()
        delta = timedelta(weeks=qty) if unit.startswith("week") else timedelta(days=qty)
        resolved = ref_utc - delta
        return TemporalParseResult(
            status="grounded",
            temporal_role="past_point",
            expression=expr,
            resolved_time=resolved,
            needs_clarification=False,
            reason=f"Grounded '{expr}' relative to {ref_utc.isoformat()} -> {resolved.isoformat()}.",
        )

    for phrase, delta in (("last week", timedelta(days=7)), ("yesterday", timedelta(days=1)), ("today", timedelta(days=0))):
        m_rel = re.search(rf"\b{phrase}\b", text, flags=re.I)
        if m_rel:
            if ref_utc is None:
                return TemporalParseResult(
                    status="ungrounded",
                    temporal_role="current" if phrase == "today" else "past_point",
                    expression=m_rel.group(0),
                    needs_clarification=True,
                    reason=f"Relative expression '{m_rel.group(0)}' requires an explicit reference_time.",
                )
            resolved = ref_utc - delta
            return TemporalParseResult(
                status="grounded",
                temporal_role="current" if phrase == "today" else "past_point",
                expression=m_rel.group(0),
                resolved_time=resolved,
                needs_clarification=False,
                reason=f"Grounded '{m_rel.group(0)}' relative to {ref_utc.isoformat()}.",
            )

    # 8. "currently" / "right now" / "as of now" / "now"
    if has_current_cue:
        m_cur = re.search(r"\b(currently|right now|as of now|now)\b", text, flags=re.I)
        expr = m_cur.group(0) if m_cur else "currently"
        if ref_utc is not None:
            return TemporalParseResult(
                status="grounded",
                temporal_role="current",
                expression=expr,
                resolved_time=ref_utc,
                needs_clarification=False,
                reason=f"Grounded '{expr}' to reference_time {ref_utc.isoformat()}.",
            )
        return TemporalParseResult(
            status="current_unanchored",
            temporal_role="current",
            expression=expr,
            resolved_time=None,
            needs_clarification=False,
            reason=f"Current-state cue '{expr}' targets active memories without a fixed timestamp.",
        )

    # 9. Historical cue without specific timestamp ("previously", "previous", "prior", "used to", "still used")
    if has_historical_cue:
        m_hist = re.search(
            r"\b(previously|previous|prior|formerly|historically|used to|in the past|still used)\b",
            text,
            flags=re.I,
        )
        expr = m_hist.group(0) if m_hist else "previously"
        return TemporalParseResult(
            status="historical_unanchored",
            temporal_role="historical_reference",
            expression=expr,
            resolved_time=None,
            needs_clarification=False,
            reason=f"Historical reference '{expr}' without a specific timestamp.",
        )

    return TemporalParseResult(
        status="none",
        temporal_role="unspecified",
        needs_clarification=False,
        reason="No temporal expression detected.",
    )


def parse_context_scope(text: str) -> ContextParseResult:
    """
    Extract explicit context scopes (env, project, customer, region, channel, tier).
    Never guesses missing scopes or resolves ambiguous disjunctive/conflicting scopes.
    """
    # Check for explicit disjunctive or multi-value ambiguity first
    ambiguous_patterns = (
        r"\b(?:both\s+.+?\s+and\s+.+?\s+(?:environments?|envs?|projects?|customers?|clients?))\b",
        r"\b(?:either\s+)?(?:prod|production|staging|dev|development)\s+(?:or|and)\s+(?:prod|production|staging|dev|development)\b",
        r"\b(?:in|for|on|under)\s+(?:the\s+)?(?:prod|production|staging|dev|development)\s*/\s*(?:prod|production|staging|dev|development)\b",
        r"\b(?:project|customer|client|env|environment|region|channel|tier)\s*[:=]?\s*[A-Za-z0-9_-]+\s*/\s*[A-Za-z0-9_-]+\b",
        r"\b(?:between\s+)?(?:project|customer|client)\s+[A-Za-z0-9_-]+\s+(?:or|and)\s+(?:project\s+|customer\s+|client\s+)?[A-Za-z0-9_-]+\b",
        r"\ball\s+(?:environments?|projects?|customers?)\b",
    )
    for pat in ambiguous_patterns:
        m_amb = re.search(pat, text, flags=re.I)
        if m_amb:
            return ContextParseResult(
                context_scope={},
                ambiguous=True,
                needs_clarification=True,
                reason=f"Ambiguous or multi-scope phrase '{m_amb.group(0)}'; refusing to guess.",
            )

    scope: dict[str, str] = {}
    conflicts: list[str] = []

    def _assign(key: str, raw_val: str) -> None:
        val = _slug(raw_val)
        if key == "env":
            val = _ENV_ALIASES.get(val, val)
        if key in scope and scope[key] != val:
            conflicts.append(f"{key}: '{scope[key]}' vs '{val}'")
        else:
            scope[key] = val

    # Explicit environment scope (requires preposition or key=value marker to avoid entity names like "Prod Vault")
    for m in re.finditer(
        r"\b(?:in|for|on|under)\s+(?:the\s+)?(?P<env>prod|production|staging|dev|development)(?:\s+environment|\s+env)?\b"
        r"|\benv(?:ironment)?\s*[:=]\s*(?P<env_kv>prod|production|staging|dev|development)\b",
        text,
        flags=re.I,
    ):
        _assign("env", m.group("env") or m.group("env_kv"))

    # Explicit project scope
    for m in re.finditer(
        r"\b(?:in|for|under|on)\s+project\s+(?P<proj>[A-Za-z0-9_-]+)\b"
        r"|\bproject\s*[:=]\s*(?P<proj_kv>[A-Za-z0-9_-]+)\b",
        text,
        flags=re.I,
    ):
        _assign("project", m.group("proj") or m.group("proj_kv"))

    # Explicit customer / client scope
    for m in re.finditer(
        r"\b(?:in|for|under|on)\s+(?:customer|client)\s+(?P<cust>[A-Za-z0-9_-]+)\b"
        r"|\b(?:customer|client)\s*[:=]\s*(?P<cust_kv>[A-Za-z0-9_-]+)\b",
        text,
        flags=re.I,
    ):
        _assign("customer", m.group("cust") or m.group("cust_kv"))

    # Explicit region / channel / tier markers
    for m in re.finditer(
        r"\b(?:in|for|on)\s+(?:the\s+)?(?P<reg>[A-Za-z0-9_-]+)\s+region\b"
        r"|\bregion\s*[:=]\s*(?P<reg_kv>[A-Za-z0-9_-]+)\b",
        text,
        flags=re.I,
    ):
        _assign("region", m.group("reg") or m.group("reg_kv"))

    for m in re.finditer(
        r"\b(?:in|for|on)\s+(?:the\s+)?(?P<chan>[A-Za-z0-9_-]+)\s+channel\b"
        r"|\bchannel\s*[:=]\s*(?P<chan_kv>[A-Za-z0-9_-]+)\b",
        text,
        flags=re.I,
    ):
        _assign("channel", m.group("chan") or m.group("chan_kv"))

    for m in re.finditer(
        r"\b(?:in|for|on)\s+(?:the\s+)?(?P<tier>[A-Za-z0-9_-]+)\s+tier\b"
        r"|\btier\s*[:=]\s*(?P<tier_kv>[A-Za-z0-9_-]+)\b",
        text,
        flags=re.I,
    ):
        _assign("tier", m.group("tier") or m.group("tier_kv"))

    if conflicts:
        return ContextParseResult(
            context_scope={},
            ambiguous=True,
            needs_clarification=True,
            reason=f"Conflicting scope values in text ({', '.join(conflicts)}); refusing to guess.",
        )

    return ContextParseResult(
        context_scope=scope,
        ambiguous=False,
        needs_clarification=False,
        reason="Extracted explicit context scope(s)." if scope else "No explicit context scope specified.",
    )


_ANAPHORIC_SUBJECT_RE = re.compile(
    r"^(?:"
    r"(?:the\s+)?(?:previous|prior|old|earlier|former|current|new|same)\s+"
    r"(?:deployment|release|version|build|server|service|instance|setup|environment)"
    r"|it|that\s+(?:server|service|deployment|release|instance)"
    r"|this\s+(?:server|service|deployment|release|instance)"
    r")$",
    flags=re.I,
)

_OF_ENTITY_SUBJECT_RE = re.compile(
    r"^(?:the\s+)?(?:previous|prior|old|earlier|former|current|new)\s+"
    r"(?:deployment|release|version|build|runtime|setup)\s+of\s+(?P<ent>.+)$",
    flags=re.I,
)

_LEAD_ACTOR_PREFIX = r"(?:(?:we(?:\s+have)?|our\s+team|the\s+team|engineers?|ops)\s+)"


def _resolve_subject_entity(
    raw_subject: str,
    context_entity: Optional[str] = None,
) -> tuple[str, bool, bool, Optional[str]]:
    """
    Normalize a subject phrase into `(entity_slug, anaphoric_subject, needs_clarification, reason)`.
    Resolves implicit subjects (e.g. 'The previous deployment') only when `context_entity` is supplied.
    """
    cleaned = raw_subject.strip()
    of_match = _OF_ENTITY_SUBJECT_RE.match(cleaned)
    if of_match:
        return _slug(of_match.group("ent")), False, False, None

    if _ANAPHORIC_SUBJECT_RE.match(cleaned):
        if context_entity and context_entity.strip():
            return _slug(context_entity), True, False, None
        return (
            _slug(cleaned),
            True,
            True,
            f"Statement references an implicit subject ('{cleaned}') without naming the target entity.",
        )

    return _slug(cleaned), False, False, None


def strip_temporal_and_context_clauses(text: str) -> str:
    """Remove recognized temporal and context qualifiers to expose the core claim."""
    cleaned = text.strip().rstrip(".")
    month_pattern = "|".join(_MONTH_NAMES.keys())

    patterns = (
        rf"\b(?:(?:on|as of|since|before)\s+)?(?:{month_pattern})\s+\d{{1,2}}(?:,|\s)+\d{{4}}\b",
        rf"\b(?:(?:on|as of|since|before)\s+)?\d{{1,2}}\s+(?:{month_pattern})(?:,|\s)+\d{{4}}\b",
        r"\b(?:(?:on|as of|since|before)\s+)?\d{4}-\d{2}(?:-\d{2})?\b",
        r"\b(?:since\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b",
        r"\b(?:\d+\s+(?:day|days|week|weeks)\s+ago)\b",
        r"\b(?:last month|last week|yesterday|today|currently|right now|as of now|now|previously|formerly|historically)\b",
        r"\b(?:in|for|on|under)\s+(?:the\s+)?(?:prod|production|staging|dev|development)(?:\s+environment|\s+env)?\b",
        r"\benv(?:ironment)?\s*[:=]\s*(?:prod|production|staging|dev|development)\b",
        r"\b(?:in|for|under|on)\s+project\s+[A-Za-z0-9_-]+\b",
        r"\bproject\s*[:=]\s*[A-Za-z0-9_-]+\b",
        r"\b(?:in|for|under|on)\s+(?:customer|client)\s+[A-Za-z0-9_-]+\b",
        r"\b(?:customer|client)\s*[:=]\s*[A-Za-z0-9_-]+\b",
        r"\b(?:in|for|on)\s+(?:the\s+)?[A-Za-z0-9_-]+\s+(?:region|channel|tier)\b",
        r"\b(?:region|channel|tier)\s*[:=]\s*[A-Za-z0-9_-]+\b",
    )
    for pat in patterns:
        cleaned = re.sub(pat, " ", cleaned, flags=re.I)

    # Collapse extra spaces and dangling punctuation/commas
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.")
    return cleaned


def extract_nl_claim(
    text: str,
    reference_time: Optional[datetime] = None,
    context_entity: Optional[str] = None,
) -> NLClaimExtraction:
    """
    Extract structured (entity, attribute, value), explicit context_scope,
    migration/transition metadata (old_value, new_value, status_hint, historical_context),
    and grounded/ambiguous temporal metadata from natural language.
    """
    temporal = parse_temporal_expression(text, reference_time=reference_time)
    context = parse_context_scope(text)
    core = strip_temporal_and_context_clauses(text)

    def _combine_clarification(
        subj_clarify: bool,
        subj_reason: Optional[str],
    ) -> tuple[bool, Optional[str]]:
        if temporal.needs_clarification:
            return True, temporal.reason
        if context.needs_clarification:
            return True, context.reason
        if subj_clarify:
            return True, subj_reason
        return False, None

    # Pattern M1: "<Actor?> migrated/upgraded/moved/switched <Entity> from Python <old> to Python <new>"
    # or intransitive/passive "<Entity> (has/was)? migrated/switched from Python <old> to Python <new>"
    py_mig_match = re.match(
        rf"^{_LEAD_ACTOR_PREFIX}?(?:have\s+|has\s+)?(?:migrated|upgraded|moved|switched|transitioned)\s+"
        r"(?P<ent>.+?)\s+from\s+python\s+(?P<old>[\d.]+)\s+to\s+(?:python\s+)?(?P<val>[\d.]+)$",
        core,
        flags=re.I,
    ) or re.match(
        r"^(?P<ent>.+?)\s+(?:(?:has|have|was|were)\s+)?(?:migrated|upgraded|moved|switched|transitioned)\s+"
        r"from\s+python\s+(?P<old>[\d.]+)\s+to\s+(?:python\s+)?(?P<val>[\d.]+)$",
        core,
        flags=re.I,
    )
    if py_mig_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            py_mig_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        return NLClaimExtraction(
            entity=ent_slug,
            attribute="python_version",
            value=py_mig_match.group("val"),
            context_scope=context.context_scope,
            old_value=py_mig_match.group("old"),
            new_value=py_mig_match.group("val"),
            status_hint="active",
            relationship="migrated_from_to",
            historical_context=True,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern M2: "<Actor?> migrated/updated <Entity>'s <attribute> from <old> to <new>"
    poss_mig_match = re.match(
        rf"^{_LEAD_ACTOR_PREFIX}?(?:have\s+|has\s+)?(?:migrated|upgraded|moved|changed|updated|switched)\s+"
        r"(?P<ent>.+?)'s\s+(?P<attr>.+?)\s+from\s+(?P<old>.+?)\s+to\s+(?P<val>.+)$",
        core,
        flags=re.I,
    )
    if poss_mig_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            poss_mig_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        return NLClaimExtraction(
            entity=ent_slug,
            attribute=_slug(poss_mig_match.group("attr")),
            value=poss_mig_match.group("val").strip(),
            context_scope=context.context_scope,
            old_value=poss_mig_match.group("old").strip(),
            new_value=poss_mig_match.group("val").strip(),
            status_hint="active",
            relationship="migrated_from_to",
            historical_context=True,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern M3: "<Actor?> moved/migrated/upgraded <Entity> from version <old> to version <new>"
    ver_mig_match = re.match(
        rf"^{_LEAD_ACTOR_PREFIX}?(?:have\s+|has\s+)?(?:migrated|upgraded|moved|switched|updated|transitioned)\s+"
        r"(?P<ent>.+?)\s+from\s+(?:version\s+|v)(?P<old>[A-Za-z0-9._-]+)\s+to\s+(?:version\s+|v)?(?P<val>[A-Za-z0-9._-]+)$",
        core,
        flags=re.I,
    ) or re.match(
        r"^(?P<ent>.+?)\s+(?:(?:has|have|was|were)\s+)?(?:migrated|upgraded|moved|switched|updated|transitioned)\s+"
        r"from\s+(?:version\s+|v)(?P<old>[A-Za-z0-9._-]+)\s+to\s+(?:version\s+|v)?(?P<val>[A-Za-z0-9._-]+)$",
        core,
        flags=re.I,
    )
    if ver_mig_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            ver_mig_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        old_v = ver_mig_match.group("old").strip()
        new_v = ver_mig_match.group("val").strip()
        return NLClaimExtraction(
            entity=ent_slug,
            attribute="version",
            value=new_v,
            context_scope=context.context_scope,
            old_value=old_v,
            new_value=new_v,
            status_hint="active",
            relationship="migrated_from_to",
            historical_context=True,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern P0b: "<Actor> migrated/upgraded/moved/switched <Entity> to Python <val>"
    py_lead_match = re.match(
        rf"^{_LEAD_ACTOR_PREFIX}(?:have\s+|has\s+)?(?P<verb>migrated|upgraded|moved|switched)\s+"
        r"(?P<ent>.+?)\s+to\s+python\s+(?P<val>[\d.]+)$",
        core,
        flags=re.I,
    )
    if py_lead_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            py_lead_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        val = py_lead_match.group("val")
        return NLClaimExtraction(
            entity=ent_slug,
            attribute="python_version",
            value=val,
            context_scope=context.context_scope,
            new_value=val,
            status_hint="active",
            relationship="migration",
            historical_context=False,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern 1: Python runtime claim (current, migration, or historical)
    py_match = re.match(
        r"^(?P<ent>.+?)\s+(?P<verb>"
        r"(?:is|are|was|were)\s+(?:still\s+)?(?:running(?:\s+on)?|using)"
        r"|uses|used|used to (?:use|run)|still\s+(?:uses|used|runs|ran)"
        r"|migrated to|upgraded to|moved to|runs on|runs|ran|switched to|targets"
        r")\s+python\s+(?P<val>[\d.]+)$",
        core,
        flags=re.I,
    )
    if py_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            py_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        verb_lower = py_match.group("verb").lower()
        val = py_match.group("val")
        is_hist = (
            temporal.temporal_role == "historical_reference"
            or bool(re.search(r"\b(?:used|ran|was|were|still used)\b", verb_lower))
        )
        is_mig = bool(re.search(r"\b(?:migrated|upgraded|moved|switched)\b", verb_lower))
        return NLClaimExtraction(
            entity=ent_slug,
            attribute="python_version",
            value=val,
            context_scope=context.context_scope,
            old_value=val if is_hist else None,
            new_value=None if is_hist else val,
            status_hint="historical" if is_hist else "active",
            relationship="historical_state" if is_hist else ("migration" if is_mig else "current_state"),
            historical_context=is_hist,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern 2: "<Entity>'s <attribute> <verb> <value>"
    poss_match = re.match(
        r"^(?P<ent>.+?)'s\s+(?P<attr>.+?)\s+(?P<verb>is|was|changed to|updated to|upgraded to|set to|is now|became|remains)\s+(?P<val>.+)$",
        core,
        flags=re.I,
    )
    if poss_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            poss_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        verb_lower = poss_match.group("verb").lower()
        val = poss_match.group("val").strip()
        is_hist = temporal.temporal_role == "historical_reference" or verb_lower == "was"
        return NLClaimExtraction(
            entity=ent_slug,
            attribute=_slug(poss_match.group("attr")),
            value=val,
            context_scope=context.context_scope,
            old_value=val if is_hist else None,
            new_value=None if is_hist else val,
            status_hint="historical" if is_hist else "active",
            relationship="historical_state" if is_hist else "current_state",
            historical_context=is_hist,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern 2b: Passive lifecycle event "<Entity> was/has been/is upgraded|updated|migrated|restarted|deployed|patched"
    lifecycle_match = re.match(
        r"^(?P<ent>[A-Za-z0-9_ -]+?)\s+(?:was|has been|is)\s+"
        r"(?P<ev>upgraded|updated|migrated|restarted|deployed|patched|deprecated)$",
        core,
        flags=re.I,
    )
    if lifecycle_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            lifecycle_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        ev_val = lifecycle_match.group("ev").strip().lower()
        return NLClaimExtraction(
            entity=ent_slug,
            attribute="state",
            value=ev_val,
            context_scope=context.context_scope,
            new_value=ev_val,
            status_hint="active",
            relationship="lifecycle_event",
            historical_context=False,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    # Pattern 3: "<Entity> uses/migrated to/switched to/requires <value>"
    verb_match = re.match(
        r"^(?P<ent>[A-Za-z0-9_ -]+?)\s+(?P<verb>is|was|uses|has|migrated to|switched to|requires)\s+(?P<val>.+)$",
        core,
        flags=re.I,
    )
    if verb_match:
        ent_slug, anaphoric, subj_clar, subj_reason = _resolve_subject_entity(
            verb_match.group("ent"), context_entity
        )
        need_clar, clar_reason = _combine_clarification(subj_clar, subj_reason)
        verb_lower = verb_match.group("verb").lower()
        val = verb_match.group("val").strip()
        is_hist = temporal.temporal_role == "historical_reference" or verb_lower == "was"
        return NLClaimExtraction(
            entity=ent_slug,
            attribute="state",
            value=val,
            context_scope=context.context_scope,
            old_value=val if is_hist else None,
            new_value=None if is_hist else val,
            status_hint="historical" if is_hist else "active",
            relationship="historical_state" if is_hist else "current_state",
            historical_context=is_hist,
            anaphoric_subject=anaphoric,
            needs_clarification=need_clar,
            clarification_reason=clar_reason,
            temporal=temporal,
            context=context,
        )

    need_clar, clar_reason = _combine_clarification(False, None)
    return NLClaimExtraction(
        entity=_slug(core[:40]),
        attribute="fact",
        value=core or text.strip(),
        context_scope=context.context_scope,
        needs_clarification=need_clar,
        clarification_reason=clar_reason,
        temporal=temporal,
        context=context,
    )


def extract_nl_claims(
    statements: Sequence[str],
    reference_time: Optional[datetime] = None,
) -> list[NLClaimExtraction]:
    """
    Extract structured claims across an ordered sequence of related statements,
    propagating the latest explicit entity to anaphoric follow-ups (e.g. 'The previous deployment...').
    """
    results: list[NLClaimExtraction] = []
    active_entity: Optional[str] = None
    for stmt in statements:
        extracted = extract_nl_claim(
            stmt,
            reference_time=reference_time,
            context_entity=active_entity,
        )
        if not extracted.anaphoric_subject and extracted.entity != "unknown" and extracted.attribute != "fact":
            active_entity = extracted.entity
        results.append(extracted)
    return results
