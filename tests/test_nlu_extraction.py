"""Focused Priority 2 tests for Natural-Language extraction & interpretation (separate from conflict rules)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import SourceAuthority, SourceProvenance
from memorymesh.nl_parser import (
    extract_nl_claim,
    extract_nl_claims,
    parse_temporal_expression,
)
from memorymesh.store import MemoryGraphStore


def test_exact_three_examples_sequence_and_individual_extraction():
    """
    The three target statements must share (entity='server_a', attribute='python_version'),
    extract old/new values and current/historical context, and never invent timestamps.
    """
    statements = [
        "We have migrated Server A from Python 3.10 to Python 3.12.",
        "Server A is now running Python 3.12.",
        "The previous deployment still used Python 3.10.",
    ]

    extracted = extract_nl_claims(statements)
    assert len(extracted) == 3

    # All three statements map to the same entity and attribute (not unrelated memories)
    assert all(item.entity == "server_a" for item in extracted)
    assert all(item.attribute == "python_version" for item in extracted)

    # 1. Migration statement: captures both old and new values + historical context, no invented date
    s1 = extracted[0]
    assert s1.value == "3.12"
    assert s1.old_value == "3.10"
    assert s1.new_value == "3.12"
    assert s1.status_hint == "active"
    assert s1.relationship == "migrated_from_to"
    assert s1.historical_context is True
    assert s1.temporal.resolved_time is None
    assert s1.needs_clarification is False

    # 2. Current state statement: active + current temporal role (unanchored without reference_time)
    s2 = extracted[1]
    assert s2.value == "3.12"
    assert s2.new_value == "3.12"
    assert s2.old_value is None
    assert s2.status_hint == "active"
    assert s2.relationship == "current_state"
    assert s2.temporal.temporal_role == "current"
    assert s2.temporal.status == "current_unanchored"
    assert s2.temporal.resolved_time is None
    assert s2.needs_clarification is False

    # 3. Historical deployment statement: resolves entity via sequence context, preserves historical state
    s3 = extracted[2]
    assert s3.value == "3.10"
    assert s3.old_value == "3.10"
    assert s3.new_value is None
    assert s3.status_hint == "historical"
    assert s3.relationship == "historical_state"
    assert s3.historical_context is True
    assert s3.anaphoric_subject is True
    assert s3.temporal.temporal_role == "historical_reference"
    assert s3.temporal.status == "historical_unanchored"
    assert s3.temporal.resolved_time is None
    assert s3.needs_clarification is False


def test_llm_adapter_local_extract_claim_and_sequence_for_examples():
    """LLMAdapter local extractor handles the target examples cleanly while preserving 4-key contract."""
    adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))

    c1 = adapter.extract_claim("We have migrated Server A from Python 3.10 to Python 3.12.")
    c2 = adapter.extract_claim("Server A is now running Python 3.12.")
    c3 = adapter.extract_claim("The previous deployment still used Python 3.10.", context_entity="Server A")

    assert c1 == {"entity": "server_a", "attribute": "python_version", "value": "3.12", "context_scope": {}}
    assert c2 == {"entity": "server_a", "attribute": "python_version", "value": "3.12", "context_scope": {}}
    assert c3 == {"entity": "server_a", "attribute": "python_version", "value": "3.10", "context_scope": {}}

    seq = adapter.extract_claim_sequence(
        [
            "We have migrated Server A from Python 3.10 to Python 3.12.",
            "Server A is now running Python 3.12.",
            "The previous deployment still used Python 3.10.",
        ]
    )
    assert [row["entity"] for row in seq] == ["server_a", "server_a", "server_a"]
    assert [row["attribute"] for row in seq] == ["python_version", "python_version", "python_version"]
    assert seq[0]["old_value"] == "3.10" and seq[0]["new_value"] == "3.12"
    assert seq[2]["status_hint"] == "historical"


def test_paraphrases_for_migration_current_and_historical_statements():
    """Reasonable paraphrases extract consistent entity, attribute, values, and status hints."""
    ref = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    mig_variants = [
        "We upgraded Server A from Python 3.10 to 3.12.",
        "Our team moved Server A from Python 3.10 to Python 3.12 in prod.",
        "Server A switched from Python 3.10 to Python 3.12.",
    ]
    for text in mig_variants:
        res = extract_nl_claim(text)
        assert res.entity == "server_a"
        assert res.attribute == "python_version"
        assert res.old_value == "3.10"
        assert res.new_value == "3.12"
        assert res.value == "3.12"
        assert res.status_hint == "active"
        assert res.historical_context is True
    assert extract_nl_claim(mig_variants[1]).context_scope == {"env": "prod"}

    poss_mig = extract_nl_claim("We migrated Server A's runtime from 3.10 to 3.12.")
    assert poss_mig.entity == "server_a"
    assert poss_mig.attribute == "runtime"
    assert poss_mig.old_value == "3.10"
    assert poss_mig.new_value == "3.12"
    assert poss_mig.relationship == "migrated_from_to"

    curr_variants = [
        "Server A is running Python 3.12 right now.",
        "Server A currently runs Python 3.12.",
        "Server A is now using Python 3.12.",
    ]
    for text in curr_variants:
        res = extract_nl_claim(text, reference_time=ref)
        assert res.entity == "server_a"
        assert res.attribute == "python_version"
        assert res.value == "3.12"
        assert res.status_hint == "active"
        assert res.temporal.temporal_role == "current"
        assert res.temporal.resolved_time == ref

    hist_explicit = extract_nl_claim("The previous deployment of Server A used Python 3.10.", reference_time=ref)
    assert hist_explicit.entity == "server_a"
    assert hist_explicit.attribute == "python_version"
    assert hist_explicit.value == "3.10"
    assert hist_explicit.old_value == "3.10"
    assert hist_explicit.status_hint == "historical"
    assert hist_explicit.historical_context is True
    assert hist_explicit.anaphoric_subject is False
    assert hist_explicit.temporal.resolved_time is None

    hist_seq = extract_nl_claims(
        [
            "Our team migrated Server A to Python 3.12.",
            "The prior deployment ran Python 3.10.",
        ],
        reference_time=ref,
    )
    assert [r.entity for r in hist_seq] == ["server_a", "server_a"]
    assert hist_seq[0].value == "3.12" and hist_seq[0].status_hint == "active"
    assert hist_seq[1].value == "3.10" and hist_seq[1].status_hint == "historical"
    assert hist_seq[1].temporal.resolved_time is None


def test_ambiguous_and_ungrounded_statements_never_invent_entities_or_dates():
    """Implicit standalone subjects and vague dates request clarification instead of guessing."""
    ref = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    # 1. Standalone anaphoric subject without prior context must not guess 'server_a'
    standalone_hist = extract_nl_claim("The previous deployment still used Python 3.10.", reference_time=ref)
    assert standalone_hist.attribute == "python_version"
    assert standalone_hist.value == "3.10"
    assert standalone_hist.status_hint == "historical"
    assert standalone_hist.historical_context is True
    assert standalone_hist.anaphoric_subject is True
    assert standalone_hist.needs_clarification is True
    assert standalone_hist.clarification_reason is not None
    assert standalone_hist.temporal.resolved_time is None

    # 2. Vague temporal cue inside migration refuses to invent valid_from
    vague_mig = extract_nl_claim("We have migrated Server A from Python 3.10 to Python 3.12 recently.", reference_time=ref)
    assert vague_mig.temporal.status == "ambiguous"
    assert vague_mig.temporal.resolved_time is None
    assert vague_mig.needs_clarification is True

    # 3. Ambiguous scope in current running statement refuses to guess
    amb_scope = extract_nl_claim("Server A is now running Python 3.12 in prod or staging.", reference_time=ref)
    assert amb_scope.context.ambiguous is True
    assert amb_scope.context_scope == {}
    assert amb_scope.needs_clarification is True

    # 4. parse_temporal_expression never invents a past timestamp for 'previous'/'still used'
    t_hist = parse_temporal_expression("The previous deployment still used Python 3.10.", reference_time=ref)
    assert t_hist.status == "historical_unanchored"
    assert t_hist.temporal_role == "historical_reference"
    assert t_hist.resolved_time is None

    # 5. parse_nl=True ingest refuses to store standalone unresolved anaphora as an unrelated entity
    store = MemoryGraphStore(":memory:")
    try:
        engine = MemoryEngine(store=store, llm_adapter=LLMAdapter(Settings(memorymesh_llm_mode="local")))
        with pytest.raises(ValueError, match="implicit subject"):
            engine.ingest(
                "The previous deployment still used Python 3.10.",
                provenance=SourceProvenance(source_id="ops", source_type=SourceAuthority.DOCUMENTATION),
                parse_nl=True,
            )
        assert store.get_all_nodes() == []
    finally:
        store.close()
