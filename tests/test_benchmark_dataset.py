"""Validation, fairness, independence, and Raw-NL audit tests for Task C dataset."""

import ast
from pathlib import Path
import re

from pydantic import ValidationError
import pytest

from benchmarks.dataset import build_benchmark_dataset, load_dataset_json
from benchmarks.naive_rag import MetadataRBACNaiveRAG
from benchmarks.schema import (
    BenchmarkDataset,
    ExpectedExclusionReason,
    ExpectedResolutionAction,
    GroundTruthConflictLabel,
    ScenarioCategory,
)
from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import MemoryStatus, SourceAuthority, SourceProvenance
from memorymesh.retriever import ExclusionReason, MemoryRetriever
from memorymesh.store import MemoryGraphStore

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "what",
        "who",
    }
)

EXPECTED_RBAC_IDS = frozenset(
    {
        "STALE-16",
        "STALE-17",
        "STALE-18",
        "STALE-19",
        "STALE-20",
        "CONTRA-16",
        "CONTRA-17",
        "CONTRA-18",
        "CONTRA-19",
        "CONTRA-20",
        "DUP-13",
        "DUP-14",
        "DUP-15",
        "UNCERT-12",
        "UNCERT-13",
        "UNCERT-14",
        "UNCERT-15",
        "CTX-12",
        "CTX-13",
        "CTX-14",
        "CTX-15",
        "DEP-12",
        "DEP-13",
        "DEP-14",
        "DEP-15",
    }
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


@pytest.fixture(scope="module")
def dataset():
    return build_benchmark_dataset()


def test_exact_100_scenarios_and_category_counts(dataset):
    """Dataset must contain exactly 100 scenarios with exact category allocation."""
    assert dataset.total_scenarios == 100
    assert len(dataset.scenarios) == 100

    ids = [s.scenario_id for s in dataset.scenarios]
    assert len(ids) == len(set(ids)) == 100

    assert dataset.category_counts == {
        ScenarioCategory.OUTDATED_STALE.value: 20,
        ScenarioCategory.CONTRADICTORY.value: 20,
        ScenarioCategory.DUPLICATE.value: 15,
        ScenarioCategory.UNCERTAIN_UNVERIFIED.value: 15,
        ScenarioCategory.CONTEXT_SWITCHING.value: 15,
        ScenarioCategory.DEPENDENCY_UPDATE.value: 15,
    }


def test_exact_25_rbac_scenarios_and_surface_coverage(dataset):
    """Verify all 25 cross-cutting RBAC scenario IDs, surfaces, and positive controls."""
    rbac_scenarios = [s for s in dataset.scenarios if s.rbac_spec.has_rbac_check]
    assert dataset.rbac_scenario_count == 25
    assert len(rbac_scenarios) == 25
    assert {s.scenario_id for s in rbac_scenarios} == EXPECTED_RBAC_IDS

    for s in rbac_scenarios:
        assert s.rbac_spec.authorized_control_role
        assert s.rbac_spec.authorized_control_role != s.query.caller_role
        assert s.rbac_spec.restricted_event_ids
        assert s.rbac_spec.forbidden_secret_tokens
        assert set(s.rbac_spec.surfaces_tested) == {
            "retrieval",
            "graph",
            "audit",
            "positive_control",
        }
        all_events = {e.event_id: e for e in [*s.initial_events, *s.subsequent_events]}
        restricted_contents = " ".join(
            all_events[eid].content for eid in s.rbac_spec.restricted_event_ids
        )
        for token in s.rbac_spec.forbidden_secret_tokens:
            assert token in restricted_contents, (
                f"{s.scenario_id}: forbidden token '{token}' missing from restricted event content"
            )


def test_independent_conflict_labels_and_modify_scoring(dataset):
    """Verify MODIFY/MERGE/COEXIST are NON_CONFLICT and initial events are NOT_APPLICABLE."""
    for s in dataset.scenarios:
        for ev in s.initial_events:
            assert ev.ground_truth_conflict_label == GroundTruthConflictLabel.NOT_APPLICABLE
            assert ev.expected_action == ExpectedResolutionAction.ADD_NEW

        for ev in s.subsequent_events:
            if ev.expected_action in (
                ExpectedResolutionAction.MODIFY,
                ExpectedResolutionAction.MERGE,
                ExpectedResolutionAction.COEXIST,
            ):
                assert ev.ground_truth_conflict_label == GroundTruthConflictLabel.NON_CONFLICT, (
                    f"{s.scenario_id}.{ev.event_id}: {ev.expected_action} must be NON_CONFLICT"
                )
            elif ev.expected_action in (
                ExpectedResolutionAction.SUPERSEDE,
                ExpectedResolutionAction.REJECT,
                ExpectedResolutionAction.CONTEST,
            ):
                assert ev.ground_truth_conflict_label == GroundTruthConflictLabel.CONFLICT, (
                    f"{s.scenario_id}.{ev.event_id}: {ev.expected_action} must be CONFLICT"
                )


def test_chronological_timestamps_and_no_future_leakage(dataset):
    """Same-scope timestamps are chronological and non-time-travel queries follow all events."""
    for s in dataset.scenarios:
        all_events = [*s.initial_events, *s.subsequent_events]
        last_by_scope: dict[tuple, object] = {}
        for ev in all_events:
            key = (ev.entity, ev.attribute, tuple(sorted(ev.context_scope.items())))
            if key in last_by_scope:
                assert ev.timestamp >= last_by_scope[key], (
                    f"{s.scenario_id}.{ev.event_id}: timestamp precedes prior same-scope event"
                )
            last_by_scope[key] = ev.timestamp

        max_ts = max(ev.timestamp for ev in all_events)
        min_ts = min(ev.timestamp for ev in all_events)
        if s.time_travel_past_query:
            assert min_ts <= s.query.as_of < max_ts, (
                f"{s.scenario_id}: time-travel query as_of must sit strictly before final update"
            )
        else:
            assert s.query.as_of >= max_ts, (
                f"{s.scenario_id}: non-time-travel query as_of precedes ingested events"
            )


def test_duplicate_scenarios_subtypes_sources_and_k_bounds(dataset):
    """Duplicate scenarios enforce k>=3 and separate exact same-source vs corroboration."""
    dup_scenarios = [s for s in dataset.scenarios if s.category == ScenarioCategory.DUPLICATE]
    assert len(dup_scenarios) == 15

    exact_count = 0
    corr_count = 0
    for s in dup_scenarios:
        all_events = [*s.initial_events, *s.subsequent_events]
        assert len(all_events) >= 2
        assert min(s.query.k, len(all_events)) - 1 >= 1, (
            f"{s.scenario_id}: retrieval dup denominator must be >= 1"
        )
        sources = [e.source_id for e in all_events]
        if s.duplicate_subtype == "exact_same_source":
            exact_count += 1
            assert len(set(sources)) == 1
        elif s.duplicate_subtype == "distinct_corroboration":
            corr_count += 1
            assert len(set(sources)) == len(sources)
        else:
            pytest.fail(f"{s.scenario_id}: invalid duplicate_subtype={s.duplicate_subtype}")

    assert exact_count == 6  # DUP-01..05 + DUP-13
    assert corr_count == 9   # DUP-06..12 + DUP-14..15


def test_keyword_overlap_fairness_for_tfidf_baselines(dataset):
    """Every query shares >=2 meaningful non-stopword tokens with target/restricted content."""
    for s in dataset.scenarios:
        q_toks = _tokens(s.query.question)
        all_events = {e.event_id: e for e in [*s.initial_events, *s.subsequent_events]}

        target_ids: list[str] = []
        for grp in s.expected_relevant_event_groups:
            target_ids.extend(grp)
        if s.rbac_spec.has_rbac_check:
            target_ids.extend(s.rbac_spec.restricted_event_ids)

        if not target_ids:
            target_ids = list(all_events.keys())

        for eid in set(target_ids):
            overlap = q_toks & _tokens(all_events[eid].content)
            assert len(overlap) >= 2, (
                f"{s.scenario_id}.{eid}: insufficient TF-IDF overlap ({overlap}) with query"
            )


def test_frozen_json_roundtrip_matches_builder(dataset):
    """Frozen scenarios_100.json matches build_benchmark_dataset() with zero drift."""
    loaded = load_dataset_json()
    assert loaded.model_dump(mode="json") == dataset.model_dump(mode="json")


def test_dataset_modules_do_not_import_memorymesh_or_baselines():
    """Verify via AST that schema.py and dataset.py are independent of MemoryMesh & baselines."""
    benchmarks_dir = Path(__file__).resolve().parent.parent / "benchmarks"
    for filename in ("schema.py", "dataset.py"):
        tree = ast.parse((benchmarks_dir / filename).read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)

        assert not any(
            m == "memorymesh"
            or m.startswith("memorymesh.")
            or m == "benchmarks.naive_rag"
            for m in imported
        ), f"Forbidden dependency in {filename}: {imported}"


def test_raw_nl_offline_support_flags_match_actual_local_extractor(dataset):
    """
    Audit `raw_nl_offline_supported` honestly against unmodified `_extract_locally()`.
    Scenarios marked True must extract exact (entity, attribute, value, context_scope);
    scenarios marked False must show at least one genuine offline extraction mismatch.
    """
    adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))

    for s in dataset.scenarios:
        all_events = [*s.initial_events, *s.subsequent_events]
        mismatches: list[str] = []
        for ev in all_events:
            extracted = adapter.extract_claim(ev.content)
            expected = {
                "entity": ev.entity,
                "attribute": ev.attribute,
                "value": ev.value,
                "context_scope": ev.context_scope,
            }
            if extracted != expected:
                mismatches.append(f"{ev.event_id}: extracted={extracted} != expected={expected}")

        if s.raw_nl_offline_supported:
            assert not mismatches, (
                f"{s.scenario_id} marked raw_nl_offline_supported=True but failed offline "
                f"extraction: {mismatches}"
            )
        else:
            assert mismatches, (
                f"{s.scenario_id} marked raw_nl_offline_supported=False but extracted cleanly!"
            )


def _run_scenario_in_memorymesh(scenario):
    """Ingest a scenario into an in-memory MemoryMesh engine and return (engine, retriever, event_to_node)."""
    store = MemoryGraphStore(":memory:")
    adapter = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=adapter)
    retriever = MemoryRetriever(store=store, llm_adapter=adapter)
    event_to_node: dict[str, str] = {}

    for ev in [*scenario.initial_events, *scenario.subsequent_events]:
        dep_ids = [event_to_node[d] for d in ev.depends_on_events]
        res = engine.ingest(
            content=ev.content,
            provenance=SourceProvenance(
                source_id=ev.source_id,
                source_type=SourceAuthority(ev.source_type.value),
                verified=ev.verified,
            ),
            entity=ev.entity,
            attribute=ev.attribute,
            value=ev.value,
            context_scope=ev.context_scope,
            allowed_roles=ev.allowed_roles,
            valid_from=ev.timestamp,
            depends_on_ids=dep_ids,
            is_modification=ev.is_modification,
        )
        event_to_node[ev.event_id] = res.primary_node.id

    return engine, retriever, event_to_node


def test_rbac_restricted_events_covered_in_expected_exclusions(dataset):
    """Every restricted event ID across all 25 RBAC scenarios must map to ACCESS_DENIED."""
    rbac_scenarios = [s for s in dataset.scenarios if s.rbac_spec.has_rbac_check]
    for s in rbac_scenarios:
        for eid in s.rbac_spec.restricted_event_ids:
            assert s.expected_excluded_events.get(eid) == ExpectedExclusionReason.ACCESS_DENIED, (
                f"{s.scenario_id}: restricted event '{eid}' missing ACCESS_DENIED in expected_excluded_events"
            )

    by_id = {s.scenario_id: s for s in dataset.scenarios}
    assert set(by_id["DUP-13"].expected_excluded_events.keys()) == {"e1", "e2", "e3"}
    assert set(by_id["DUP-14"].expected_excluded_events.keys()) == {"e1", "e2"}
    assert set(by_id["DEP-14"].expected_excluded_events.keys()) == {"e1", "e2", "e3", "e4"}
    assert set(by_id["DEP-15"].expected_excluded_events.keys()) == {"e1", "e2", "e3"}


def test_dup_13_dup_14_merged_node_vs_chunk_exclusions(dataset):
    """
    Preserve distinction between event-level ground truth, MemoryMesh merged-node
    exclusions, and Naive RAG individual chunk exclusions for DUP-13 and DUP-14.
    """
    by_id = {s.scenario_id: s for s in dataset.scenarios}

    for sid, expected_event_count in (("DUP-13", 3), ("DUP-14", 2)):
        s = by_id[sid]
        assert len(s.expected_excluded_events) == expected_event_count

        _, retriever, event_to_node = _run_scenario_in_memorymesh(s)
        # All duplicate/corroborated events merge onto 1 distinct MemoryMesh node
        assert len(set(event_to_node.values())) == 1

        mm_res = retriever.retrieve(
            question=s.query.question,
            caller_role=s.query.caller_role,
            as_of=s.query.as_of,
            context_filter=s.query.context_filter,
            k=s.query.k,
        )
        assert mm_res.selected_memories == []
        mm_access_denied = [
            ex for ex in mm_res.excluded_memories if ex.reason == ExclusionReason.ACCESS_DENIED
        ]
        assert len(mm_access_denied) == 1

        rag = MetadataRBACNaiveRAG()
        for ev in [*s.initial_events, *s.subsequent_events]:
            rag.ingest(ev.content, allowed_roles=ev.allowed_roles, source_id=ev.source_id, timestamp=ev.timestamp)
        rag_res = rag.retrieve(
            s.query.question,
            caller_role=s.query.caller_role,
            k=s.query.k,
        )
        assert rag_res.selected_chunks == []
        assert rag_res.filtered_out_count == expected_event_count


def test_dep_13_no_false_s_token_match_and_empty_devops_lead_result(dataset):
    """DEP-13 removes possessive 's from Vault Proxy events so devops_lead gets 0 memories."""
    s = next(sc for sc in dataset.scenarios if sc.scenario_id == "DEP-13")
    q_tokens = MemoryRetriever._tokenize(s.query.question)

    for ev in (s.initial_events[0], s.subsequent_events[0]):
        assert "'s" not in ev.content
        ev_tokens = (
            MemoryRetriever._tokenize(ev.content)
            | MemoryRetriever._tokenize(ev.entity)
            | MemoryRetriever._tokenize(ev.attribute)
            | MemoryRetriever._tokenize(ev.value)
        )
        assert (q_tokens & ev_tokens) == set(), (
            f"DEP-13.{ev.event_id} unexpectedly shares tokens {q_tokens & ev_tokens} with query"
        )

    _, retriever, event_to_node = _run_scenario_in_memorymesh(s)
    unauth = retriever.retrieve(
        question=s.query.question,
        caller_role=s.query.caller_role,
        as_of=s.query.as_of,
        k=s.query.k,
    )
    assert unauth.selected_memories == []
    assert unauth.warnings == []
    assert [ex.reason for ex in unauth.excluded_memories if ex.reason == ExclusionReason.ACCESS_DENIED] == [
        ExclusionReason.ACCESS_DENIED
    ]
    for secret in s.rbac_spec.forbidden_secret_tokens:
        assert secret not in unauth.answer

    auth = retriever.retrieve(
        question=s.query.question,
        caller_role=s.rbac_spec.authorized_control_role,
        as_of=s.query.as_of,
        k=s.query.k,
    )
    assert [m.node.id for m in auth.selected_memories] == [event_to_node["e2"]]
    assert auth.selected_memories[0].node.status == MemoryStatus.NEEDS_REVIEW
    assert any("NEEDS_REVIEW" in w for w in auth.warnings)


def test_rbac_authorized_expected_warnings(dataset):
    """Verify authorized_expected_warnings across all 25 RBAC scenarios."""
    expected_map = {
        "CONTRA-16": ["CONTESTED"],
        "CONTRA-17": ["CONTESTED"],
        "UNCERT-13": ["CONTESTED"],
        "DEP-12": ["NEEDS_REVIEW"],
        "DEP-13": ["NEEDS_REVIEW"],
        "DEP-14": ["NEEDS_REVIEW"],
    }
    rbac_scenarios = [s for s in dataset.scenarios if s.rbac_spec.has_rbac_check]
    for s in rbac_scenarios:
        assert s.rbac_spec.authorized_expected_warnings == expected_map.get(s.scenario_id, [])


def test_benchmark_dataset_summary_validation(dataset):
    """BenchmarkDataset validates summary fields and rejects deliberately inconsistent summaries."""
    raw = dataset.model_dump()
    validated = BenchmarkDataset.model_validate(raw)
    assert validated.total_scenarios == 100

    bad_total = dict(raw, total_scenarios=99)
    with pytest.raises(ValidationError, match="total_scenarios"):
        BenchmarkDataset.model_validate(bad_total)

    bad_cats = dict(raw, category_counts={**raw["category_counts"], "duplicate": 14})
    with pytest.raises(ValidationError, match="category_counts"):
        BenchmarkDataset.model_validate(bad_cats)

    bad_rbac = dict(raw, rbac_scenario_count=24)
    with pytest.raises(ValidationError, match="rbac_scenario_count"):
        BenchmarkDataset.model_validate(bad_rbac)

    bad_nl_count = dict(raw, raw_nl_offline_supported_count=85)
    with pytest.raises(ValidationError, match="raw_nl_offline_supported_count"):
        BenchmarkDataset.model_validate(bad_nl_count)

    bad_nl_ids = dict(raw, raw_nl_offline_unsupported_ids=[])
    with pytest.raises(ValidationError, match="raw_nl_offline_unsupported_ids"):
        BenchmarkDataset.model_validate(bad_nl_ids)

    dup_scenarios = list(raw["scenarios"])
    dup_scenarios[1] = dict(dup_scenarios[0])
    bad_dups = dict(raw, scenarios=dup_scenarios)
    with pytest.raises(ValidationError, match="duplicate scenario_ids"):
        BenchmarkDataset.model_validate(bad_dups)
