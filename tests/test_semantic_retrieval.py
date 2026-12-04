"""Focused Priority 3 tests for cautious semantic retrieval and strict entity isolation."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from memorymesh.config import Settings
from memorymesh.engine import MemoryEngine
from memorymesh.llm_adapter import LLMAdapter
from memorymesh.models import (
    MemoryNode,
    MemoryStatus,
    SourceAuthority,
    SourceProvenance,
)
from memorymesh.retriever import ExclusionReason, MemoryRetriever
from memorymesh.store import MemoryGraphStore


@pytest.fixture
def ret_env():
    store = MemoryGraphStore(":memory:")
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local"))
    engine = MemoryEngine(store=store, llm_adapter=llm)
    retriever = MemoryRetriever(store=store, llm_adapter=llm)
    yield store, engine, retriever
    store.close()


def test_example1_gateway_upgraded_cautious_fallback_never_implies_python_version_or_leaks_other_entities(
    ret_env,
):
    """
    Example 1: Stored 'Gateway Service was upgraded.' + Query 'Which Python version does Gateway Service run now?'
    Must isolate gateway_service, never pull Server A's Python 3.12, mark lexical_fallback,
    and state clearly that Python version is not specified.
    """
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True)

    engine.ingest("Gateway Service was upgraded.", provenance=prov)
    engine.ingest("Server A is running Python 3.12.", provenance=prov)
    engine.ingest("Payment API moved from version 2 to version 3.", provenance=prov)

    res = retriever.retrieve("Which Python version does Gateway Service run now?")
    assert [m.node.entity for m in res.selected_memories] == ["gateway_service"]
    hit = res.selected_memories[0]
    assert hit.match_type == "lexical_fallback"
    assert hit.match_explanation and "not specified" in hit.match_explanation.lower()
    assert any("Partial Match (Not Specified)" in w for w in res.warnings)
    assert "not specified" in res.answer.lower() or "does not specify" in res.answer.lower()
    assert "3.12" not in res.answer
    assert "server_a" not in res.answer

    # If a direct python_version claim is later added for Gateway Service, it takes precedence
    # and suppresses the cautious lexical_fallback notice.
    engine.ingest("Gateway Service uses Python 3.11.", provenance=prov)
    res_direct = retriever.retrieve("Which Python version does Gateway Service run now?")
    assert [(m.node.entity, m.node.attribute, m.node.value) for m in res_direct.selected_memories] == [
        ("gateway_service", "python_version", "3.11")
    ]
    assert res_direct.selected_memories[0].match_type != "lexical_fallback"
    assert not any("Partial Match" in w for w in res_direct.warnings)


def test_example1_unrelated_same_entity_attribute_does_not_answer_python_query(ret_env):
    """If Gateway Service only has an unrelated attribute (owner), a Python version query returns []."""
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION)
    engine.ingest(
        "Gateway Service's owner is Platform Team.",
        entity="gateway_service",
        attribute="owner",
        value="Platform Team",
        provenance=prov,
    )
    engine.ingest(
        "Server A is running Python 3.12.",
        provenance=SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    res = retriever.retrieve("Which Python version does Gateway Service run now?")
    assert res.selected_memories == []


def test_example2_runtime_semantic_mapping_to_python_version_and_paraphrases(ret_env):
    """
    Example 2: 'Server A is running Python 3.12.' matches 'What is the current runtime of Server A?'
    via bounded metadata_semantic mapping, excluding unrelated Server A attributes and other entities.
    """
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True)

    engine.ingest("Server A is running Python 3.12.", provenance=prov)
    engine.ingest(
        "Server A's owner is Platform Team.",
        entity="server_a",
        attribute="owner",
        value="Platform Team",
        provenance=prov,
    )
    engine.ingest("Gateway Service uses Python 3.10.", provenance=prov)

    res = retriever.retrieve("What is the current runtime of Server A?")
    assert [(m.node.entity, m.node.attribute, m.node.value) for m in res.selected_memories] == [
        ("server_a", "python_version", "3.12")
    ]
    hit = res.selected_memories[0]
    assert hit.match_type == "metadata_semantic"
    assert hit.match_explanation and "runtime" in hit.match_explanation.lower()

    para = retriever.retrieve("What interpreter does Server A use?")
    assert [(m.node.entity, m.node.value) for m in para.selected_memories] == [("server_a", "3.12")]
    assert para.selected_memories[0].match_type == "metadata_semantic"


def test_example3_version_migration_active_retrieval_and_paraphrase(ret_env):
    """
    Example 3: 'Payment API moved from version 2 to version 3.' extracts version='3' and
    matches 'Which version is currently active for Payment API?' without leaking Server A.
    """
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True)

    engine.ingest("Payment API moved from version 2 to version 3.", provenance=prov)
    engine.ingest("Server A is running Python 3.12.", provenance=prov)

    res = retriever.retrieve("Which version is currently active for Payment API?")
    assert [(m.node.entity, m.node.attribute, m.node.value) for m in res.selected_memories] == [
        ("payment_api", "version", "3")
    ]
    assert res.selected_memories[0].match_type == "metadata_semantic"

    para = retriever.retrieve("Which release is active for Payment API?")
    assert [(m.node.entity, m.node.value) for m in para.selected_memories] == [("payment_api", "3")]


def test_strict_entity_isolation_for_absent_contested_historical_and_access_denied_entities(
    ret_env,
):
    """
    Strict Entity Isolation:
    When a query names a target entity whose memories are absent, CONTESTED, historical-only,
    or ACCESS_DENIED, retriever MUST return [] and NEVER fall back to another entity.
    """
    store, engine, retriever = ret_env
    t_past = datetime(2026, 9, 1, tzinfo=timezone.utc)
    t_end = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t_now = datetime(2026, 12, 1, tzinfo=timezone.utc)

    # Decoy active entity sharing 'python_version' / 'runtime' keywords
    engine.ingest(
        "Server A is running Python 3.12.",
        valid_from=t_past,
        provenance=SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    # 1. Absent target entity
    res_absent = retriever.retrieve("Which Python version does Unknown Service run now?", as_of=t_now)
    assert res_absent.selected_memories == []

    # 2. Contested target entity
    engine.ingest(
        "Billing Worker uses Python 3.10.",
        provenance=SourceProvenance(source_id="ops_1", source_type=SourceAuthority.AUTHENTICATED_USER),
    )
    engine.ingest(
        "Billing Worker uses Python 3.11.",
        provenance=SourceProvenance(source_id="ops_2", source_type=SourceAuthority.AUTHENTICATED_USER),
    )
    res_contested = retriever.retrieve("Which Python version does Billing Worker run now?")
    assert res_contested.selected_memories == []
    assert any("Conflict Alert" in w and "billing_worker" in w for w in res_contested.warnings)

    # 3. Historical-only target entity (closed validity window)
    store.add_node(
        MemoryNode(
            content="Legacy Proxy used Python 3.9.",
            entity="legacy_proxy",
            attribute="python_version",
            value="3.9",
            valid_from=t_past,
            valid_to=t_end,
            status=MemoryStatus.HISTORICAL,
            provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
        )
    )
    res_hist_only = retriever.retrieve("What is the current runtime of Legacy Proxy?", as_of=t_now)
    assert res_hist_only.selected_memories == []
    assert any(e.reason == ExclusionReason.HISTORICAL_OUTDATED for e in res_hist_only.excluded_memories)

    # 4. Access-denied target entity (never leaks restricted entity and never falls back to Server A)
    engine.ingest(
        "Vault 88 uses Python 3.12.",
        entity="vault_88",
        attribute="python_version",
        value="3.12",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="sec", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    res_denied = retriever.retrieve("Which Python version does Vault 88 use?", caller_role="support_agent")
    assert res_denied.selected_memories == []
    assert any(e.reason == ExclusionReason.ACCESS_DENIED for e in res_denied.excluded_memories)
    assert "Server A" not in res_denied.answer


def test_current_vs_historical_semantic_queries_and_unsupported_queries(ret_env):
    """Current vs historical time-travel and unsupported queries respect temporal gates."""
    _, engine, retriever = ret_env
    t1 = datetime(2026, 9, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    t_mid = datetime(2026, 10, 1, tzinfo=timezone.utc)

    engine.ingest(
        "Server A uses Python 3.10.",
        valid_from=t1,
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    engine.ingest(
        "We have migrated Server A from Python 3.10 to Python 3.12.",
        valid_from=t2,
        provenance=SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    curr = retriever.retrieve("What is the current runtime of Server A?")
    assert [m.node.value for m in curr.selected_memories] == ["3.12"]

    hist = retriever.retrieve("What was the runtime of Server A?", as_of=t_mid)
    assert [m.node.value for m in hist.selected_memories] == ["3.10"]
    assert hist.selected_memories[0].node.status == MemoryStatus.HISTORICAL

    prev = retriever.retrieve("What runtime did Server A previously use?", auto_parse_nl=True)
    assert [m.node.value for m in prev.selected_memories] == ["3.10"]

    unsupported = retriever.retrieve("What is Server A's database password?")
    assert unsupported.selected_memories == []


def test_longest_exact_entity_specificity_isolates_prefix_siblings(ret_env):
    """Querying 'Gateway Proxy EU' must exclude subsumed prefix 'Gateway Proxy' while keeping direct matches."""
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True)

    engine.ingest(
        "Gateway Proxy uses Python 3.10.",
        entity="gateway_proxy",
        attribute="python_version",
        value="3.10",
        provenance=prov,
    )
    engine.ingest(
        "Gateway Proxy EU uses Python 3.12.",
        entity="gateway_proxy_eu",
        attribute="python_version",
        value="3.12",
        provenance=prov,
    )
    engine.ingest(
        "Core Proxy uses Python 3.11.",
        entity="core_proxy",
        attribute="python_version",
        value="3.11",
        provenance=prov,
    )

    eu_res = retriever.retrieve("What Python version does Gateway Proxy EU use?")
    assert [(m.node.entity, m.node.value) for m in eu_res.selected_memories] == [
        ("gateway_proxy_eu", "3.12")
    ]
    assert any(e.reason == ExclusionReason.LOW_RELEVANCE for e in eu_res.excluded_memories)

    base_res = retriever.retrieve("What Python version does Gateway Proxy use?")
    assert [(m.node.entity, m.node.value) for m in base_res.selected_memories] == [
        ("gateway_proxy", "3.10")
    ]


def test_unanchored_lowercase_absent_entity_abstains_and_valid_lowercase_matches(ret_env):
    """Unanchored lowercase absent entity abstains []; valid lowercase entity query retrieves cleanly."""
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True)

    engine.ingest("Server A is running Python 3.12.", provenance=prov)
    engine.ingest(
        "Order Worker's batch size is 250.",
        entity="order_worker",
        attribute="batch_size",
        value="250",
        provenance=prov,
    )
    engine.ingest(
        "Mail Queue's batch size is 100.",
        entity="mail_queue",
        attribute="batch_size",
        value="100",
        provenance=prov,
    )

    # Absent entity with lowercase unanchored query must abstain (never return Server A)
    absent = retriever.retrieve("ghost service python version")
    assert absent.selected_memories == []

    # Valid lowercase entity query matches ONLY Order Worker
    valid_lc = retriever.retrieve("tell me order worker batch size")
    assert [(m.node.entity, m.node.value) for m in valid_lc.selected_memories] == [
        ("order_worker", "250")
    ]


def test_low_relevance_exclusion_detail_does_not_echo_target_entity(ret_env):
    """Excluded decoy low_relevance detail must not echo restricted target entity names."""
    _, engine, retriever = ret_env
    prov = SourceProvenance(source_id="ci", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True)

    engine.ingest(
        "Vault Alpha is running Python 3.12.",
        entity="vault_alpha",
        attribute="python_version",
        value="3.12",
        allowed_roles=["security_admin"],
        provenance=prov,
    )
    engine.ingest(
        "Public Proxy is running Python 3.11.",
        entity="public_proxy",
        attribute="python_version",
        value="3.11",
        allowed_roles=["all"],
        provenance=prov,
    )

    res = retriever.retrieve("Which Python version does Vault Alpha run now?", caller_role="support_agent")
    assert res.selected_memories == []
    blob = " ".join(
        [
            res.answer,
            " ".join(f"{e.node_id} {e.summary} {e.detail}" for e in res.excluded_memories),
            " ".join(res.warnings),
        ]
    )
    assert "3.12" not in blob
    assert "3.11" not in res.answer
    assert "vault_alpha" not in blob
    assert "Vault Alpha" not in blob
    assert any(e.reason == ExclusionReason.ACCESS_DENIED for e in res.excluded_memories)
    assert any(e.reason == ExclusionReason.LOW_RELEVANCE for e in res.excluded_memories)
