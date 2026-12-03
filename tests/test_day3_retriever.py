"""
Day 3 Unit Tests for Context-Aware & Explainable Retriever (`MemoryRetriever`).

Verifies:
- Active vs. Historical filtering and explainability trace
- Time-travel validity intervals irrespective of current node status
- Exact & partial context matching and scope mismatch exclusion
- Strict RBAC zero-leak enforcement (including unauthorized CONTESTED nodes & LLM inputs)
- REJECTED exclusion, CONTESTED warnings, and NEEDS_REVIEW 0.85 penalty + answer warnings
- Recency scoring via updated_at (not valid_from)
- Empty/stopword queries, k limits, missing API keys, and synthesis failure fallback
"""

from datetime import datetime, timedelta, timezone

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
def env(tmp_path):
    """Create isolated (store, engine, retriever) using local offline mode."""
    store = MemoryGraphStore(db_path=str(tmp_path / "retriever_test.db"))
    llm = LLMAdapter(Settings(memorymesh_llm_mode="local", gemini_api_key="", openai_api_key=""))
    engine = MemoryEngine(store=store, llm_adapter=llm)
    retriever = MemoryRetriever(store=store, llm_adapter=llm)
    yield store, engine, retriever
    store.close()


def test_retrieves_active_and_excludes_historical_with_reason(env):
    """After Python 3.10 -> 3.12 supersede, selects 3.12 and explains 3.10 is historical."""
    _, engine, retriever = env
    t1 = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 15, tzinfo=timezone.utc)

    engine.ingest(
        content="Server A uses Python 3.10.",
        valid_from=t1,
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    engine.ingest(
        content="Server A migrated to Python 3.12.",
        valid_from=t2,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    result = retriever.retrieve("What Python version does Server A use?")
    assert [m.node.value for m in result.selected_memories] == ["3.12"]
    assert "3.12" in result.answer
    assert result.latency_ms >= 0.0

    historical = [e for e in result.excluded_memories if e.reason == ExclusionReason.HISTORICAL_OUTDATED]
    assert len(historical) == 1
    assert "3.10" in historical[0].summary


def test_time_travel_retrieval_recovers_historical_fact_regardless_of_current_status(env):
    """Time-travel at Oct 15 recovers 3.10 (currently HISTORICAL) and marks 3.12 NOT_YET_VALID."""
    _, engine, retriever = env
    t1 = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 15, tzinfo=timezone.utc)
    t_oct = datetime(2026, 10, 15, tzinfo=timezone.utc)

    engine.ingest(
        content="Server A uses Python 3.10.",
        valid_from=t1,
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    engine.ingest(
        content="Server A migrated to Python 3.12.",
        valid_from=t2,
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    result = retriever.retrieve("What Python version does Server A use?", as_of=t_oct)
    assert [m.node.value for m in result.selected_memories] == ["3.10"]
    assert result.selected_memories[0].node.status == MemoryStatus.HISTORICAL

    not_yet = [e for e in result.excluded_memories if e.reason == ExclusionReason.NOT_YET_VALID]
    assert len(not_yet) == 1
    assert "3.12" in not_yet[0].summary


def test_context_filter_isolates_scopes_and_ranks_exact_match_first(env):
    """Exact context match outranks global unscoped facts while conflicting scopes are excluded."""
    _, engine, retriever = env
    engine.ingest(
        content="Server A uses Python 3.10 in staging.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    engine.ingest(
        content="Server A uses Python 3.12 in prod.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    engine.ingest(
        content="Server A owner is Platform Team.",
        entity="server_a",
        attribute="owner",
        value="Platform Team",
        context_scope={},
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )

    result = retriever.retrieve("Which Python version is on Server A?", context_filter={"env": "prod"})
    assert result.selected_memories[0].node.value == "3.12"
    assert result.selected_memories[0].context_bonus == 1.0

    mismatches = [e for e in result.excluded_memories if e.reason == ExclusionReason.CONTEXT_MISMATCH]
    assert len(mismatches) == 1
    assert "3.10" in mismatches[0].summary


def test_partial_context_matching(env):
    """Partial non-conflicting context matches pass; conflicting sub-keys are excluded."""
    _, engine, retriever = env
    engine.ingest(
        content="Server A uses Python 3.12 in prod US.",
        entity="server_a",
        attribute="python_version",
        value="3.12",
        context_scope={"env": "prod", "region": "us"},
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
    )
    engine.ingest(
        content="Server A uses Python 3.11 in prod EU.",
        entity="server_a",
        attribute="python_version",
        value="3.11",
        context_scope={"env": "prod", "region": "eu"},
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
    )

    # Filter only on env=prod -> both US and EU partially match env=prod
    broad = retriever.retrieve("Server A Python version", context_filter={"env": "prod"})
    assert {m.node.value for m in broad.selected_memories} == {"3.12", "3.11"}
    assert all(m.context_bonus > 0.5 for m in broad.selected_memories)

    # Filter on env=prod, region=us -> US matches, EU is excluded as CONTEXT_MISMATCH
    narrow = retriever.retrieve("Server A Python version", context_filter={"env": "prod", "region": "us"})
    assert [m.node.value for m in narrow.selected_memories] == ["3.12"]
    assert any(e.reason == ExclusionReason.CONTEXT_MISMATCH and "3.11" in e.summary for e in narrow.excluded_memories)


def test_rbac_blocks_and_redacts_unauthorized_memories_zero_leak(env, monkeypatch):
    """Unauthorized caller sees ZERO restricted text, entity, attribute, value, or LLM input leak."""
    _, engine, retriever = env
    secret_phone = "+1-555-888-0199"
    engine.ingest(
        content=f"Customer 101's phone number is {secret_phone}.",
        entity="customer_101",
        attribute="phone_number",
        value=secret_phone,
        allowed_roles=["support_agent", "compliance_auditor"],
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    captured_llm_inputs = []
    orig_synth = retriever.llm.synthesize_answer

    def spy_synth(question, valid_memories, superseded_or_rejected=None):
        captured_llm_inputs.append((valid_memories, superseded_or_rejected or []))
        return orig_synth(question, valid_memories, superseded_or_rejected)

    monkeypatch.setattr(retriever.llm, "synthesize_answer", spy_synth)

    denied = retriever.retrieve("What is Customer 101 phone number?", caller_role="unverified_bot")
    assert denied.selected_memories == []
    assert secret_phone not in denied.answer
    assert "customer_101" not in denied.answer
    assert len(denied.excluded_memories) == 1
    ex = denied.excluded_memories[0]
    assert ex.reason == ExclusionReason.ACCESS_DENIED
    assert ex.node_id == "[REDACTED]"
    assert ex.status == "restricted"
    assert secret_phone not in ex.summary
    assert secret_phone not in ex.detail
    assert "customer_101" not in ex.summary
    assert "phone_number" not in ex.detail
    # Crucial: unauthorized node was NOT passed to LLMAdapter even in superseded_or_rejected
    assert captured_llm_inputs == [([], [])]

    allowed = retriever.retrieve("What is Customer 101 phone number?", caller_role="support_agent")
    assert len(allowed.selected_memories) == 1
    assert secret_phone in allowed.answer


def test_unauthorized_contested_memories_never_leak_warnings_or_metadata(env):
    """Unauthorized CONTESTED memory must not leak Conflict Alert warnings or identifying details."""
    _, engine, retriever = env
    engine.ingest(
        content="VIP 999 balance limit is 500000.",
        entity="vip_999",
        attribute="balance_limit",
        value="500000",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="desk_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="VIP 999 balance limit is 750000.",
        entity="vip_999",
        attribute="balance_limit",
        value="750000",
        allowed_roles=["compliance_auditor"],
        provenance=SourceProvenance(source_id="desk_2", source_type=SourceAuthority.CHAT_CLAIM),
    )

    res = retriever.retrieve("What is VIP 999 balance limit?", caller_role="unverified_bot")
    assert res.selected_memories == []
    assert res.warnings == []
    assert all(e.reason == ExclusionReason.ACCESS_DENIED for e in res.excluded_memories)
    assert all("500000" not in e.summary and "750000" not in e.summary for e in res.excluded_memories)
    assert all("vip_999" not in e.detail for e in res.excluded_memories)


def test_rejected_memory_excluded_with_reason(env):
    """Unverified rumor rejected during ingestion is excluded as REJECTED_LOW_AUTHORITY."""
    _, engine, retriever = env
    engine.ingest(
        content="Customer 101's phone number is +1-555-0100.",
        provenance=SourceProvenance(source_id="kyc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    engine.ingest(
        content="Customer 101's phone number changed to +1-555-9999.",
        provenance=SourceProvenance(source_id="anon_chat", source_type=SourceAuthority.CHAT_CLAIM),
    )

    res = retriever.retrieve("What is Customer 101 phone number?")
    assert [m.node.value for m in res.selected_memories] == ["+1-555-0100"]
    rejected = [e for e in res.excluded_memories if e.reason == ExclusionReason.REJECTED_LOW_AUTHORITY]
    assert len(rejected) == 1
    assert "+1-555-9999" in rejected[0].summary


def test_contested_memories_excluded_with_conflict_warning(env):
    """Authorized CONTESTED claims stay excluded and emit a clear Conflict Alert warning."""
    _, engine, retriever = env
    engine.ingest(
        content="Customer 101's tier is gold.",
        entity="customer_101",
        attribute="tier",
        value="gold",
        provenance=SourceProvenance(source_id="agent_1", source_type=SourceAuthority.CHAT_CLAIM),
    )
    engine.ingest(
        content="Customer 101's tier is silver.",
        entity="customer_101",
        attribute="tier",
        value="silver",
        provenance=SourceProvenance(source_id="agent_2", source_type=SourceAuthority.CHAT_CLAIM),
    )

    res = retriever.retrieve("What is Customer 101 tier?")
    assert res.selected_memories == []
    contested = [e for e in res.excluded_memories if e.reason == ExclusionReason.CONTESTED_CONFLICT]
    assert len(contested) == 2
    assert any("Conflict Alert" in w and "customer_101.tier" in w for w in res.warnings)


def test_needs_review_memory_included_with_penalty_and_warning_in_answer(env):
    """NEEDS_REVIEW nodes get 0.85 score penalty and are NEVER presented as verified facts."""
    _, engine, retriever = env
    py310 = engine.ingest(
        content="Server A uses Python 3.10.",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    # Dependent NEEDS_REVIEW candidate and clean ACTIVE candidate with identical text overlap
    engine.ingest(
        content="Server A Python runtime checklist alpha.",
        entity="server_a",
        attribute="checklist_alpha",
        value="python_runtime",
        depends_on_ids=[py310.id],
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    engine.ingest(
        content="Server A Python runtime checklist beta.",
        entity="server_a",
        attribute="checklist_beta",
        value="python_runtime",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    engine.ingest(
        content="Server A migrated to Python 3.12.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )

    res = retriever.retrieve("Server A Python runtime checklist")
    by_attr = {m.node.attribute: m for m in res.selected_memories}
    assert by_attr["checklist_alpha"].node.status == MemoryStatus.NEEDS_REVIEW
    assert by_attr["checklist_beta"].node.status == MemoryStatus.ACTIVE
    # Same text overlap & authority -> 0.85 penalty makes NEEDS_REVIEW score strictly lower
    assert by_attr["checklist_beta"].final_score > by_attr["checklist_alpha"].final_score
    assert by_attr["checklist_alpha"].warning is not None
    assert any("NEEDS_REVIEW" in w for w in res.warnings)
    assert "NEEDS_REVIEW - NOT VERIFIED" in res.answer
    assert "verified active" not in res.answer.lower()


def test_recency_uses_updated_at_not_valid_from(env):
    """Freshness scoring uses node.updated_at even when valid_from is backdated."""
    store, _, retriever = env
    now = datetime.now(timezone.utc)
    older_update = now - timedelta(days=90)
    newer_valid_from = now - timedelta(days=1)
    backdated_valid_from = now - timedelta(days=365)

    # Node A has an older valid_from (1 year ago) but was updated RIGHT NOW
    node_fresh_update = MemoryNode(
        content="Server A config note alpha.",
        entity="server_a",
        attribute="note_alpha",
        value="alpha",
        valid_from=backdated_valid_from,
        updated_at=now,
        confidence=0.80,
        provenance=SourceProvenance(source_id="s1", source_type=SourceAuthority.DOCUMENTATION),
    )
    # Node B has a newer valid_from (yesterday) but its record was updated 90 days ago
    node_stale_update = MemoryNode(
        content="Server A config note beta.",
        entity="server_a",
        attribute="note_beta",
        value="beta",
        valid_from=newer_valid_from,
        updated_at=older_update,
        confidence=0.80,
        provenance=SourceProvenance(source_id="s2", source_type=SourceAuthority.DOCUMENTATION),
    )
    store.add_node(node_fresh_update)
    store.add_node(node_stale_update)
    # Force exact updated_at timestamps in SQLite since update_node refreshes updated_at
    store._conn.execute("UPDATE memory_nodes SET updated_at = ? WHERE id = ?", (now.isoformat(), node_fresh_update.id))
    store._conn.execute("UPDATE memory_nodes SET updated_at = ? WHERE id = ?", (older_update.isoformat(), node_stale_update.id))
    store._conn.commit()

    res = retriever.retrieve("Server A config note")
    by_id = {m.node.id: m for m in res.selected_memories}
    assert by_id[node_fresh_update.id].recency_score > by_id[node_stale_update.id].recency_score


def test_empty_and_stopword_queries(env):
    """Empty, whitespace, or stop-word-only queries fail safely with no selections."""
    _, engine, retriever = env
    engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
    )

    for q in ("", "   ", "???", "what is the"):
        res = retriever.retrieve(q)
        assert res.selected_memories == []
        assert "Empty" in res.answer


def test_k_limits_respected(env):
    """Retriever strictly respects k=1, k=2, and k=0."""
    _, engine, retriever = env
    for idx in range(1, 5):
        engine.ingest(
            content=f"Server {idx} uses Python 3.12.",
            entity=f"server_{idx}",
            attribute="python_version",
            value="3.12",
            provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
        )

    assert len(retriever.retrieve("Python 3.12 server", k=1).selected_memories) == 1
    assert len(retriever.retrieve("Python 3.12 server", k=2).selected_memories) == 2
    res_zero = retriever.retrieve("Python 3.12 server", k=0)
    assert res_zero.selected_memories == []


def test_offline_works_with_missing_api_keys(env):
    """Retriever and LLMAdapter operate cleanly offline with empty API keys."""
    _, engine, retriever = env
    assert retriever.llm.provider == "local"
    engine.ingest(
        content="Server A uses Python 3.12.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
    )

    res = retriever.retrieve("What Python version does Server A use?")
    assert len(res.selected_memories) == 1
    assert "3.12" in res.answer


def test_synthesis_failure_falls_back_gracefully_preserving_trace(env, monkeypatch):
    """If LLM synthesis raises an error, retrieval & explainability still succeed offline."""
    _, engine, retriever = env
    py310 = engine.ingest(
        content="Server A uses Python 3.10.",
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    engine.ingest(
        content="Deploy checklist references Server A Python.",
        entity="deploy_checklist",
        attribute="target",
        value="python",
        depends_on_ids=[py310.id],
        provenance=SourceProvenance(source_id="wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    engine.ingest(
        content="Server A migrated to Python 3.12.",
        provenance=SourceProvenance(source_id="ci_cd", source_type=SourceAuthority.VERIFIED_SYSTEM),
    )

    def broken_synth(*args, **kwargs):
        raise RuntimeError("Simulated LLM outage")

    monkeypatch.setattr(retriever.llm, "synthesize_answer", broken_synth)

    res = retriever.retrieve("Server A Python deploy checklist")
    assert len(res.selected_memories) == 2
    assert any(e.reason == ExclusionReason.HISTORICAL_OUTDATED for e in res.excluded_memories)
    assert any("Synthesis Fallback" in w for w in res.warnings)
    assert "Offline retrieval summary" in res.answer
    assert "NEEDS_REVIEW - NOT VERIFIED" in res.answer


def _seed_gateway_and_inventory_entities(engine: MemoryEngine) -> None:
    """Seed Payment Gateway (3.10), Gateway Service (3.12), Inventory Service (3.12), and Auth Sidecar."""
    engine.ingest(
        content="Payment Gateway uses Python 3.10.",
        entity="payment_gateway",
        attribute="python_version",
        value="3.10",
        provenance=SourceProvenance(source_id="ops_wiki", source_type=SourceAuthority.DOCUMENTATION),
    )
    gw_old = engine.ingest(
        content="Gateway Service uses Python 3.10.",
        entity="gateway_service",
        attribute="python_version",
        value="3.10",
        provenance=SourceProvenance(source_id="ops_wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    engine.ingest(
        content="Auth Sidecar's base runtime is python:3.10-slim.",
        entity="auth_sidecar",
        attribute="base_runtime",
        value="python:3.10-slim",
        depends_on_ids=[gw_old.id],
        provenance=SourceProvenance(source_id="build_svc", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    engine.ingest(
        content="Gateway Service migrated to Python 3.12.",
        entity="gateway_service",
        attribute="python_version",
        value="3.12",
        provenance=SourceProvenance(source_id="ci_webhook", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )
    inv_old = engine.ingest(
        content="Inventory Service uses Python 3.10.",
        entity="inventory_service",
        attribute="python_version",
        value="3.10",
        provenance=SourceProvenance(source_id="ops_wiki", source_type=SourceAuthority.DOCUMENTATION),
    ).primary_node
    assert inv_old.status == MemoryStatus.ACTIVE
    engine.ingest(
        content="Inventory Service migrated to Python 3.12.",
        entity="inventory_service",
        attribute="python_version",
        value="3.12",
        provenance=SourceProvenance(source_id="ci_webhook", source_type=SourceAuthority.VERIFIED_SYSTEM, verified=True),
    )


def test_exact_entity_payment_gateway_excludes_gateway_and_inventory_services(env):
    """Payment Gateway query must return ONLY payment_gateway 3.10, excluding 3.12 sibling services."""
    _, engine, retriever = env
    _seed_gateway_and_inventory_entities(engine)

    res = retriever.retrieve("What Python version does Payment Gateway use?")
    assert [(m.node.entity, m.node.value) for m in res.selected_memories] == [
        ("payment_gateway", "3.10")
    ]
    assert "3.10" in res.answer
    assert "3.12" not in res.answer
    assert res.warnings == []
    excluded_ids_and_reasons = {e.reason for e in res.excluded_memories}
    assert ExclusionReason.LOW_RELEVANCE in excluded_ids_and_reasons


def test_exact_entity_gateway_service_returns_only_gateway_service_312(env):
    """Gateway Service query must return ONLY gateway_service Python 3.12."""
    _, engine, retriever = env
    _seed_gateway_and_inventory_entities(engine)

    res = retriever.retrieve("What Python version does Gateway Service use?")
    assert [(m.node.entity, m.node.value) for m in res.selected_memories] == [
        ("gateway_service", "3.12")
    ]
    assert "3.12" in res.answer
    assert "3.10" not in res.answer


def test_exact_entity_inventory_service_returns_only_inventory_service_312(env):
    """Inventory Service query must return ONLY inventory_service Python 3.12."""
    _, engine, retriever = env
    _seed_gateway_and_inventory_entities(engine)

    res = retriever.retrieve("What Python version does Inventory Service use?")
    assert [(m.node.entity, m.node.value) for m in res.selected_memories] == [
        ("inventory_service", "3.12")
    ]
    assert "3.12" in res.answer


def test_broad_python_version_query_preserves_multi_entity_retrieval(env):
    """Broad multi-entity queries without a single exact entity name retrieve all relevant services."""
    _, engine, retriever = env
    _seed_gateway_and_inventory_entities(engine)

    res = retriever.retrieve("Which services use Python?", k=5)
    entities = {m.node.entity for m in res.selected_memories}
    assert {"payment_gateway", "gateway_service", "inventory_service"}.issubset(entities)


def test_ambiguous_partial_entity_query_flags_needs_review_and_qualifies(env):
    """Ambiguous query ('Gateway') matching payment_gateway (3.10) & gateway_service (3.12) emits NEEDS_REVIEW."""
    _, engine, retriever = env
    _seed_gateway_and_inventory_entities(engine)

    res = retriever.retrieve("What Python version does Gateway use?", k=5)
    entities = {m.node.entity for m in res.selected_memories}
    assert {"payment_gateway", "gateway_service"}.issubset(entities)
    assert any("NEEDS_REVIEW" in w and "Entity Ambiguity" in w for w in res.warnings)
    assert "NEEDS_REVIEW" in res.answer


def test_gemini_call_sends_api_key_in_header_not_url(monkeypatch):
    """Gemini REST requests must pass the API key via x-goog-api-key header, never in URL/params."""
    import memorymesh.llm_adapter as llm_mod

    captured: dict[str, object] = {}

    class _DummyResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": (
                                        '{"entity":"gateway_service","attribute":"python_version",'
                                        '"value":"3.12","context_scope":{"env":"prod"}}'
                                    )
                                }
                            ]
                        }
                    }
                ]
            }

    def fake_post(url: str, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _DummyResponse()

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    adapter = LLMAdapter(
        Settings(
            memorymesh_llm_mode="gemini",
            gemini_api_key="dummy-test-key",
            gemini_model="gemini-2.5-flash",
        )
    )
    claim = adapter.extract_claim("Gateway Service migrated to Python 3.12 in prod.")

    assert claim == {
        "entity": "gateway_service",
        "attribute": "python_version",
        "value": "3.12",
        "context_scope": {"env": "prod"},
    }
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    req_kwargs = captured["kwargs"]
    assert isinstance(req_kwargs, dict)
    assert "dummy-test-key" not in str(captured["url"])
    assert "key" not in (req_kwargs.get("params") or {})
    assert req_kwargs.get("headers") == {"x-goog-api-key": "dummy-test-key"}
    assert req_kwargs.get("timeout") == 12

    # Fallback on Gemini transport error still succeeds locally
    def failing_post(url: str, **kwargs):
        raise RuntimeError("network error")

    monkeypatch.setattr(llm_mod.requests, "post", failing_post)
    fallback = adapter.extract_claim("Gateway Service uses Python 3.10.")
    assert fallback["entity"] == "gateway_service"
    assert fallback["value"] == "3.10"
