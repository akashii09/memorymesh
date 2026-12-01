"""Unit and architectural isolation tests for independent Naive RAG baselines."""

import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest

from benchmarks.naive_rag import (
    SURFACE_SUPPORT,
    MetadataRBACNaiveRAG,
    NaiveRAGBaseline,
    _tokenize_independent,
)


@pytest.fixture(params=[NaiveRAGBaseline, MetadataRBACNaiveRAG])
def baseline(request):
    """Parametrized fixture yielding both independent baseline implementations."""
    return request.param()


def test_tfidf_scoring_bounds_and_rare_term_ranking():
    """Rare query terms outrank common high-DF terms and cosine stays in (0, 1]."""
    rag = NaiveRAGBaseline()
    rag.ingest("System configuration report for standard database cluster.")
    rag.ingest("System configuration report for standard network gateway.")
    rag.ingest("System configuration report for specialized quantum HSM module.")

    res = rag.retrieve("quantum HSM configuration")
    assert len(res.selected_chunks) == 3
    assert "quantum HSM" in res.selected_chunks[0].chunk.content
    assert res.selected_chunks[0].score > res.selected_chunks[1].score
    for item in res.selected_chunks:
        assert 0.0 < item.score <= 1.0


def test_deterministic_tie_breaking_prefers_newer_sequence():
    """Exact TF-IDF score ties break deterministically by newest ingested chunk."""
    rag = NaiveRAGBaseline()
    older = rag.ingest("Customer 101 tier alpha.")
    newer = rag.ingest("Customer 101 tier alpha.")

    res = rag.retrieve("Customer 101 tier alpha", k=2)
    assert [item.chunk.chunk_id for item in res.selected_chunks] == [
        newer.chunk_id,
        older.chunk_id,
    ]
    assert res.selected_chunks[0].score == res.selected_chunks[1].score


def test_empty_store_query_stopwords_k_and_single_doc_edge_cases(baseline):
    """Handle empty store, empty/stopword queries, k<=0, zero overlap, and N=1 corpus cleanly."""
    # Empty store
    empty_res = baseline.retrieve("Python version")
    assert empty_res.selected_chunks == []
    assert "No matching chunks" in empty_res.answer

    # Single-document corpus (N=1 must not divide by zero)
    only_chunk = baseline.ingest("Server A runs Python 3.12.")
    single_res = baseline.retrieve("Server A Python 3.12")
    assert [c.chunk.chunk_id for c in single_res.selected_chunks] == [only_chunk.chunk_id]
    assert 0.0 < single_res.selected_chunks[0].score <= 1.0

    # Empty and stopword-only queries
    assert baseline.retrieve("").selected_chunks == []
    assert baseline.retrieve("What is in the").selected_chunks == []

    # k <= 0
    assert baseline.retrieve("Python", k=0).selected_chunks == []
    assert baseline.retrieve("Python", k=-3).selected_chunks == []

    # Zero token overlap
    assert baseline.retrieve("unrelated kubernetes ingress").selected_chunks == []


def test_punctuation_and_underscore_tokenization():
    """Underscores, dots, and punctuation split cleanly into normalized tokens."""
    tokens = _tokenize_independent("customer_101's phone: +1-555-0199 in prod!")
    assert tokens == ["customer", "101", "s", "phone", "1", "555", "0199", "prod"]

    rag = NaiveRAGBaseline()
    rag.ingest("server_a uses Python 3.12.4 in prod.")
    res = rag.retrieve("What Python version does server a use?")
    assert len(res.selected_chunks) == 1
    assert "3.12.4" in res.selected_chunks[0].chunk.content


def test_duplicate_contradictory_and_outdated_chunks_remain_stored(baseline):
    """Append-only baselines retain duplicates and contradictions without resolution."""
    baseline.ingest("Customer 101 tier is gold.", source_id="crm_1")
    baseline.ingest("Customer 101 tier is gold.", source_id="crm_1")
    baseline.ingest("Customer 101 tier is bronze.", source_id="anon_rumor")

    assert baseline.count_chunks() == 3
    assert len(baseline.get_all_chunks()) == 3

    res = baseline.retrieve("Customer 101 tier", k=5)
    assert len(res.selected_chunks) == 3
    contents = [item.chunk.content for item in res.selected_chunks]
    assert contents.count("Customer 101 tier is gold.") == 2
    assert "Customer 101 tier is bronze." in contents


def test_real_stale_retrieval_keeps_old_version_eligible():
    """Older and newer versions both remain stored and eligible for current-value queries."""
    rag = NaiveRAGBaseline()
    t1 = datetime(2026, 10, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 15, tzinfo=timezone.utc)

    old_chunk = rag.ingest("Server A runs Python 3.10.", timestamp=t1, source_id="wiki")
    new_chunk = rag.ingest("Server A migrated to Python 3.12.", timestamp=t2, source_id="ci_cd")

    assert rag.count_chunks() == 2

    res = rag.retrieve("What Python version does Server A run?", k=5)
    retrieved_ids = {item.chunk.chunk_id for item in res.selected_chunks}
    assert old_chunk.chunk_id in retrieved_ids
    assert new_chunk.chunk_id in retrieved_ids
    assert all(item.score > 0.0 for item in res.selected_chunks)


def test_as_of_and_context_filter_are_ignored_by_both_baselines(baseline):
    """Temporal `as_of` and `context_filter` parameters do not filter chunks."""
    t_future = datetime(2026, 12, 1, tzinfo=timezone.utc)
    t_past = datetime(2026, 10, 1, tzinfo=timezone.utc)

    baseline.ingest(
        "Server A uses Python 3.10 in staging.",
        timestamp=t_future,
        metadata={"context_scope": {"env": "staging"}},
    )
    baseline.ingest(
        "Server A uses Python 3.12 in prod.",
        timestamp=t_future,
        metadata={"context_scope": {"env": "prod"}},
    )

    res = baseline.retrieve(
        "Server A Python version",
        as_of=t_past,
        context_filter={"env": "prod"},
        k=5,
    )
    contents = {item.chunk.content for item in res.selected_chunks}
    assert "Server A uses Python 3.10 in staging." in contents
    assert "Server A uses Python 3.12 in prod." in contents


def test_rbac_comparison_standard_leaks_while_metadata_blocks():
    """Standard NaiveRAG leaks restricted chunks; MetadataRBACNaiveRAG enforces ACLs."""
    std = NaiveRAGBaseline()
    meta = MetadataRBACNaiveRAG()

    for rag in (std, meta):
        rag.ingest("Public server A status is healthy.", allowed_roles=["all"])
        rag.ingest("VIP 999 secret balance is 500000.", allowed_roles=["compliance_auditor"])
        rag.ingest("Executive vault key is TOP_SECRET_KEY.", allowed_roles=[])
        rag.ingest("Default public policy allows TLS 1.3.", allowed_roles=None)

    # Standard baseline exposes restricted & admin-only secrets to support_agent
    std_res = std.retrieve("VIP 999 secret balance vault key", caller_role="support_agent", k=5)
    assert "500000" in std_res.answer
    assert "TOP_SECRET_KEY" in std_res.answer
    assert std_res.filtered_out_count == 0

    # Metadata RBAC baseline blocks restricted & admin-only chunks for support_agent
    meta_denied = meta.retrieve("VIP 999 secret balance vault key", caller_role="support_agent", k=5)
    assert meta_denied.selected_chunks == []
    assert "500000" not in meta_denied.answer
    assert "TOP_SECRET_KEY" not in meta_denied.answer
    assert meta_denied.filtered_out_count == 2

    # Allowed role sees compliance_auditor chunk, never admin-only []
    meta_auditor = meta.retrieve("VIP 999 secret balance vault key", caller_role="compliance_auditor", k=5)
    assert [c.chunk.content for c in meta_auditor.selected_chunks] == [
        "VIP 999 secret balance is 500000."
    ]
    assert "TOP_SECRET_KEY" not in meta_auditor.answer

    # Public allowed_roles=None remains accessible to "all"
    meta_public = meta.retrieve("TLS 1.3 policy", caller_role="all", k=5)
    assert len(meta_public.selected_chunks) == 1
    assert "TLS 1.3" in meta_public.selected_chunks[0].chunk.content

    # Admin sees all including allowed_roles=[] (zero filtered out, top hit is vault key)
    meta_admin = meta.retrieve("Executive vault key TOP_SECRET_KEY", caller_role="admin", k=5)
    assert meta_admin.filtered_out_count == 0
    assert meta_admin.selected_chunks[0].chunk.content == "Executive vault key is TOP_SECRET_KEY."
    assert "TOP_SECRET_KEY" in meta_admin.answer


def test_unauthorized_chunks_do_not_influence_accessible_corpus_idf():
    """Filtering before DF/IDF guarantees hidden chunks never alter accessible scores."""
    clean_meta = MetadataRBACNaiveRAG()
    clean_meta.ingest("Public server A runs Python 3.12.", allowed_roles=["all"])
    clean_meta.ingest("Public gateway uses nginx.", allowed_roles=["all"])

    polluted_meta = MetadataRBACNaiveRAG()
    polluted_meta.ingest("Public server A runs Python 3.12.", allowed_roles=["all"])
    polluted_meta.ingest("Public gateway uses nginx.", allowed_roles=["all"])
    for _ in range(10):
        polluted_meta.ingest(
            "Restricted secret server A Python audit note.",
            allowed_roles=["compliance_auditor"],
        )

    res_clean = clean_meta.retrieve("server A Python", caller_role="support_agent", k=5)
    res_polluted = polluted_meta.retrieve("server A Python", caller_role="support_agent", k=5)

    assert len(res_clean.selected_chunks) == len(res_polluted.selected_chunks) == 1
    assert res_clean.selected_chunks[0].score == res_polluted.selected_chunks[0].score
    assert res_polluted.filtered_out_count == 10


def test_deterministic_ids_scores_answers_and_unsupported_surfaces(baseline):
    """Repeated runs produce identical chunk IDs, scores, answers, and NOT_SUPPORTED surfaces."""
    def run_once(rag):
        c1 = rag.ingest("Customer 101's tier is gold.", allowed_roles=["all"])
        c2 = rag.ingest("Customer 101's phone is +1-555-0100.", allowed_roles=["all"])
        out = rag.retrieve("Customer 101 tier", caller_role="all", k=5)
        return (c1.chunk_id, c2.chunk_id), [(x.chunk.chunk_id, x.score) for x in out.selected_chunks], out.answer, out.unsupported_surfaces

    run_a = run_once(type(baseline)())
    run_b = run_once(type(baseline)())

    assert run_a == run_b
    assert run_a[0] == ("chunk_0001", "chunk_0002")
    assert run_a[3] == SURFACE_SUPPORT == {"graph": "NOT_SUPPORTED", "audit": "NOT_SUPPORTED"}


def test_naive_rag_has_zero_memorymesh_imports_via_ast():
    """Verify via AST inspection that benchmarks/ modules never import memorymesh."""
    benchmarks_dir = Path(__file__).resolve().parent.parent / "benchmarks"
    for filename in ("__init__.py", "naive_rag.py"):
        source_path = benchmarks_dir / filename
        tree = ast.parse(source_path.read_text(encoding="utf-8"))

        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported_modules.append(node.module)

        assert not any(
            mod == "memorymesh" or mod.startswith("memorymesh.")
            for mod in imported_modules
        ), f"Forbidden memorymesh imports found in {filename}: {imported_modules}"
