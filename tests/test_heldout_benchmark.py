"""Independence, checksum integrity, and reproducibility tests for Priority 4 held-out benchmark."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

from benchmarks.dataset import load_dataset_json as load_dev_dataset_json
from benchmarks.heldout_dataset import (
    FROZEN_HELDOUT_SHA256,
    HELDOUT_JSON_PATH,
    HeldOutCategory,
    build_heldout_dataset,
    load_heldout_dataset,
    verify_frozen_heldout_checksum,
)
from benchmarks.heldout_eval import (
    HeldOutBenchmarkReport,
    run_heldout_benchmark,
)

BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
HELDOUT_REPORTS_DIR = BENCHMARKS_DIR / "reports"
ORIGINAL_HELDOUT_JSON_SHA256 = (
    "8dd3ca96d5f6fd5e120999eceb51f56fc60c22aca7ebecaccd1b5059fd6989c4"
)


def test_heldout_dataset_has_no_memorymesh_or_baseline_imports():
    """Verify via AST that heldout_dataset.py imports only stdlib and Pydantic."""
    tree = ast.parse((BENCHMARKS_DIR / "heldout_dataset.py").read_text(encoding="utf-8"))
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
    ), f"Forbidden dependency in heldout_dataset.py: {imported}"


def test_heldout_dataset_frozen_checksum_and_disjoint_entities():
    """Verify frozen heldout_36.json checksum, 9x4 distribution, and disjoint entities."""
    sha = verify_frozen_heldout_checksum(HELDOUT_JSON_PATH)
    assert sha == FROZEN_HELDOUT_SHA256

    ds = load_heldout_dataset()
    assert ds.model_dump(mode="json") == build_heldout_dataset().model_dump(mode="json")
    assert ds.total_scenarios == 36
    assert len(ds.scenarios) == 36
    assert len(ds.category_counts) == 9
    assert all(ds.category_counts[cat.value] == 4 for cat in HeldOutCategory)

    heldout_entities = {ev.entity for s in ds.scenarios for ev in s.events}
    dev_ds = load_dev_dataset_json()
    dev_entities = {ev.entity for s in dev_ds.scenarios for ev in [*s.initial_events, *s.subsequent_events]}
    example_entities = {
        "server_a",
        "gateway_service",
        "payment_gateway",
        "payment_api",
        "auth_sidecar",
        "account_9901",
    }
    assert (heldout_entities & dev_entities) == set()
    assert (heldout_entities & example_entities) == set()


def test_original_heldout_report_preserved_and_live_eval_verifies_frozen_checksum():
    """
    Validate the sanitized public pre-fix held-out report (and verify the exact SHA-256
    of the private local original JSON if present on disk), confirm neither public report
    leaks local paths or usernames, and confirm live evaluation verifies frozen dataset
    checksums cleanly without comparing post-fix metrics to pre-fix scores.
    """
    home_username = Path.home().name
    public_json_path = HELDOUT_REPORTS_DIR / "heldout_benchmark_report.public.json"
    public_raw_text = public_json_path.read_text(encoding="utf-8")
    assert "/Users/" not in public_raw_text
    if home_username:
        assert home_username not in public_raw_text

    saved_report = HeldOutBenchmarkReport.model_validate(json.loads(public_raw_text))

    assert saved_report.dataset_path == "benchmarks/heldout_36.json"
    assert saved_report.frozen_sha256_expected == FROZEN_HELDOUT_SHA256
    assert saved_report.sha256_verified_before == FROZEN_HELDOUT_SHA256
    assert saved_report.sha256_verified_after == FROZEN_HELDOUT_SHA256
    assert saved_report.total_scenarios == 36

    # Original pre-fix untuned held-out baseline metrics remain preserved
    assert saved_report.systems["memorymesh"].retrieval_clean_correctness.numerator == 31
    assert saved_report.systems["memorymesh"].retrieval_clean_correctness.denominator == 36
    assert saved_report.systems["naive_rag"].retrieval_clean_correctness.numerator == 7
    assert saved_report.systems["metadata_rbac_naive_rag"].retrieval_clean_correctness.numerator == 10
    assert saved_report.systems["naive_rag"].capability_adjusted_clean_correctness.numerator == 3
    assert saved_report.systems["metadata_rbac_naive_rag"].capability_adjusted_clean_correctness.numerator == 4

    # If the private original local JSON exists on disk, verify its exact byte-for-byte SHA-256
    local_original_path = HELDOUT_REPORTS_DIR / "heldout_benchmark_report.json"
    if local_original_path.exists():
        local_sha = hashlib.sha256(local_original_path.read_bytes()).hexdigest()
        assert local_sha == ORIGINAL_HELDOUT_JSON_SHA256

    md = (HELDOUT_REPORTS_DIR / "heldout_benchmark_report.md").read_text(encoding="utf-8")
    assert "/Users/" not in md
    if home_username:
        assert home_username not in md
    assert FROZEN_HELDOUT_SHA256 in md
    assert "Raw Overall Results" in md
    assert "Capability-Adjusted Baseline Comparisons" in md
    assert "MemoryMesh Failure Examples" in md
    assert "Synthetic Held-Out Scope" in md

    # Live evaluation executes cleanly, uses relative dataset_path, and verifies frozen checksum before & after
    live_report = run_heldout_benchmark()
    assert live_report.dataset_path == "benchmarks/heldout_36.json"
    assert "/Users/" not in live_report.dataset_path
    if home_username:
        assert home_username not in live_report.dataset_path
    assert live_report.sha256_verified_before == FROZEN_HELDOUT_SHA256
    assert live_report.sha256_verified_after == FROZEN_HELDOUT_SHA256
    assert live_report.total_scenarios == 36
    assert live_report.category_counts == saved_report.category_counts
