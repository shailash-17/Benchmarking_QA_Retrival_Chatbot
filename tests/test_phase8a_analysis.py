"""Isolated automated unit tests for Phase 8A offline research analysis & visualization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchqa.analysis.charts import render_bar_chart, render_forest_ci_chart
from benchqa.analysis.loader import (
    ArtifactIntegrityError,
    load_analysis_artifacts,
    verify_hash_match,
)
from benchqa.analysis.pipeline import _build_topk_efficiency


def test_verify_hash_match_catches_mismatch_and_missing(tmp_path: Path) -> None:
    f = tmp_path / "sample.json"
    f.write_text('{"a": 1}\n', encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        verify_hash_match(f, "0" * 64)
    with pytest.raises(ArtifactIntegrityError, match="file missing"):
        verify_hash_match(tmp_path / "nope.json", "0" * 64)


def test_load_analysis_artifacts_raises_on_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ArtifactIntegrityError, match="Missing Phase 7A artifact"):
        load_analysis_artifacts(tmp_path)


def test_topk_efficiency_computes_marginal_recall_per_1k_tokens() -> None:
    rows = [
        {
            "config_id": "fixed_size__minilm_l6_v2__dense",
            "top_k": 3,
            "defined_denominator": 100,
            "recall_at_k": 0.50,
            "mrr_at_k": 0.40,
            "coverage_weighted_recall_at_k": 0.45,
            "mean_context_tokens_ref": 1000.0,
        },
        {
            "config_id": "fixed_size__minilm_l6_v2__dense",
            "top_k": 8,
            "defined_denominator": 100,
            "recall_at_k": 0.70,
            "mrr_at_k": 0.50,
            "coverage_weighted_recall_at_k": 0.65,
            "mean_context_tokens_ref": 2000.0,
        },
    ]
    out = _build_topk_efficiency(rows)
    assert out[0]["marginal_recall_per_1k_tokens"] is None
    assert out[1]["marginal_recall_per_1k_tokens"] == 0.2


def test_svg_charts_render_valid_xml_with_labels_and_cis(tmp_path: Path) -> None:
    p1 = tmp_path / "bar.svg"
    render_bar_chart(
        p1,
        "Test Bar",
        "Sub",
        ["A", "B"],
        [0.4, 0.8],
        "Recall",
        ci_lows=[0.3, 0.7],
        ci_highs=[0.5, 0.9],
    )
    t1 = p1.read_text(encoding="utf-8")
    assert t1.startswith("<svg ")
    assert "</svg>" in t1
    assert "Test Bar" in t1

    p2 = tmp_path / "forest.svg"
    render_forest_ci_chart(p2, "Forest", "Sub", ["X vs Y"], [0.05], [-0.01], [0.11])
    t2 = p2.read_text(encoding="utf-8")
    assert "X vs Y" in t2 and "+0.0500" in t2


def test_dashboard_output_keeps_phase7c_pending_and_null() -> None:
    dash = Path("artifacts/phase8a_research_analysis/dashboard_data/benchqa_dashboard_v1.json")
    if not dash.is_file():
        pytest.skip("Run `benchqa run-analysis` to generate dashboard artifact first.")
    payload = json.loads(dash.read_text(encoding="utf-8"))
    assert payload["phase7c_end_to_end"]["status"] == "pending"
    assert payload["phase7c_end_to_end"]["exact_match"] is None
    assert payload["phase7c_end_to_end"]["token_f1"] is None
    assert payload["human_validation"]["status"] == "INCONCLUSIVE"
    assert payload["benchmark_metadata"]["frozen_indexes_valid"] is True
