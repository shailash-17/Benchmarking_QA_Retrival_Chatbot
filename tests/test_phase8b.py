"""Offline determinism, integrity, and schema tests for Phase 8B final research analysis."""

from __future__ import annotations

import json
from pathlib import Path

from benchqa.analysis.phase8b import (
    _compute_pareto_frontier,
    _extract_yes_no_label,
    _pearson,
    _recall_tier,
    _spearman,
    run_phase8b_analysis,
)
from benchqa.config import find_repo_root


def test_phase8b_helpers_recall_tier_yes_no_and_correlations() -> None:
    assert _recall_tier(1.0) == "full_retrieval"
    assert _recall_tier(0.5) == "partial_retrieval"
    assert _recall_tier(0.0) == "no_retrieval"
    assert _recall_tier(None) == "undefined"

    assert _extract_yes_no_label("Yes, they trained BERT models.") == "yes"
    assert _extract_yes_no_label("No, English-only was not used.") == "no"
    assert _extract_yes_no_label("The paper mentions tweets.") is None

    assert _spearman([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]) == 1.0
    assert _pearson([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == -1.0
    assert _pearson([1.0, 2.0], [1.0, 2.0]) is None

    items = [
        {"config_id": "A", "recall": 0.9, "f1": 0.2, "lat": 1.0},
        {"config_id": "B", "recall": 0.8, "f1": 0.1, "lat": 2.0},
        {"config_id": "C", "recall": 0.7, "f1": 0.3, "lat": 1.5},
    ]
    assert _compute_pareto_frontier(items, ("recall", "f1"), ("lat",)) == ["A", "C"]


def test_phase8b_end_to_end_deterministic_and_no_faithfulness_values(tmp_path: Path) -> None:
    root = find_repo_root()
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    m1 = run_phase8b_analysis(repo_root=root, output_dir=out1)
    m2 = run_phase8b_analysis(repo_root=root, output_dir=out2)

    assert m1["deterministic_content_sha256"] == m2["deterministic_content_sha256"]
    assert m1["chart_count"] == 15
    assert m1["new_api_calls"] == 0
    assert m1["groq_calls_made"] == 0
    assert m1["judge_calls_made"] == 0
    assert m1["api_expenditure_usd"] == 0.0

    # Dashboard v2 strict checks
    d2 = json.loads(
        (out1 / "dashboard_data" / "benchqa_dashboard_v2.json").read_text(encoding="utf-8")
    )
    p7 = d2["phase7c_end_to_end"]
    assert p7["status"] == "COMPLETED"
    assert p7["total_jobs"] == 288
    assert p7["successful_jobs"] == 288
    assert p7["failed_jobs"] == 0
    assert p7["faithfulness_status"] == "NOT_EVALUATED"
    assert p7["automated_faithfulness"] is None
    assert p7["supported_answer_coverage"] is None
    assert p7["judge_based_abstention_appropriateness"] is None
    assert d2["human_validation"]["validated_independently"] is False

    # Audit consistency: full retrieval (n=400) strictly separate from generation subset (n=96)
    assert d2["retrieval"]["primary_10"][0]["defined_denominator"] == 400
    assert p7["objective_metrics"][0]["total_records"] == 96
    assert p7["objective_metrics"][0]["automated_faithfulness"] is None

    # Metrics audit matches Stage 2 evaluation exactly
    ma = json.loads(
        (out1 / "summaries" / "objective_metrics_audit.json").read_text(encoding="utf-8")
    )
    assert ma["identical_96_question_ids_across_configs"] is True
    assert ma["all_recomputed_match_original"] is True
    assert ma["total_unique_config_question_records"] == 288
    assert ma["returned_model_versions"] == {"gemini-3.5-flash-lite": 288}

    # Citation denominator audit reconciles substantive answerable + unanswerable
    ca = json.loads(
        (out1 / "summaries" / "citation_denominator_audit.json").read_text(encoding="utf-8")
    )
    for cid in ("C1_bm25_k8", "C2_dense_minilm_k8", "C3_hybrid_rrf_k8"):
        c = ca["configurations"][cid]
        assert c["total_substantive_answers"] == (
            c["substantive_answerable_items"] + c["substantive_unanswerable_items"]
        )

    # Gap 4-tier audit covers all 80 answerable items cleanly
    ga = json.loads(
        (out1 / "summaries" / "retrieval_answer_gap_audit.json").read_text(encoding="utf-8")
    )
    for cid in ("C1_bm25_k8", "C2_dense_minilm_k8", "C3_hybrid_rrf_k8"):
        tiers = ga["configurations"][cid]["supplementary_4_tier_counts"]
        assert sum(tiers[k]["count"] for k in tiers) == 80
        assert tiers["undefined"]["count"] == 0

    # Original Phase 8A dashboard artifact remains untouched
    p8a_orig = (
        root
        / "artifacts"
        / "phase8a_research_analysis"
        / "dashboard_data"
        / "benchqa_dashboard_v1.json"
    )
    assert p8a_orig.is_file()
