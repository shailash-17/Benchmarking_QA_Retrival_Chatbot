"""Isolated automated unit tests for Phase 6 blind human validation & agreement metrics.

Mock human annotations are permitted strictly inside `tests/` to verify validation logic.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from benchqa.evaluation.judge_schemas import JudgeChunk, JudgeInput
from benchqa.validation.agreement import (
    cohens_kappa,
    compute_pairwise_agreement,
    weighted_cohens_kappa,
)
from benchqa.validation.importer import import_human_annotations
from benchqa.validation.worksheet import export_blind_worksheets


def _mock_inputs() -> list[JudgeInput]:
    return [
        JudgeInput(
            question_id="q1",
            paper_id="p1",
            question_text="Q1?",
            supplied_chunks=[JudgeChunk(chunk_id="c1", rank=1, text="Excerpt 1")],
            generated_answer="Answer 1",
            cited_chunk_ids=["c1"],
            abstained=False,
        ),
        JudgeInput(
            question_id="q2",
            paper_id="p1",
            question_text="Q2?",
            supplied_chunks=[JudgeChunk(chunk_id="c2", rank=1, text="Excerpt 2")],
            generated_answer="Answer 2",
            cited_chunk_ids=["c2"],
            abstained=False,
        ),
        JudgeInput(
            question_id="q3",
            paper_id="p2",
            question_text="Q3?",
            supplied_chunks=[JudgeChunk(chunk_id="c3", rank=1, text="Excerpt 3")],
            generated_answer="Insufficient evidence in the provided excerpts.",
            cited_chunk_ids=[],
            abstained=True,
        ),
    ]


def test_blind_worksheet_excludes_gold_and_judge_fields_and_is_deterministic(
    tmp_path: Path,
) -> None:
    d1 = tmp_path / "w1"
    d2 = tmp_path / "w2"
    m1 = export_blind_worksheets(_mock_inputs(), d1, seed=42)
    m2 = export_blind_worksheets(_mock_inputs(), d2, seed=42)
    assert m1["item_count"] == 3
    assert m1["csv_sha256"] == m2["csv_sha256"]

    raw_json = (d1 / "blind_worksheet.json").read_text(encoding="utf-8")
    forbidden_keys = (
        "gold_evidence",
        "reference_answers",
        "judge_verdict",
        "exact_match",
        "token_f1",
    )
    for forbidden in forbidden_keys:
        assert forbidden not in raw_json

    with (d1 / "blind_worksheet.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert all(r["human_verdict"] == "" for r in rows)


def test_import_validates_duplicates_missing_scores_and_preserves_independent_labels(
    tmp_path: Path,
) -> None:
    wdir = tmp_path / "ws"
    export_blind_worksheets(_mock_inputs(), wdir, seed=42)
    item_map = wdir / "annotation_item_map.jsonl"
    with (wdir / "blind_worksheet.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    # Build valid completed CSV for annotator_01
    good_csv = tmp_path / "ann1.csv"
    with good_csv.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            r_copy = dict(r)
            r_copy["annotator_id"] = "annotator_01"
            if r_copy["abstained"] == "true":
                r_copy["human_verdict"] = "abstained"
                r_copy["human_faithfulness_score"] = ""
                r_copy["abstention_appropriate"] = "true"
            elif r_copy["question_id"] == "q1":
                r_copy["human_verdict"] = "supported"
                r_copy["human_faithfulness_score"] = "2"
            else:
                r_copy["human_verdict"] = "unsupported"
                r_copy["human_faithfulness_score"] = "0"
            w.writerow(r_copy)

    rep_ok = import_human_annotations(good_csv, item_map, tmp_path / "imported")
    assert rep_ok["imported"] is True
    assert rep_ok["valid_count"] == 3
    assert rep_ok["annotators"]["annotator_01"]["coverage_rate"] == 1.0

    # Duplicate row must fail strict import
    dup_csv = tmp_path / "dup.csv"
    with dup_csv.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        w.writeheader()
        r0 = dict(rows[0])
        r0["annotator_id"] = "annotator_02"
        r0["human_verdict"] = "abstained" if r0["abstained"] == "true" else "supported"
        r0["human_faithfulness_score"] = "" if r0["abstained"] == "true" else "2"
        w.writerow(r0)
        w.writerow(r0)
    rep_dup = import_human_annotations(dup_csv, item_map, tmp_path / "imported_dup", strict=True)
    assert rep_dup["imported"] is False
    assert len(rep_dup["duplicate_pairs"]) == 1

    # Score mismatch must fail strict import
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(
        json.dumps(
            [
                {
                    "annotation_item_id": rows[0]["annotation_item_id"],
                    "annotator_id": "annotator_03",
                    "human_verdict": "abstained" if rows[0]["abstained"] == "true" else "supported",
                    "human_faithfulness_score": 1,  # invalid for both abstained and supported
                }
            ]
        ),
        encoding="utf-8",
    )
    rep_bad = import_human_annotations(bad_json, item_map, tmp_path / "imported_bad", strict=True)
    assert rep_bad["imported"] is False
    assert any("inconsistent" in e for e in rep_bad["errors"])


def test_agreement_metrics_and_undefined_kappa_edge_cases() -> None:
    # Single-class collapse -> kappa MUST be defined=False, value=None
    deg = cohens_kappa(["supported", "supported"], ["supported", "supported"])
    assert deg["defined"] is False
    assert deg["value"] is None

    # Normal agreement calculation
    k = cohens_kappa(
        ["supported", "supported", "unsupported", "partially_supported"],
        ["supported", "partially_supported", "unsupported", "partially_supported"],
        labels=["unsupported", "partially_supported", "supported"],
    )
    assert k["defined"] is True
    assert k["value"] == 0.6364

    wk = weighted_cohens_kappa([2, 2, 0, 1], [2, 1, 0, 1], weighting="quadratic")
    assert wk["defined"] is True
    assert wk["value"] is not None and wk["value"] > 0.7

    # Pairwise report separates faithfulness & abstention appropriateness
    pairs = [
        {
            "ref_verdict": "supported",
            "pred_verdict": "supported",
            "ref_score": 2,
            "pred_score": 2,
            "ref_abst_app": None,
            "pred_abst_app": None,
        },
        {
            "ref_verdict": "unsupported",
            "pred_verdict": "partially_supported",
            "ref_score": 0,
            "pred_score": 1,
            "ref_abst_app": None,
            "pred_abst_app": None,
        },
        {
            "ref_verdict": "abstained",
            "pred_verdict": "abstained",
            "ref_score": None,
            "pred_score": None,
            "ref_abst_app": True,
            "pred_abst_app": False,
        },
    ]
    pw = compute_pairwise_agreement(pairs, "h1", "j1", bootstrap_resamples=100)
    nf = pw["non_abstained_faithfulness"]
    assert nf["n"] == 2
    assert nf["exact_percent_agreement"]["value"] == 0.5
    bin_agr = nf["binary_supported_vs_not_fully_supported"]["exact_percent_agreement"]["value"]
    assert bin_agr == 1.0
    assert pw["abstention_appropriateness"]["n"] == 1
    assert pw["abstention_appropriateness"]["exact_percent_agreement"]["value"] == 0.0


def test_single_shared_class_with_explicit_labels_and_macro_f1_zero_pred_class() -> None:
    """Regression: explicit 3-class labels must still yield undefined kappa when single class,
    and missed reference-supported classes (pred=0, prec=None) must get F1=0.0 in macro F1.
    """
    from benchqa.validation.agreement import confusion_matrix_and_classification

    deg_explicit = cohens_kappa(
        ["supported", "supported", "supported"],
        ["supported", "supported", "supported"],
        labels=["unsupported", "partially_supported", "supported"],
    )
    assert deg_explicit["defined"] is False
    assert deg_explicit["value"] is None
    assert deg_explicit["observed_agreement"] == 1.0
    assert deg_explicit["reason"] == "single_observed_class_both_evaluators"

    deg_abst = cohens_kappa([True, True], [True, True], labels=[False, True])
    assert deg_abst["defined"] is False
    assert deg_abst["value"] is None

    # Class 'partially_supported' has support=1, predicted=0 -> prec=None, rec=0.0, f1=0.0
    # Class 'unsupported' has support=0, predicted=0 -> excluded from macro F1
    cm = confusion_matrix_and_classification(
        ["supported", "supported", "partially_supported"],
        ["supported", "supported", "supported"],
        labels=["unsupported", "partially_supported", "supported"],
    )
    assert cm["per_class"]["partially_supported"]["precision"] is None
    assert cm["per_class"]["partially_supported"]["recall"] == 0.0
    assert cm["per_class"]["partially_supported"]["f1"] == 0.0
    assert cm["macro_f1_classes_included"] == ["partially_supported", "supported"]
    assert cm["macro_f1_classes_excluded"] == ["unsupported"]
    # supported F1 = 2*(2/3*1)/(2/3+1) = 0.8; macro_f1 = (0.8 + 0.0) / 2 = 0.4
    assert cm["macro_f1"] == 0.4

