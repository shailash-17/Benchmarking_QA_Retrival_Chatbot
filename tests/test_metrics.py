"""Unit tests for core retrieval and answer quality metrics (Recall@K, MRR, EM, Token F1)."""

from __future__ import annotations

import pytest

from benchqa.evaluation.metrics import (
    RetrievedItem,
    aggregate_metrics,
    evaluate_answer_against_annotations,
    evidence_recall_at_k,
    exact_match,
    mean_reciprocal_rank,
    normalize_text,
    token_f1,
)


class TestNormalization:
    def test_lowercases_strips_punct_and_articles(self) -> None:
        assert normalize_text("  The BERT-base, a model!  ") == "bertbase model"

    def test_empty_and_articles_only(self) -> None:
        assert normalize_text("") == ""
        assert normalize_text("The a an") == ""


class TestEvidenceRecallAtK:
    def test_overlapping_chunks_do_not_double_count(self) -> None:
        retrieved = [
            RetrievedItem(chunk_id="c1", rank=1, score=0.9, paragraph_ids=("p1", "p2")),
            RetrievedItem(chunk_id="c2", rank=2, score=0.8, paragraph_ids=("p1", "p2")),
            RetrievedItem(chunk_id="c3", rank=3, score=0.7, paragraph_ids=("p3",)),
        ]
        # Gold has 4 paragraphs; c1+c2 only cover p1 & p2 (2/4 = 0.5, NOT 4/4 = 1.0)
        res = evidence_recall_at_k(retrieved, ["p1", "p2", "p4", "p5"], k=2)
        assert res.defined is True
        assert res.value == pytest.approx(0.5)

    def test_respects_k_cutoff_and_rank_order(self) -> None:
        # Deliberately pass out of rank order
        retrieved = [
            RetrievedItem(chunk_id="c2", rank=2, score=0.5, paragraph_ids=("p2",)),
            RetrievedItem(chunk_id="c1", rank=1, score=0.9, paragraph_ids=("p1",)),
        ]
        res1 = evidence_recall_at_k(retrieved, ["p1", "p2"], k=1)
        res2 = evidence_recall_at_k(retrieved, ["p1", "p2"], k=2)
        assert res1.value == pytest.approx(0.5)
        assert res2.value == pytest.approx(1.0)

    def test_no_gold_evidence_is_undefined(self) -> None:
        retrieved = [RetrievedItem(chunk_id="c1", rank=1, score=0.9, paragraph_ids=("p1",))]
        res = evidence_recall_at_k(retrieved, [], k=5)
        assert res.defined is False
        assert res.value is None
        assert res.reason == "no_gold_evidence"

    def test_empty_retrieved_or_zero_k_returns_zero(self) -> None:
        assert evidence_recall_at_k([], ["p1"], k=5).value == pytest.approx(0.0)
        retrieved = [RetrievedItem(chunk_id="c1", rank=1, score=0.9, paragraph_ids=("p1",))]
        assert evidence_recall_at_k(retrieved, ["p1"], k=0).value == pytest.approx(0.0)

    def test_negative_k_raises(self) -> None:
        with pytest.raises(ValueError):
            evidence_recall_at_k([], ["p1"], k=-1)


class TestMRR:
    def test_first_hit_position(self) -> None:
        retrieved = [
            RetrievedItem(chunk_id="c1", rank=1, score=0.9, paragraph_ids=("p9",)),
            RetrievedItem(chunk_id="c2", rank=2, score=0.8, paragraph_ids=("p8",)),
            RetrievedItem(chunk_id="c3", rank=3, score=0.7, paragraph_ids=("p2",)),
            RetrievedItem(chunk_id="c4", rank=4, score=0.6, paragraph_ids=("p2",)),
        ]
        res = mean_reciprocal_rank(retrieved, ["p2", "p3"], k=5)
        assert res.defined is True
        assert res.value == pytest.approx(1.0 / 3.0)

    def test_miss_within_k_returns_zero(self) -> None:
        retrieved = [
            RetrievedItem(chunk_id="c1", rank=1, score=0.9, paragraph_ids=("p9",)),
            RetrievedItem(chunk_id="c2", rank=2, score=0.8, paragraph_ids=("p2",)),
        ]
        assert mean_reciprocal_rank(retrieved, ["p2"], k=1).value == pytest.approx(0.0)
        assert mean_reciprocal_rank(retrieved, ["p2"], k=2).value == pytest.approx(0.5)

    def test_no_gold_evidence_is_undefined(self) -> None:
        res = mean_reciprocal_rank([], [], k=5)
        assert res.defined is False
        assert res.value is None


class TestExactMatchAndF1:
    def test_exact_match_multiple_references(self) -> None:
        res = exact_match("the Transformer", ["RNN", "Transformer"])
        assert res.defined is True
        assert res.value == pytest.approx(1.0)

    def test_exact_match_miss(self) -> None:
        assert exact_match("LSTM", ["Transformer", "GRU"]).value == pytest.approx(0.0)

    def test_token_f1_hand_computed(self) -> None:
        # pred: ["attention", "is", "all", "you", "need"] (5 tokens)
        # ref:  ["attention", "is", "need"] (3 tokens)
        # overlap: 3 -> P = 3/5 = 0.6, R = 3/3 = 1.0 -> F1 = 2*0.6*1.0/1.6 = 0.75
        res = token_f1("Attention is all you need.", ["attention is need"])
        assert res.defined is True
        assert res.value == pytest.approx(0.75)

    def test_token_f1_max_over_multiple_refs(self) -> None:
        res = token_f1("f1 score", ["accuracy", "F1 score!"])
        assert res.value == pytest.approx(1.0)

    def test_empty_reference_answers_undefined(self) -> None:
        assert exact_match("anything", []).defined is False
        assert token_f1("anything", ["", "   "]).defined is False

    def test_empty_prediction_with_valid_ref_is_zero(self) -> None:
        assert exact_match("", ["yes"]).value == pytest.approx(0.0)
        assert token_f1("", ["yes"]).value == pytest.approx(0.0)

    def test_unanswerable_question_reports_undefined(self) -> None:
        out = evaluate_answer_against_annotations("Not stated", [[]], is_unanswerable=True)
        assert out["exact_match"].defined is False
        assert out["exact_match"].reason == "unanswerable_question"
        assert out["token_f1"].defined is False

    def test_multi_span_annotation_joined(self) -> None:
        out = evaluate_answer_against_annotations(
            "BLEU ROUGE", [["BLEU", "ROUGE"], ["METEOR"]], is_unanswerable=False
        )
        assert out["exact_match"].value == pytest.approx(1.0)
        assert out["token_f1"].value == pytest.approx(1.0)

    def test_aggregate_skips_undefined_and_counts_explicitly(self) -> None:
        results = [
            exact_match("yes", ["yes"]),
            exact_match("no", ["yes"]),
            exact_match("x", []),
        ]
        agg = aggregate_metrics(results)
        assert agg.mean == pytest.approx(0.5)
        assert agg.defined_count == 2
        assert agg.undefined_count == 1
        assert agg.total_count == 3
