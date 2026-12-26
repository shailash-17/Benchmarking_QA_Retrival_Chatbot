"""Isolated automated tests for Phase 6.2 G3 Top-K preflight, reporting, and challenge WS."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.evaluation.judge_schemas import JudgeChunk, JudgeInput
from benchqa.experiments.g3_topk import (
    _build_supplied_chunks,
    verify_prefix_ordering,
)
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.pilot import evaluate_pilot_results
from benchqa.generation.schemas import (
    CitationValidation,
    GenerationConfig,
    GenerationInput,
    GenerationResult,
    StructuredAnswer,
    SuppliedChunk,
    TokenUsage,
)
from benchqa.schemas import AnswerAnnotation, GoldReference, QuestionInput
from benchqa.validation.worksheet import export_blind_worksheets


def test_verify_prefix_ordering() -> None:
    k10 = [f"c{i}" for i in range(10)]
    assert verify_prefix_ordering(k10[:5], k10[:8], k10) is True
    assert verify_prefix_ordering(["c0", "c2", "c1", "c3", "c4"], k10[:8], k10) is False


def test_cross_paper_chunk_rejected() -> None:
    chunks_by_id = {
        "p2::0001": {
            "paper_id": "p2",
            "text": "Wrong paper",
            "token_count": 2,
            "source_paragraph_ids": ["p2::s0::p0"],
            "source_spans": [],
        }
    }
    with pytest.raises(ValueError, match="Cross-paper"):
        _build_supplied_chunks(["p2::0001"], chunks_by_id, expected_paper_id="p1")


def test_context_packing_excludes_tail_chunks_when_budget_exceeded() -> None:
    tok = WhitespaceOffsetTokenizer()
    chunks = [
        SuppliedChunk(
            chunk_id=f"p1::c{i}",
            paper_id="p1",
            rank=i,
            text=" ".join(["word"] * 80),
            token_count=80,
            source_paragraph_ids=[f"p1::s0::p{i}"],
        )
        for i in range(1, 6)
    ]
    gi = GenerationInput(
        question_id="q1",
        paper_id="p1",
        question_text="What happened?",
        retrieved_chunks=chunks,
    )
    cfg = GenerationConfig(
        model="gemini-3.5-flash-lite",
        prompt_version="qa_grounded_v1",
        max_input_context_tokens=360,
    )
    packed = pack_context_for_generation(gi, cfg, tok)
    assert packed.reference_prompt_tokens <= 360
    assert packed.truncated_or_dropped_chunks is True
    assert len(packed.included_chunk_ids) < len(chunks)
    assert len(packed.excluded_chunk_ids) >= 1


def test_citation_completeness_and_live_vs_historical_token_accounting() -> None:
    q = QuestionInput(
        question_id="q1",
        paper_id="p1",
        split="dev",
        question_text="What metric was used?",
    )
    gold = GoldReference(
        question_id="q1",
        paper_id="p1",
        split="dev",
        primary_answer_type="extractive",
        answer_types=["extractive"],
        is_unanswerable=False,
        has_non_empty_gold_evidence=True,
        has_matched_gold_paragraphs=True,
        is_primary_eval_eligible=True,
        gold_paragraph_ids=["p1::s0::p0"],
        annotations=[
            AnswerAnnotation(
                annotation_index=0,
                answer_type="extractive",
                extractive_spans=["F1"],
                evidence=["We used F1."],
            )
        ],
    )
    # Substantive answer with EMPTY citations: passes all_citations_valid (no invalid IDs),
    # MUST fail citation_completeness!
    res = GenerationResult(
        cache_key="k1",
        question_id="q1",
        paper_id="p1",
        provider="google_genai",
        configured_model="gemini-3.5-flash-lite",
        prompt_version="qa_grounded_v1",
        prompt_hash="h",
        status="success",
        cache_hit=True,
        structured_answer=StructuredAnswer(answer="F1", abstained=False, cited_chunk_ids=[]),
        citation_validation=CitationValidation(
            all_citations_valid=True,
            valid_cited_chunk_ids=[],
            invalid_cited_chunk_ids=[],
            missing_citations_when_answered=True,
            abstention_consistent=True,
        ),
        included_chunk_ids=["p1::c1"],
        provider_usage=TokenUsage(input_tokens=500, output_tokens=20, total_tokens=520),
        attempts_used=0,
        historical_attempts_used=1,
        live_attempts_in_run=0,
        created_at="2026-12-26T00:00:00+00:00",
    )
    out = evaluate_pilot_results(
        questions=[q],
        gold_by_qid={"q1": gold},
        results_by_qid={"q1": res},
        ret_meta_by_qid={"q1": {"recall_at_k": 1.0, "retrieval_latency_ms": 0.1}},
        paragraph_lengths={"p1::s0::p0": 11},
        chunks_by_id={"p1::c1": {"source_spans": []}},
    )
    cit = out["summary"]["citations"]
    assert cit["non_abstained_citation_validity_rate"] == 1.0
    assert cit["non_abstained_citation_complete_count"] == 0
    assert cit["non_abstained_citation_completeness_rate"] == 0.0

    toks = out["summary"]["token_usage_provider_reported"]
    assert toks["live_total_tokens_in_run"] == 0
    assert toks["historical_total_tokens_for_responses"] == 520


def test_challenge_worksheet_uses_distinct_id_prefix(tmp_path: Path) -> None:
    ji = [
        JudgeInput(
            question_id="q1",
            paper_id="p1",
            question_text="Q?",
            supplied_chunks=[JudgeChunk(chunk_id="c1", rank=1, text="Excerpt")],
            generated_answer="Yes",
            cited_chunk_ids=["c1"],
            abstained=False,
        )
    ]
    m_g0 = export_blind_worksheets(ji, tmp_path / "g0", seed=42, id_prefix="HV")
    m_g1 = export_blind_worksheets(ji, tmp_path / "g1", seed=42, id_prefix="HVG1")
    assert m_g0["csv_sha256"] != m_g1["csv_sha256"]
    raw_g1 = (tmp_path / "g1" / "blind_worksheet.json").read_text(encoding="utf-8")
    assert "HVG1_" in raw_g1
    assert "judge_verdict" not in raw_g1
