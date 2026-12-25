"""Isolated automated tests for Phase 6.1 G1 (`qa_concise_v2`) controlled experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.experiments.g1_comparison import (
    compute_supplementary_yes_no_metrics,
    extract_leading_yes_no,
    paper_level_paired_bootstrap,
    verify_identical_contexts,
)
from benchqa.generation.cache import compute_generation_cache_key
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.prompts import compute_prompt_hash, get_system_instruction
from benchqa.generation.schemas import (
    ABSTENTION_TEXT,
    GenerationConfig,
    GenerationInput,
    GenerationResult,
    SuppliedChunk,
)


def _sample_chunk() -> SuppliedChunk:
    return SuppliedChunk(
        chunk_id="p1::fixed_size::0001",
        paper_id="p1",
        rank=1,
        text="We use the Adam optimizer with learning rate 0.001.",
        token_count=9,
        source_paragraph_ids=["p1::s0::p0"],
    )


def test_prompt_version_isolation_and_exact_diff() -> None:
    p1 = get_system_instruction("qa_grounded_v1")
    p2 = get_system_instruction("qa_concise_v2")
    h1 = compute_prompt_hash("qa_grounded_v1")
    h2 = compute_prompt_hash("qa_concise_v2")
    assert h1 == "65d6e41d53645071dd58bb2e7a020d1e4316ab401cfd97ec0ce0ffbe0a721b2d"
    assert h1 != h2
    assert p1 != p2
    # Concise formatting directives present in v2
    assert 'ONLY "Yes" or "No"' in p2
    assert "shortest complete answer" in p2
    assert "cited_chunk_ids" in p2
    # Abstention rule preserved verbatim
    assert ABSTENTION_TEXT in p1
    assert ABSTENTION_TEXT in p2
    # Rules 1, 3, 4, 5, 6, 7 unchanged
    for rule_prefix in ("1. Answer", "3. Do NOT", "4. Cite", "5. If the", "6. Treat", "7. Output"):
        line1 = next(ln for ln in p1.splitlines() if ln.startswith(rule_prefix))
        line2 = next(ln for ln in p2.splitlines() if ln.startswith(rule_prefix))
        assert line1 == line2


def test_no_gold_answer_type_leakage_into_generation_input() -> None:
    for forbidden in ("primary_answer_type", "answer_type", "reference_answers", "gold_evidence"):
        with pytest.raises(ValidationError):
            GenerationInput(
                question_id="q1",
                paper_id="p1",
                question_text="Does it work?",
                retrieved_chunks=[_sample_chunk()],
                **{forbidden: "yes_no"},  # type: ignore[arg-type]
            )


def test_cache_isolation_and_identical_context_hash_across_g0_and_g1() -> None:
    tok = WhitespaceOffsetTokenizer()
    gi = GenerationInput(
        question_id="q1",
        paper_id="p1",
        question_text="Which optimizer is used?",
        retrieved_chunks=[_sample_chunk()],
    )
    cfg0 = GenerationConfig(model="gemini-3.5-flash-lite", prompt_version="qa_grounded_v1")
    cfg1 = GenerationConfig(model="gemini-3.5-flash-lite", prompt_version="qa_concise_v2")
    pk0 = pack_context_for_generation(gi, cfg0, tok)
    pk1 = pack_context_for_generation(gi, cfg1, tok)

    # Identical evidence context hash & chunk IDs across G0 and G1
    assert pk0.context_content_hash == pk1.context_content_hash
    assert pk0.included_chunk_ids == pk1.included_chunk_ids
    assert pk0.excluded_chunk_ids == pk1.excluded_chunk_ids

    # Cache keys MUST differ strictly because prompt_version/prompt_hash changed
    k0 = compute_generation_cache_key(
        cfg0, compute_prompt_hash("qa_grounded_v1"), "q1", gi.question_text, pk0
    )
    k1 = compute_generation_cache_key(
        cfg1, compute_prompt_hash("qa_concise_v2"), "q1", gi.question_text, pk1
    )
    assert k0 != k1

    # Context verifier helper
    r0 = GenerationResult(
        cache_key=k0,
        question_id="q1",
        paper_id="p1",
        provider="google_genai",
        configured_model="gemini-3.5-flash-lite",
        prompt_version="qa_grounded_v1",
        prompt_hash=compute_prompt_hash("qa_grounded_v1"),
        status="success",
        included_chunk_ids=pk0.included_chunk_ids,
        excluded_chunk_ids=pk0.excluded_chunk_ids,
        context_content_hash=pk0.context_content_hash,
        created_at="2026-12-26T00:00:00+00:00",
    )
    r1 = r0.model_copy(
        update={
            "cache_key": k1,
            "prompt_version": "qa_concise_v2",
            "prompt_hash": compute_prompt_hash("qa_concise_v2"),
        }
    )
    assert verify_identical_contexts({"q1": r0}, {"q1": r1}, ["q1"])["all_identical"] is True
    r1_bad = r1.model_copy(update={"context_content_hash": "deadbeef"})
    assert verify_identical_contexts({"q1": r0}, {"q1": r1_bad}, ["q1"])["all_identical"] is False


def test_supplementary_yes_no_metrics_and_denominators() -> None:
    assert extract_leading_yes_no("Yes, because the authors state...") == "yes"
    assert extract_leading_yes_no("No.") == "no"
    assert extract_leading_yes_no("Adam optimizer") is None

    rows = [
        {
            "primary_answer_type": "yes_no",
            "reference_answers": [["yes"]],
            "abstained": False,
            "generated_answer": "Yes",
        },
        {
            "primary_answer_type": "yes_no",
            "reference_answers": [["no"]],
            "abstained": False,
            "generated_answer": "No, because attention distraction hurts multi-aspect F1.",
        },
        {
            "primary_answer_type": "yes_no",
            "reference_answers": [["yes"]],
            "abstained": True,
            "generated_answer": ABSTENTION_TEXT,
        },
        {
            "primary_answer_type": "yes_no",
            "reference_answers": [["yes"], ["no"]],  # ambiguous across annotators
            "abstained": False,
            "generated_answer": "Yes",
        },
    ]
    res = compute_supplementary_yes_no_metrics(rows)
    assert res["yes_no_valid_ref_denominator"] == 3
    assert res["skipped_ambiguous_ref_count"] == 1
    assert res["substantive_denominator"] == 2
    assert res["exact_yes_no_correct_all"] == 1
    assert res["leading_yes_no_correct_all"] == 2
    assert res["exact_yes_no_accuracy_substantive"] == 0.5
    assert res["leading_yes_no_accuracy_substantive"] == 1.0


def test_paper_level_paired_bootstrap_edge_and_normal_cases() -> None:
    single = paper_level_paired_bootstrap(["p1", "p1"], [0.1, 0.2])
    assert single["defined"] is False

    ok = paper_level_paired_bootstrap(
        ["p1", "p2", "p3", "p4"], [0.5, 0.2, 0.0, 0.3], resamples=500, seed=42
    )
    assert ok["defined"] is True
    assert ok["ci_low"] <= ok["mean_diff_g1_minus_g0"] <= ok["ci_high"]
    assert ok["mean_diff_g1_minus_g0"] == 0.25


def test_original_human_worksheet_manifest_unchanged_if_present() -> None:
    manifest_path = Path("artifacts/human_validation/worksheet_manifest.json")
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert m["blind"] is True
        assert m["item_count"] == 24
        assert (
            m["csv_sha256"]
            == "7d1f4a8e0e562c941fa127d88fcae75f299b33b9fb6b6af69c04a5012d1a9719"
        )
