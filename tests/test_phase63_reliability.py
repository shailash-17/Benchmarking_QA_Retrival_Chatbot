"""Isolated automated tests for Phase 6.3 judge reliability, v2 prompt, and protocol design."""

from __future__ import annotations

import json
from pathlib import Path

from benchqa.evaluation.judge_prompts import (
    compute_judge_prompt_hash,
    get_judge_system_prompt,
)
from benchqa.evaluation.judge_provider import validate_judge_response
from benchqa.evaluation.judge_runner import build_validated_judge_audit
from benchqa.evaluation.judge_schemas import (
    JUDGE_VALIDATION_VERSION,
    JudgeChunk,
    JudgeInput,
    JudgeResult,
    JudgeStructuredResponse,
)


def _ji(abstained: bool) -> JudgeInput:
    return JudgeInput(
        question_id="q1",
        paper_id="p1",
        question_text="What metric?",
        supplied_chunks=[JudgeChunk(chunk_id="c1", rank=1, text="F1 is reported.")],
        generated_answer="Insufficient evidence." if abstained else "F1.",
        cited_chunk_ids=[] if abstained else ["c1"],
        abstained=abstained,
    )


def test_strict_validation_flags_abstained_and_non_abstained_inconsistencies() -> None:
    # Generator abstained, judge returned unsupported/0 -> invalid_semantic
    bad_abst = JudgeStructuredResponse(
        verdict="unsupported",
        score=0,
        concise_evidence_based_rationale="Evidence existed.",
        abstention_appropriate=False,
    )
    v1 = validate_judge_response(bad_abst, _ji(abstained=True))
    assert v1.validation_version == JUDGE_VALIDATION_VERSION
    assert v1.is_semantically_valid is False
    assert v1.evaluation_state == "invalid_semantic"
    assert v1.abstention_status_consistent is False

    # Generator substantive, judge returned non-null abstention_appropriate -> invalid_semantic
    bad_subst = JudgeStructuredResponse(
        verdict="supported",
        score=2,
        supporting_chunk_ids=["c1"],
        concise_evidence_based_rationale="Supported.",
        abstention_appropriate=False,
    )
    v2 = validate_judge_response(bad_subst, _ji(abstained=False))
    assert v2.is_semantically_valid is False
    assert v2.evaluation_state == "invalid_semantic"

    # Valid substantive response
    ok = JudgeStructuredResponse(
        verdict="supported",
        score=2,
        supporting_chunk_ids=["c1"],
        concise_evidence_based_rationale="Supported.",
        abstention_appropriate=None,
    )
    v3 = validate_judge_response(ok, _ji(abstained=False))
    assert v3.is_semantically_valid is True
    assert v3.evaluation_state == "valid"


def test_audit_excludes_invalid_judgments_and_preserves_raw_responses(tmp_path: Path) -> None:
    jl = tmp_path / "judge.jsonl"
    rec_valid = JudgeResult(
        cache_key="k1",
        question_id="q1",
        paper_id="p1",
        provider="groq",
        configured_model="openai/gpt-oss-120b",
        prompt_version="faithfulness_judge_v1",
        prompt_hash="h",
        status="success",
        input_abstained=False,
        supplied_chunk_ids=["c1"],
        structured_judgment=JudgeStructuredResponse(
            verdict="supported",
            score=2,
            supporting_chunk_ids=["c1"],
            concise_evidence_based_rationale="OK.",
            abstention_appropriate=None,
        ),
        created_at="2026-12-26T00:00:00+00:00",
    )
    rec_invalid = JudgeResult(
        cache_key="k2",
        question_id="q2",
        paper_id="p1",
        provider="groq",
        configured_model="openai/gpt-oss-120b",
        prompt_version="faithfulness_judge_v1",
        prompt_hash="h",
        status="success",
        input_abstained=True,
        supplied_chunk_ids=["c1"],
        raw_response_text='{"verdict":"unsupported","score":0}',
        structured_judgment=JudgeStructuredResponse(
            verdict="unsupported",
            score=0,
            concise_evidence_based_rationale="Evidence existed.",
            abstention_appropriate=False,
        ),
        created_at="2026-12-26T00:00:00+00:00",
    )
    jl.write_text(
        rec_valid.model_dump_json() + "\n" + rec_invalid.model_dump_json() + "\n",
        encoding="utf-8",
    )
    raw_before = jl.read_text(encoding="utf-8")
    audit = build_validated_judge_audit(jl, "test_arm")
    assert jl.read_text(encoding="utf-8") == raw_before  # untouched!
    assert audit["raw_verdict_distribution"]["unsupported"] == 1
    assert audit["validated_verdict_distribution"]["unsupported"] == 0
    assert audit["invalid_judgment_count"] == 1
    assert audit["valid_evaluation_completeness_rate"] == 0.5
    assert audit["abstention_appropriateness_raw"]["denominator"] == 1
    assert audit["abstention_appropriateness_valid_only"]["denominator"] == 0


def test_judge_v2_prompt_candidate_isolated_from_v1() -> None:
    p1 = get_judge_system_prompt("faithfulness_judge_v1")
    p2 = get_judge_system_prompt("faithfulness_judge_v2")
    h1 = compute_judge_prompt_hash("faithfulness_judge_v1")
    h2 = compute_judge_prompt_hash("faithfulness_judge_v2")
    assert h1 == "a74d843549e3fa234707a7812a8543da8d9e402c18a9fc1043c1d223c8985ee6"
    assert h1 != h2
    assert p1 != p2
    assert "NEVER treat an abstention statement" in p2
    assert 'MUST ALWAYS output `"verdict": "abstained"`' in p2


def test_judge_v3_prompt_candidate_preserves_v1_and_v2() -> None:
    h1 = compute_judge_prompt_hash("faithfulness_judge_v1")
    h2 = compute_judge_prompt_hash("faithfulness_judge_v2")
    h3 = compute_judge_prompt_hash("faithfulness_judge_v3", "faithfulness_rubric_v2")
    assert h1 == "a74d843549e3fa234707a7812a8543da8d9e402c18a9fc1043c1d223c8985ee6"
    assert h2 == "0ae4ff7bea265500ccd4ce4ee5f0d04691ede3cb306e5f335464011c76503130"
    assert h3 == "648f895472236fb6b76b3d55e41c28da21512e2614998ee2ea32042c1938d23c"
    assert h3 not in (h1, h2)
    p3 = get_judge_system_prompt("faithfulness_judge_v3")
    for phrase in (
        "Do NOT downgrade a factually supported statement",
        "Do NOT penalize brevity alone",
        "compound Yes/No",
        "contradicted_claims",
        "abstention_appropriate",
        "verbatim in <supplied_evidence>",
        "faithfulness_rubric_v2",
    ):
        assert phrase in p3


def test_phase7_unique_configuration_deduplication() -> None:
    # Study A (chunking), B (retrieval), C (embedding), D (Top-K)
    configs = [
        ("fixed_size", "minilm_l6_v2", "dense", 8),      # baseline (A, B, C, D)
        ("section_aware", "minilm_l6_v2", "dense", 8),   # A
        ("semantic", "minilm_l6_v2", "dense", 8),        # A
        ("fixed_size", "minilm_l6_v2", "bm25", 8),       # B
        ("fixed_size", "minilm_l6_v2", "dense", 8),      # B dup
        ("fixed_size", "minilm_l6_v2", "hybrid_rrf", 8), # B
        ("fixed_size", "minilm_l6_v2", "dense", 8),      # C dup
        ("fixed_size", "bge_small_en_v1_5", "dense", 8), # C
        ("fixed_size", "gte_small", "dense", 8),         # C
        ("fixed_size", "minilm_l6_v2", "dense", 3),      # D
        ("fixed_size", "minilm_l6_v2", "dense", 5),      # D
        ("fixed_size", "minilm_l6_v2", "dense", 8),      # D dup
        ("fixed_size", "minilm_l6_v2", "dense", 10),     # D
    ]
    unique_indexes = {(c, e, r) for c, e, r, _k in configs}
    unique_rows = set(configs)
    assert len(unique_indexes) == 7
    assert len(unique_rows) == 10


def test_v1_cached_judge_validation_backward_compatible() -> None:
    legacy_payload = {
        "verdict_score_consistent": True,
        "abstention_status_consistent": True,
        "all_supporting_chunks_valid": True,
        "valid_supporting_chunk_ids": ["c1"],
        "invalid_supporting_chunk_ids": [],
        "warnings": [],
    }
    res = JudgeResult.model_validate_json(
        json.dumps(
            {
                "cache_key": "k",
                "question_id": "q",
                "paper_id": "p",
                "provider": "groq",
                "configured_model": "openai/gpt-oss-120b",
                "prompt_version": "faithfulness_judge_v1",
                "prompt_hash": "h",
                "status": "success",
                "input_abstained": False,
                "validation": legacy_payload,
                "created_at": "2026-12-25T00:00:00+00:00",
            }
        )
    )
    assert res.validation is not None
    assert res.validation.is_semantically_valid is True
    assert res.validation.evaluation_state == "valid"
