"""Unit and contract tests for Phase 7C-C (Option C) offline safety and gated runner.

Mocks and temporary databases are used strictly inside `tests/` to verify:
1. Fail-closed dual authorization gate blocks live generation without BOTH explicit
   `--authorize-live` AND complete non-placeholder faculty approval metadata.
2. Persistent cumulative attempt budget across resumed runs (never resets on restart).
3. Pre-invoke durable `in_flight` attempt reservation survives crashes/interruptions.
4. Fail-closed RPM/TPM/RPD rate limiting (no silent fall-through, token ceiling, ledger errors).
5. Invalid/corrupted cache entries are never returned as valid hits.
6. Fatal auth errors (`401`/`403`) halt immediately without burning remaining jobs.
7. Invalid structured outputs finalize as `invalid_response` and are not cached.
8. Objective evaluation: complete-case aligned bootstrap, failure sensitivity bounds,
   exact abstention denominators, citation disclaimer, and `NOT_EVALUATED` / `null` faithfulness.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from benchqa.chunking.tokenizers import WhitespaceOffsetTokenizer
from benchqa.experiments.phase7c_option_c import (
    EXPECTED_PROMPT_HASH,
    OPTION_C_CONFIGS,
    build_locked_generation_config,
    classify_retrieval_answer_gap,
    evaluate_option_c_artifacts,
    paired_paper_bootstrap_diff,
    run_option_c_live,
    score_objective_prediction,
    summarize_faithfulness_placeholder,
    verify_live_execution_authorization,
)
from benchqa.generation.cache import GenerationStore, compute_generation_cache_key
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.provider import GenerationProvider, ProviderResponse
from benchqa.generation.rate_limiter import QuotaExhaustedError, RateLimiter
from benchqa.generation.schemas import (
    GenerationInput,
    GenerationResult,
    StructuredAnswer,
    SuppliedChunk,
    TokenUsage,
)
from benchqa.schemas import AnswerAnnotation, GoldReference


def _valid_approval_payload() -> dict[str, str]:
    return {
        "faculty_approval_status": "APPROVED",
        "selected_option": "Option_C",
        "approved_by": "Dr. Reviewer (Unit Test Fixture)",
        "approval_date": "2026-12-26",
        "approval_evidence_reference": "TEST-FIXTURE-EMAIL-REF",
        "approved_research_scope": "Unit test fixture for Option C authorization gate.",
        "recorded_by": "Unit Test",
    }


def _write_approval(tmp_path: Path, overrides: dict[str, str] | None = None) -> Path:
    payload = _valid_approval_payload()
    if overrides:
        payload.update(overrides)
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class _CountingMockProvider(GenerationProvider):
    """Isolated unit-test mock returning deterministic JSON."""

    def __init__(self, answer: str = "yes", abstained: bool = False) -> None:
        self.calls = 0
        self.answer = answer
        self.abstained = abstained

    def invoke(self, system_instruction, user_prompt, gen_config):
        self.calls += 1
        cites = [] if self.abstained else ["p1::fixed_size::0000"]
        payload = json.dumps(
            {
                "answer": self.answer,
                "abstained": self.abstained,
                "cited_chunk_ids": cites,
            }
        )
        return ProviderResponse(
            text=payload,
            usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            returned_model_version=gen_config.model,
        )


class _AuthErrorMockProvider(GenerationProvider):
    """Simulates a 401 authentication failure."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, system_instruction, user_prompt, gen_config):
        self.calls += 1
        exc = RuntimeError("401 Unauthorized: invalid API key")
        exc.status_code = 401  # type: ignore[attr-defined]
        raise exc


class _CrashInterruptMockProvider(GenerationProvider):
    """Simulates abrupt process termination after remote request begins."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, system_instruction, user_prompt, gen_config):
        self.calls += 1
        raise KeyboardInterrupt("simulated abrupt crash after remote send")


class _MalformedMockProvider(GenerationProvider):
    """Simulates invalid non-JSON structured output."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, system_instruction, user_prompt, gen_config):
        self.calls += 1
        return ProviderResponse(
            text="not valid json {{{",
            usage=TokenUsage(input_tokens=80, output_tokens=10, total_tokens=90),
            returned_model_version=gen_config.model,
        )


def _make_fake_job(
    qid: str = "q1", paper_id: str = "p1", text: str = "We use Adam optimizer."
) -> tuple[dict[str, object], str]:
    tok = WhitespaceOffsetTokenizer()
    cfg = build_locked_generation_config()
    sc = SuppliedChunk(
        chunk_id=f"{paper_id}::fixed_size::0000",
        paper_id=paper_id,
        rank=1,
        text=text,
        token_count=4,
        source_paragraph_ids=[f"{paper_id}::sec::0"],
    )
    packed = pack_context_for_generation(
        GenerationInput(
            question_id=qid,
            paper_id=paper_id,
            question_text="Which optimizer is used?",
            retrieved_chunks=[sc],
        ),
        cfg,
        tok,
    )
    ck = compute_generation_cache_key(
        cfg, EXPECTED_PROMPT_HASH, qid, "Which optimizer is used?", packed
    )
    job: dict[str, object] = {
        "config_id": OPTION_C_CONFIGS[0].config_id,
        "question_id": qid,
        "paper_id": paper_id,
        "question_text": "Which optimizer is used?",
        "retrieval_latency_ms": 1.0,
        "primary_answer_type": "extractive",
        "is_unanswerable": False,
        "included_chunk_ids": packed.included_chunk_ids,
        "excluded_chunk_ids": packed.excluded_chunk_ids,
        "context_content_hash": packed.context_content_hash,
        "reference_prompt_tokens": packed.reference_prompt_tokens,
        "cache_key": ck,
        "cache_hit": False,
        "packed_context": packed,
    }
    return job, ck


def _make_gold(
    qid: str,
    paper_id: str,
    answer_type: str = "extractive",
    ref_strings: list[str] | None = None,
    is_unanswerable: bool = False,
) -> GoldReference:
    ann = AnswerAnnotation(
        annotation_id=f"{qid}_a0",
        annotation_index=0,
        answer_type="unanswerable" if is_unanswerable else answer_type,  # type: ignore[arg-type]
        unanswerable=is_unanswerable,
        yes_no=True if answer_type == "yes_no" and not is_unanswerable else None,
        extractive_spans=ref_strings or [] if answer_type == "extractive" else [],
        free_form_answer=(ref_strings[0] if ref_strings else "")
        if answer_type == "abstractive"
        else "",
    )
    return GoldReference(
        question_id=qid,
        paper_id=paper_id,
        split="eval",
        annotations=[ann],
        primary_answer_type="unanswerable" if is_unanswerable else answer_type,  # type: ignore[arg-type]
        is_unanswerable=is_unanswerable,
        is_primary_eval_eligible=not is_unanswerable,
    )


def test_dual_authorization_gate_blocks_missing_flag(tmp_path: Path) -> None:
    approval = _write_approval(tmp_path)
    with pytest.raises(PermissionError, match="--authorize-live"):
        verify_live_execution_authorization(False, approval)


def test_dual_authorization_gate_blocks_placeholders_and_wrong_option(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="faculty approval JSON"):
        verify_live_execution_authorization(True, None)

    for bad_override, match_text in (
        ({"faculty_approval_status": "PENDING"}, "APPROVED"),
        ({"selected_option": "Option_B"}, "Option_C"),
        ({"approved_by": "PENDING"}, "approved_by"),
        ({"approval_date": ""}, "approval_date"),
        ({"approval_evidence_reference": "N/A"}, "approval_evidence_reference"),
        ({"recorded_by": "TBD"}, "recorded_by"),
    ):
        bad_path = _write_approval(tmp_path, bad_override)
        with pytest.raises(PermissionError, match=match_text):
            verify_live_execution_authorization(True, bad_path)

    valid = _write_approval(tmp_path)
    out = verify_live_execution_authorization(True, valid)
    assert out["faculty_approval_status"] == "APPROVED"


def test_faithfulness_placeholder_is_strictly_null_not_evaluated() -> None:
    fh = summarize_faithfulness_placeholder()
    assert fh["status"] == "NOT_EVALUATED"
    assert fh["automated_substantive_faithfulness"] is None
    assert fh["supported_answer_coverage"] is None
    assert fh["judge_based_abstention_appropriateness"] is None
    assert fh["human_validated_faithfulness"] is None
    assert fh["judge_calls_made"] == 0


def test_all_seven_gap_categories_are_deterministic() -> None:
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=False, abstained=False, recall_at_8=1.0, token_f1=0.80
        )
        == "evidence_retrieved_high_overlap"
    )
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=False, abstained=False, recall_at_8=1.0, token_f1=0.20
        )
        == "evidence_retrieved_low_overlap"
    )
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=False, abstained=True, recall_at_8=1.0, token_f1=0.0
        )
        == "evidence_retrieved_abstained"
    )
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=False, abstained=False, recall_at_8=0.5, token_f1=0.20
        )
        == "evidence_missed_low_overlap"
    )
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=False, abstained=True, recall_at_8=0.0, token_f1=0.0
        )
        == "evidence_missed_abstained"
    )
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=True, abstained=True, recall_at_8=None, token_f1=None
        )
        == "unanswerable_abstained"
    )
    assert (
        classify_retrieval_answer_gap(
            is_unanswerable=True, abstained=False, recall_at_8=None, token_f1=None
        )
        == "unanswerable_substantive_answer"
    )


def test_failed_generation_is_scored_none_not_zero() -> None:
    gold = _make_gold("q1", "p1", "extractive", ["BERT base"])
    res = score_objective_prediction(
        gold=gold,
        generated_answer="",
        abstained=False,
        cited_chunk_ids=[],
        included_chunk_ids=["p1::c0"],
        recall_at_8=1.0,
        status="failed",
    )
    assert res["exact_match"] is None
    assert res["token_f1"] is None
    assert res["yes_no_correct"] is None
    assert res["citation_valid"] is None
    assert res["gap_category"] == "failed_generation"


def test_yes_no_and_citation_integrity_scoring() -> None:
    gold = _make_gold("q_yn", "p1", "yes_no", ["yes"])
    ok = score_objective_prediction(
        gold=gold,
        generated_answer="Yes, the paper uses cross-validation.",
        abstained=False,
        cited_chunk_ids=["p1::c0"],
        included_chunk_ids=["p1::c0", "p1::c1"],
        recall_at_8=1.0,
        status="success",
    )
    assert ok["yes_no_correct"] is True
    assert ok["citation_valid"] is True
    assert ok["citation_complete"] is True
    assert ok["missing_citation"] is False

    bad_cite = score_objective_prediction(
        gold=gold,
        generated_answer="No.",
        abstained=False,
        cited_chunk_ids=["p1::invented"],
        included_chunk_ids=["p1::c0"],
        recall_at_8=1.0,
        status="success",
    )
    assert bad_cite["yes_no_correct"] is False
    assert bad_cite["citation_valid"] is False
    assert bad_cite["invalid_citation_count"] == 1


def test_paired_paper_bootstrap_diff_deterministic() -> None:
    rows_a = [
        {"question_id": f"q{i}", "paper_id": f"p{i}", "token_f1": 0.2 + 0.01 * i}
        for i in range(10)
    ]
    rows_b = [
        {"question_id": f"q{i}", "paper_id": f"p{i}", "token_f1": 0.4 + 0.01 * i}
        for i in range(10)
    ]
    res1 = paired_paper_bootstrap_diff(rows_a, rows_b, "token_f1", resamples=500, seed=42)
    res2 = paired_paper_bootstrap_diff(rows_a, rows_b, "token_f1", resamples=500, seed=42)
    assert res1 == res2
    assert res1["defined"] is True
    assert abs(float(res1["mean_diff_b_minus_a"]) - 0.2) < 1e-6  # type: ignore[arg-type]
    assert float(res1["ci_low"]) > 0.0  # type: ignore[arg-type]


def test_rate_limiter_fails_closed_on_tpm_rpm_rpd_and_ledger_error(tmp_path: Path) -> None:
    db_path = tmp_path / "rl.db"
    store = GenerationStore(db_path)

    # 1. Single request token reservation exceeding TPM fails closed immediately
    lim_tok = RateLimiter(
        store,
        "google_genai",
        requests_per_minute=10,
        requests_per_day=100,
        tokens_per_minute=500,
    )
    with pytest.raises(QuotaExhaustedError, match="exceeds configured TPM"):
        lim_tok.acquire(estimated_tokens=600)

    # 2. Saturated RPM window fails closed after max_wait_cycles (never falls through!)
    store.record_api_attempt(
        "google_genai",
        "m",
        "q1",
        1,
        "success",
        total_tokens=100,
        timestamp_epoch=1000.0,
    )
    lim_rpm = RateLimiter(
        store,
        "google_genai",
        requests_per_minute=1,
        requests_per_day=10,
        tokens_per_minute=5000,
        sleep_fn=lambda _s: None,
        clock_fn=lambda: 1005.0,
        max_wait_cycles=2,
    )
    with pytest.raises(QuotaExhaustedError, match="remained saturated"):
        lim_rpm.acquire(estimated_tokens=100)

    # 3. Exhausted RPD fails closed immediately
    lim_rpd = RateLimiter(
        store,
        "google_genai",
        requests_per_minute=10,
        requests_per_day=1,
        tokens_per_minute=5000,
        clock_fn=lambda: 1005.0,
    )
    with pytest.raises(QuotaExhaustedError, match="Daily quota exhausted"):
        lim_rpd.acquire(estimated_tokens=100)

    # 4. Rolling 24h guard prevents premature reset across UTC midnight vs PT (UTC-8) reset
    db_24h = tmp_path / "rl_24h.db"
    store_24h = GenerationStore(db_24h)
    # 2026-12-25 23:30:00 UTC (epoch = 1798241400.0)
    prev_ts = 1_798_241_400.0
    # 2026-12-26 00:30:00 UTC (1 hour later, NEW UTC date, STILL SAME Pacific day!)
    next_utc_day_ts = prev_ts + 3600.0
    store_24h.record_api_attempt(
        "google_genai", "m", "q_prev", 1, "success", total_tokens=100, timestamp_epoch=prev_ts
    )
    lim_24h = RateLimiter(
        store_24h,
        "google_genai",
        requests_per_minute=10,
        requests_per_day=1,
        tokens_per_minute=5000,
        clock_fn=lambda: next_utc_day_ts,
    )
    with pytest.raises(QuotaExhaustedError, match="rolling_24h: 1"):
        lim_24h.acquire(estimated_tokens=50)

    # After full 24h + 1s elapses, rolling guard clears cleanly
    lim_24h_after = RateLimiter(
        store_24h,
        "google_genai",
        requests_per_minute=10,
        requests_per_day=1,
        tokens_per_minute=5000,
        clock_fn=lambda: prev_ts + 86_401.0,
    )
    assert lim_24h_after.acquire(estimated_tokens=50) == 0.0

    # 5. Unreadable ledger fails closed
    class _BrokenStore:
        def count_requests_on_date(self, provider: str, utc_date: str) -> int:
            raise sqlite3.OperationalError("database locked")

    lim_broken = RateLimiter(_BrokenStore(), "google_genai", 10, 100, 5000)  # type: ignore[arg-type]
    with pytest.raises(QuotaExhaustedError, match="Fail-closed"):
        lim_broken.acquire(estimated_tokens=50)


def test_corrupted_cache_entry_is_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "corrupt.db"
    store = GenerationStore(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT INTO generation_cache (
            cache_key, provider, configured_model, returned_model_version,
            prompt_version, prompt_hash, question_id, paper_id,
            context_content_hash, included_chunk_ids_json, excluded_chunk_ids_json,
            response_schema_version, generation_version, result_json, created_at
        ) VALUES ('bad_key', 'google_genai', 'm', 'm', 'qa_grounded_v1', 'ph',
                  'q1', 'p1', 'ch', '[]', '[]', '1.0.0', '1.0.0', '{corrupt json', '2026-01-01')
        """
    )
    conn.commit()
    conn.close()
    assert store.get_cached_success("bad_key") is None


def test_runner_reuses_cache_and_cumulative_budget_persists_across_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = WhitespaceOffsetTokenizer()
    job1, _ = _make_fake_job("q1", "p1", "Adam optimizer with lr 1e-4.")
    job2, _ = _make_fake_job("q2", "p1", "SGD optimizer with momentum 0.9.")
    prepared = {
        OPTION_C_CONFIGS[0].config_id: [job1, job2],
        OPTION_C_CONFIGS[1].config_id: [dict(job1, config_id=OPTION_C_CONFIGS[1].config_id)],
        OPTION_C_CONFIGS[2].config_id: [],
    }

    import benchqa.experiments.phase7c_option_c as mod

    monkeypatch.setattr(
        mod,
        "verify_and_prepare_contexts",
        lambda repo_root, ref_tokenizer, db_path=None: (prepared, {"verified": True}),
    )

    approval = _write_approval(tmp_path)
    db_path = tmp_path / "budget.db"
    out_dir = tmp_path / "out"

    # Run 1: max_attempts=1 => completes q1 only, stops with remaining=0
    mock1 = _CountingMockProvider(answer="Adam")
    s1 = run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=1,
        provider_override=mock1,
    )
    assert mock1.calls == 1
    assert s1["cumulative_attempts_used"] == 1
    assert s1["remaining_attempts_budget"] == 0
    assert s1["stopped_reason"] == "budget_exhausted"

    # Run 2 (restart with SAME max_attempts=1): MUST NOT reset budget => 0 provider calls!
    mock2 = _CountingMockProvider(answer="SGD")
    s2 = run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=1,
        provider_override=mock2,
    )
    assert mock2.calls == 0
    assert s2["stopped_reason"] == "budget_exhausted"

    # Run 3 (owner raises max_attempts=2): skips q1 from checkpoint, executes q2, reuses q1 cache!
    mock3 = _CountingMockProvider(answer="SGD")
    s3 = run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=2,
        provider_override=mock3,
    )
    assert mock3.calls == 1
    assert s3["cumulative_attempts_used"] == 2
    assert s3["stopped_reason"] == "budget_exhausted"
    assert s3["cache_hits_total"] == 1  # q1 checkpoint hit; halted cleanly at budget=0
    assert s3["judge_enabled"] is False
    assert s3["groq_calls_made"] == 0

    # Run 4 (budget=0): checkpoints + C2 q1 cache resolve with 0 live calls
    mock4 = _CountingMockProvider(answer="UNUSED")
    s4 = run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=2,
        provider_override=mock4,
    )
    assert mock4.calls == 0
    assert s4["cumulative_attempts_used"] == 2
    assert s4["cache_hits_total"] == 3  # q1 + q2 checkpoints + C2 q1 cache hit


def test_resume_middle_failure_does_not_truncate_checkpoint_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = WhitespaceOffsetTokenizer()
    job1, _ = _make_fake_job("q1", "p1", "Chunk A.")
    job2, _ = _make_fake_job("q2", "p1", "Chunk B.")
    prepared = {
        OPTION_C_CONFIGS[0].config_id: [job1, job2],
        OPTION_C_CONFIGS[1].config_id: [],
        OPTION_C_CONFIGS[2].config_id: [],
    }
    import benchqa.experiments.phase7c_option_c as mod

    monkeypatch.setattr(
        mod,
        "verify_and_prepare_contexts",
        lambda repo_root, ref_tokenizer, db_path=None: (prepared, {"verified": True}),
    )
    approval = _write_approval(tmp_path)
    out_dir = tmp_path / "out_tail"
    db_path = tmp_path / "tail.db"

    # First run: q1 fails malformed, q2 succeeds => checkpoint has 2 rows (q1 failed, q2 success)
    class _FailFirstThenOk(GenerationProvider):
        def __init__(self) -> None:
            self.n = 0

        def invoke(self, system_instruction, user_prompt, gen_config):
            self.n += 1
            if self.n <= 1:
                return ProviderResponse(
                    text="{bad json",
                    usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                )
            return ProviderResponse(
                text=json.dumps(
                    {
                        "answer": "ok",
                        "abstained": False,
                        "cited_chunk_ids": ["p1::fixed_size::0000"],
                    }
                ),
                usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
                returned_model_version=gen_config.model,
            )

    run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=5,
        provider_override=_FailFirstThenOk(),
    )
    # Resume: retries q1 (index 0), skips q2 (index 1); checkpoint MUST retain BOTH q1 AND q2!
    run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=5,
        provider_override=_CountingMockProvider(answer="fixed"),
    )
    ckpt = out_dir / "raw_predictions" / "C1_bm25_k8_predictions.jsonl"
    rows = [
        json.loads(line)
        for line in ckpt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["question_id"] for r in rows] == ["q1", "q2"]
    assert [r["status"] for r in rows] == ["success", "success"]


def test_crash_after_invoke_leaves_durable_in_flight_attempt_counted_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = WhitespaceOffsetTokenizer()
    job1, _ = _make_fake_job("q1", "p1", "Transformers use self-attention.")
    prepared = {
        OPTION_C_CONFIGS[0].config_id: [job1],
        OPTION_C_CONFIGS[1].config_id: [],
        OPTION_C_CONFIGS[2].config_id: [],
    }
    import benchqa.experiments.phase7c_option_c as mod

    monkeypatch.setattr(
        mod,
        "verify_and_prepare_contexts",
        lambda repo_root, ref_tokenizer, db_path=None: (prepared, {"verified": True}),
    )

    approval = _write_approval(tmp_path)
    db_path = tmp_path / "crash.db"
    out_dir = tmp_path / "out"

    with pytest.raises(KeyboardInterrupt):
        run_option_c_live(
            repo_root=tmp_path,
            ref_tokenizer=tok,
            authorize_live=True,
            faculty_approval_path=approval,
            output_dir=out_dir,
            db_path=db_path,
            max_attempts=1,
            provider_override=_CrashInterruptMockProvider(),
        )

    # Durable `in_flight` row must exist in SQLite!
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT status FROM api_usage_ledger").fetchall()
    conn.close()
    assert rows == [("in_flight",)]

    # Resume with max_attempts=1 MUST fail closed (budget exhausted by uncertain in_flight attempt)
    mock_after = _CountingMockProvider()
    s_after = run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=out_dir,
        db_path=db_path,
        max_attempts=1,
        provider_override=mock_after,
    )
    assert mock_after.calls == 0
    assert s_after["cumulative_attempts_used"] == 1
    assert s_after["stopped_reason"] == "budget_exhausted"


def test_auth_error_halts_immediately_and_malformed_output_not_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = WhitespaceOffsetTokenizer()
    job1, _ = _make_fake_job("q1", "p1", "Chunk 1.")
    job2, _ = _make_fake_job("q2", "p1", "Chunk 2.")
    prepared = {
        OPTION_C_CONFIGS[0].config_id: [job1, job2],
        OPTION_C_CONFIGS[1].config_id: [],
        OPTION_C_CONFIGS[2].config_id: [],
    }
    import benchqa.experiments.phase7c_option_c as mod

    monkeypatch.setattr(
        mod,
        "verify_and_prepare_contexts",
        lambda repo_root, ref_tokenizer, db_path=None: (prepared, {"verified": True}),
    )

    approval = _write_approval(tmp_path)
    # 1. Auth 401 stops after 1 call (never tries q2)
    auth_mock = _AuthErrorMockProvider()
    s_auth = run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=tmp_path / "auth_out",
        db_path=tmp_path / "auth.db",
        max_attempts=10,
        provider_override=auth_mock,
    )
    assert auth_mock.calls == 1
    assert str(s_auth["stopped_reason"]).startswith("fatal_auth_or_config_error:FatalHTTP401")

    # 2. Malformed output records `invalid_response` and caches 0 entries
    mal_db = tmp_path / "mal.db"
    mal_mock = _MalformedMockProvider()
    run_option_c_live(
        repo_root=tmp_path,
        ref_tokenizer=tok,
        authorize_live=True,
        faculty_approval_path=approval,
        output_dir=tmp_path / "mal_out",
        db_path=mal_db,
        max_attempts=5,
        provider_override=mal_mock,
    )
    conn = sqlite3.connect(mal_db)
    statuses = [r[0] for r in conn.execute("SELECT status FROM api_usage_ledger").fetchall()]
    cached_n = conn.execute("SELECT COUNT(*) FROM generation_cache").fetchone()[0]
    conn.close()
    assert statuses == ["invalid_response", "invalid_response"]
    assert cached_n == 0


def test_evaluate_option_c_complete_case_and_failure_sensitivity(tmp_path: Path) -> None:
    bmk = tmp_path / "data" / "benchmark" / "qasper_en_180_v1"
    bmk.mkdir(parents=True)
    g1 = _make_gold("q1", "p1", "extractive", ["Adam"])
    g2 = _make_gold("q2", "p2", "extractive", ["SGD"])
    g3 = _make_gold("q3", "p3", "unanswerable", is_unanswerable=True)
    (bmk / "eval_gold_references.jsonl").write_text(
        "\n".join(g.model_dump_json() for g in (g1, g2, g3)) + "\n", encoding="utf-8"
    )

    ret_dir = tmp_path / "artifacts" / "frozen_retrieval_phase7a" / "per_question"
    ret_dir.mkdir(parents=True)
    ret_rows = [
        {"question_id": q, "metrics_by_k": {"8": {"defined": True, "recall_at_k": 1.0}}}
        for q in ("q1", "q2")
    ]
    for spec in OPTION_C_CONFIGS:
        (ret_dir / spec.per_question_filename).write_text(
            "\n".join(json.dumps(r) for r in ret_rows) + "\n", encoding="utf-8"
        )

    out_dir = tmp_path / "out_eval"
    pred_dir = out_dir / "raw_predictions"
    pred_dir.mkdir(parents=True)

    def _res(qid: str, pid: str, ans: str, abst: bool, status: str = "success") -> str:
        return GenerationResult(
            cache_key=f"ck_{qid}",
            question_id=qid,
            paper_id=pid,
            provider="google_genai",
            configured_model="gemini-3.5-flash-lite",
            prompt_version="qa_grounded_v1",
            prompt_hash=EXPECTED_PROMPT_HASH,
            status=status,  # type: ignore[arg-type]
            structured_answer=(
                StructuredAnswer(answer=ans, abstained=abst, cited_chunk_ids=[] if abst else ["c0"])
                if status == "success"
                else None
            ),
            included_chunk_ids=["c0"],
            created_at="2026-12-26T00:00:00+00:00",
        ).model_dump_json()

    # C1: q1=Adam (EM=1), q2=failed, q3=abstained
    (pred_dir / "C1_bm25_k8_predictions.jsonl").write_text(
        "\n".join(
            [
                _res("q1", "p1", "Adam", False),
                _res("q2", "p2", "", False, "failed"),
                _res("q3", "p3", "", True),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # C2 & C3: all succeed
    for fn in ("C2_dense_minilm_k8_predictions.jsonl", "C3_hybrid_rrf_k8_predictions.jsonl"):
        (pred_dir / fn).write_text(
            "\n".join(
                [
                    _res("q1", "p1", "Adam", False),
                    _res("q2", "p2", "SGD", False),
                    _res("q3", "p3", "", True),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    rep = evaluate_option_c_artifacts(tmp_path, output_dir=out_dir)
    assert rep["faithfulness"]["status"] == "NOT_EVALUATED"
    c1 = rep["configurations"]["C1_bm25_k8"]  # type: ignore[index]
    assert c1["failed_count"] == 1
    assert c1["missing_count"] == 93
    assert c1["failure_sensitivity_bounds"]["em_worst_case_failed_as_0"] == 0.5
    assert c1["failure_sensitivity_bounds"]["em_best_case_failed_as_1"] == 1.0
    assert c1["answerable_abstention"] == {"abstained": 0, "total": 1, "rate": 0.0}
    assert c1["unanswerable_abstention"] == {"abstained": 1, "total": 1, "rate": 1.0}
    assert "does NOT establish factual entailment" in c1["citation_validity_note"]
    cc = rep["complete_case_comparisons"]["C2_dense_minilm_k8_minus_C1_bm25_k8"]  # type: ignore[index]
    assert cc["aligned_complete_case_questions"] == 2  # q1 + q3 aligned
