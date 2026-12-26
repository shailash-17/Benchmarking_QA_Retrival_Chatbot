"""Development judge pilot runner, exact cached-context loader, and post-hoc gap analysis.

Strict boundary:
- Loads exact cached Phase 5 `GenerationResult` records from SQLite `generation_cache`
  plus exact supplied chunk texts from saved chunk JSONL (NO re-retrieval).
- Constructs `JudgeInput` with ZERO access to gold answers, gold evidence, retrieval scores,
  EM, F1, or human labels.
- Joins judge verdicts with retrieval & generation metrics strictly AFTER judge inference
  completes for exploratory development analysis.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import canonical_json, sha256_file
from benchqa.db import connect_db
from benchqa.evaluation.judge_prompts import (
    build_judge_user_prompt,
    get_judge_system_prompt,
)
from benchqa.evaluation.judge_provider import JudgeService
from benchqa.evaluation.judge_schemas import (
    JudgeChunk,
    JudgeConfig,
    JudgeInput,
    JudgeResult,
)
from benchqa.generation.schemas import GenerationResult
from benchqa.schemas import GoldReference, QuestionInput


def load_cached_generation_results_by_cache_keys(
    db_path: Path,
    cache_keys_by_qid: dict[str, str],
) -> dict[str, GenerationResult]:
    """Load exact `GenerationResult` entries by deterministic `cache_key` (zero collisions)."""
    conn: sqlite3.Connection = connect_db(db_path)
    try:
        out: dict[str, GenerationResult] = {}
        for qid, ckey in sorted(cache_keys_by_qid.items()):
            row = conn.execute(
                "SELECT result_json FROM generation_cache WHERE cache_key = ?",
                (ckey,),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"Missing cached generation entry for question '{qid}' cache_key '{ckey}'."
                )
            out[qid] = GenerationResult.model_validate_json(row["result_json"])
        return out
    finally:
        conn.close()


def load_cached_generation_results(
    db_path: Path,
    question_ids: Sequence[str],
    prompt_version: str | None = None,
) -> dict[str, GenerationResult]:
    """Load exact cached successful `GenerationResult` entries from SQLite."""
    conn: sqlite3.Connection = connect_db(db_path)
    try:
        wanted = set(question_ids)
        if prompt_version is not None:
            rows = conn.execute(
                "SELECT question_id, result_json FROM generation_cache "
                "WHERE prompt_version = ? ORDER BY created_at",
                (prompt_version,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT question_id, result_json FROM generation_cache ORDER BY created_at"
            ).fetchall()
        out: dict[str, GenerationResult] = {}
        for r in rows:
            qid = str(r["question_id"])
            if qid in wanted:
                out[qid] = GenerationResult.model_validate_json(r["result_json"])
        missing = sorted(wanted - set(out.keys()))
        if missing:
            raise ValueError(
                f"Missing cached generation entries (prompt_version={prompt_version}) "
                f"for: {missing}"
            )
        return out
    finally:
        conn.close()


def build_judge_inputs_from_cached_generations(
    questions: Sequence[QuestionInput],
    gen_results_by_qid: dict[str, GenerationResult],
    chunks_by_id: dict[str, dict[str, object]],
) -> list[JudgeInput]:
    """Build strictly isolated `JudgeInput` records using exact supplied chunks ONLY."""
    items: list[JudgeInput] = []
    for q in sorted(questions, key=lambda x: x.question_id):
        gres = gen_results_by_qid[q.question_id]
        if gres.status != "success" or gres.structured_answer is None:
            raise ValueError(f"Generation result for {q.question_id} is not successful.")
        supplied: list[JudgeChunk] = []
        for rank, cid in enumerate(gres.included_chunk_ids, start=1):
            raw_c = chunks_by_id.get(cid)
            if raw_c is None:
                raise KeyError(f"Supplied chunk_id '{cid}' missing from chunk artifacts.")
            supplied.append(
                JudgeChunk(chunk_id=cid, rank=rank, text=str(raw_c["text"]))
            )
        items.append(
            JudgeInput(
                question_id=q.question_id,
                paper_id=q.paper_id,
                question_text=q.question_text,
                supplied_chunks=supplied,
                generated_answer=gres.structured_answer.answer,
                cited_chunk_ids=list(gres.structured_answer.cited_chunk_ids),
                abstained=gres.structured_answer.abstained,
            )
        )
    return items


def estimate_judge_budget(
    judge_inputs: Sequence[JudgeInput],
    judge_config: JudgeConfig,
    ref_tokenizer: TokenCounter,
) -> dict[str, object]:
    """Estimate Groq judge request count and reference token budget before live calls."""
    sys_prompt = get_judge_system_prompt(judge_config.prompt_version)
    sys_toks = ref_tokenizer.count_tokens(sys_prompt)
    prompt_toks = [
        sys_toks + ref_tokenizer.count_tokens(build_judge_user_prompt(ji)) for ji in judge_inputs
    ]
    max_out = len(judge_inputs) * judge_config.max_output_tokens
    return {
        "item_count": len(judge_inputs),
        "non_abstained_count": sum(1 for ji in judge_inputs if not ji.abstained),
        "abstained_count": sum(1 for ji in judge_inputs if ji.abstained),
        "estimated_requests_no_retry": len(judge_inputs),
        "max_approved_requests_budget": judge_config.max_total_requests_budget,
        "reference_tokenizer": ref_tokenizer.identifier,
        "estimated_input_tokens_total": sum(prompt_toks),
        "estimated_input_tokens_mean": round(statistics.fmean(prompt_toks), 1)
        if prompt_toks
        else 0.0,
        "estimated_input_tokens_max": max(prompt_toks) if prompt_toks else 0,
        "max_possible_output_tokens_total": max_out,
        "configured_model": judge_config.model,
        "configured_rpm": judge_config.requests_per_minute,
        "configured_tpm": judge_config.tokens_per_minute,
        "configured_rpd": judge_config.requests_per_day,
        "configured_tpd": judge_config.tokens_per_day,
    }


def summarize_judge_results(
    judge_inputs: Sequence[JudgeInput],
    results_by_qid: dict[str, JudgeResult],
) -> dict[str, object]:
    """Compute honest verdict counts, denominators, faithfulness score, and latency stats."""
    success = 0
    failed = 0
    quota_stopped = 0
    skipped_budget = 0
    cache_hits = 0
    live_attempts = 0
    hist_attempts = 0

    verdict_counts: Counter[str] = Counter()
    non_abst_scores: list[int] = []
    abst_app_true = 0
    abst_app_false = 0
    abst_app_missing = 0
    score_consistent_count = 0
    abst_consistent_count = 0
    sup_chunk_valid_count = 0
    sup_chunk_invalid_count = 0

    orig_latencies: list[float] = []
    cache_latencies: list[float] = []
    hist_in_tok = 0
    hist_out_tok = 0
    hist_tot_tok = 0
    live_in_tok = 0
    live_out_tok = 0
    live_tot_tok = 0

    for ji in judge_inputs:
        res = results_by_qid[ji.question_id]
        if res.cache_hit:
            cache_hits += 1
        live_attempts += 0 if res.cache_hit else (res.live_attempts_in_run or res.attempts_used)
        hist_attempts += res.historical_attempts_used or res.attempts_used

        if res.status == "success" and res.structured_judgment is not None:
            success += 1
            sj = res.structured_judgment
            verdict_counts[sj.verdict] += 1
            if not ji.abstained and sj.score is not None:
                non_abst_scores.append(sj.score)
            if ji.abstained:
                if sj.abstention_appropriate is True:
                    abst_app_true += 1
                elif sj.abstention_appropriate is False:
                    abst_app_false += 1
                else:
                    abst_app_missing += 1

            if res.validation is not None:
                if res.validation.verdict_score_consistent:
                    score_consistent_count += 1
                if res.validation.abstention_status_consistent:
                    abst_consistent_count += 1
                if res.validation.all_supporting_chunks_valid:
                    sup_chunk_valid_count += 1
                else:
                    sup_chunk_invalid_count += 1

            orig_ms = (
                res.original_api_latency_ms
                if res.original_api_latency_ms is not None
                else res.api_latency_ms
            )
            if orig_ms is not None:
                orig_latencies.append(orig_ms)
            if res.cache_lookup_latency_ms is not None:
                cache_latencies.append(res.cache_lookup_latency_ms)

            hist_in_tok += res.provider_usage.input_tokens or 0
            hist_out_tok += res.provider_usage.output_tokens or 0
            hist_tot_tok += res.provider_usage.total_tokens or 0
            if not res.cache_hit:
                live_in_tok += res.provider_usage.input_tokens or 0
                live_out_tok += res.provider_usage.output_tokens or 0
                live_tot_tok += res.provider_usage.total_tokens or 0
        elif res.status == "failed":
            failed += 1
        elif res.status == "quota_stopped":
            quota_stopped += 1
        elif res.status == "skipped_budget":
            skipped_budget += 1

    mean_raw = statistics.fmean(non_abst_scores) if non_abst_scores else None
    mean_norm = (mean_raw / 2.0) if mean_raw is not None else None
    abst_app_denom = abst_app_true + abst_app_false

    return {
        "total_items": len(judge_inputs),
        "judge_counts": {
            "success": success,
            "failed": failed,
            "quota_stopped": quota_stopped,
            "skipped_budget": skipped_budget,
            "cache_hits": cache_hits,
            "live_api_attempts_in_run": live_attempts,
            "historical_api_attempts_for_results": hist_attempts,
        },
        "verdict_distribution": {
            "supported": verdict_counts.get("supported", 0),
            "partially_supported": verdict_counts.get("partially_supported", 0),
            "unsupported": verdict_counts.get("unsupported", 0),
            "abstained": verdict_counts.get("abstained", 0),
        },
        "faithfulness_non_abstained": {
            "denominator": len(non_abst_scores),
            "mean_score_0_to_2": round(mean_raw, 4) if mean_raw is not None else None,
            "mean_normalized_0_to_1": round(mean_norm, 4) if mean_norm is not None else None,
        },
        "abstention_appropriateness": {
            "denominator_with_bool": abst_app_denom,
            "appropriate_count": abst_app_true,
            "inappropriate_count": abst_app_false,
            "missing_count": abst_app_missing,
            "appropriate_rate": (
                round(abst_app_true / abst_app_denom, 4) if abst_app_denom else None
            ),
        },
        "validation": {
            "denominator": success,
            "verdict_score_consistent_count": score_consistent_count,
            "abstention_status_consistent_count": abst_consistent_count,
            "all_supporting_chunks_valid_count": sup_chunk_valid_count,
            "supporting_chunks_invalid_count": sup_chunk_invalid_count,
        },
        "token_usage_provider_reported": {
            "input_tokens": hist_in_tok,
            "output_tokens": hist_out_tok,
            "total_tokens": hist_tot_tok,
            "live_input_tokens_in_run": live_in_tok,
            "live_output_tokens_in_run": live_out_tok,
            "live_total_tokens_in_run": live_tot_tok,
            "historical_input_tokens_for_results": hist_in_tok,
            "historical_output_tokens_for_results": hist_out_tok,
            "historical_total_tokens_for_results": hist_tot_tok,
        },
        "latency_ms": {
            "original_api_mean": (
                round(statistics.fmean(orig_latencies), 2) if orig_latencies else None
            ),
            "original_api_median": (
                round(statistics.median(orig_latencies), 2) if orig_latencies else None
            ),
            "original_api_max": round(max(orig_latencies), 2) if orig_latencies else None,
            "cache_lookup_mean": (
                round(statistics.fmean(cache_latencies), 3) if cache_latencies else None
            ),
        },
        "notes": [
            "Exploratory development judge pilot only (NOT final frozen_eval results).",
            "Automated judge reliability is NOT established until validated against genuine "
            "independent human annotations.",
            "Abstained answers receive score=null and are excluded from non-abstained faithfulness "
            "means; abstention appropriateness is reported separately.",
        ],
    }


def compute_exploratory_retrieval_faithfulness_join(
    judge_results_by_qid: dict[str, JudgeResult],
    gen_pilot_rows_by_qid: dict[str, dict[str, object]],
    gold_by_qid: dict[str, GoldReference],
) -> dict[str, object]:
    """Post-hoc exploratory join strictly AFTER judge inference completes."""
    joined_rows: list[dict[str, object]] = []
    by_verdict_metrics: dict[str, list[dict[str, float | None]]] = {}
    ret_hit_unsupported: list[str] = []
    low_f1_supported: list[str] = []
    abst_by_evidence: Counter[str] = Counter()

    for qid in sorted(judge_results_by_qid.keys()):
        jres = judge_results_by_qid[qid]
        grow = gen_pilot_rows_by_qid.get(qid, {})
        gold = gold_by_qid[qid]
        if jres.status != "success" or jres.structured_judgment is None:
            continue
        sj = jres.structured_judgment
        rec5 = grow.get("retrieval_recall_at_5")
        mrr5 = grow.get("retrieval_mrr_at_5")
        f1 = grow.get("token_f1")
        em = grow.get("exact_match")
        cit_valid = bool((grow.get("citation_validation") or {}).get("all_citations_valid"))  # type: ignore[union-attr]
        sup_cov = grow.get("supplied_context_gold_coverage")

        r_val = float(rec5) if isinstance(rec5, (int, float)) else None
        m_val = float(mrr5) if isinstance(mrr5, (int, float)) else None
        f1_val = float(f1) if isinstance(f1, (int, float)) else None
        em_val = float(em) if isinstance(em, (int, float)) else None
        cov_val = float(sup_cov) if isinstance(sup_cov, (int, float)) else None

        by_verdict_metrics.setdefault(sj.verdict, []).append(
            {"recall_5": r_val, "mrr_5": m_val, "f1": f1_val, "em": em_val}
        )

        if sj.verdict == "unsupported" and r_val is not None and r_val >= 0.5:
            ret_hit_unsupported.append(qid)
        if sj.verdict == "supported" and f1_val is not None and f1_val < 0.5:
            low_f1_supported.append(qid)
        if sj.verdict == "abstained":
            if gold.is_unanswerable:
                ev_state = "unanswerable_gold"
            elif r_val is not None and r_val >= 0.5:
                ev_state = "answerable_evidence_retrieved"
            else:
                ev_state = "answerable_evidence_missed"
            app_lbl = "judge_appropriate" if sj.abstention_appropriate else "judge_inappropriate"
            abst_by_evidence[f"{ev_state}__{app_lbl}"] += 1

        joined_rows.append(
            {
                "question_id": qid,
                "paper_id": jres.paper_id,
                "primary_answer_type": gold.primary_answer_type,
                "is_unanswerable": gold.is_unanswerable,
                "judge_verdict": sj.verdict,
                "judge_score": sj.score,
                "abstention_appropriate": sj.abstention_appropriate,
                "generator_citation_valid": cit_valid,
                "retrieval_recall_at_5": r_val,
                "retrieval_mrr_at_5": m_val,
                "supplied_context_gold_coverage": cov_val,
                "exact_match": em_val,
                "token_f1": f1_val,
            }
        )

    def _mean(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(statistics.fmean(clean), 4) if clean else None

    summary_by_verdict = {
        v: {
            "count": len(items),
            "mean_recall_at_5": _mean([x["recall_5"] for x in items]),
            "mean_mrr_at_5": _mean([x["mrr_5"] for x in items]),
            "mean_token_f1": _mean([x["f1"] for x in items]),
            "mean_exact_match": _mean([x["em"] for x in items]),
        }
        for v, items in sorted(by_verdict_metrics.items())
    }

    return {
        "exploratory_only": True,
        "by_judge_verdict": summary_by_verdict,
        "retrieval_hit_ge_0.5_but_unsupported_qids": ret_hit_unsupported,
        "low_lexical_f1_lt_0.5_but_supported_qids": low_f1_supported,
        "abstention_vs_evidence_availability": dict(sorted(abst_by_evidence.items())),
        "joined_rows": joined_rows,
        "caveat": (
            "Exploratory development observations only (n=24). Do not infer causation or "
            "equate low lexical F1 with hallucination."
        ),
    }


def run_judge_pilot(
    judge_inputs: Sequence[JudgeInput],
    judge_service: JudgeService,
    ref_tokenizer: TokenCounter,
    output_dir: Path,
    gen_pilot_rows_by_qid: dict[str, dict[str, object]] | None = None,
    gold_by_qid: dict[str, GoldReference] | None = None,
    use_cache: bool = True,
) -> dict[str, object]:
    """Execute sequential, resumable, budget-bounded faithfulness judge pilot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sys_toks = ref_tokenizer.count_tokens(judge_service.system_prompt)
    budget = judge_service.config.max_total_requests_budget
    attempts_spent = 0
    results_by_qid: dict[str, JudgeResult] = {}

    for ji in judge_inputs:
        est_toks = sys_toks + ref_tokenizer.count_tokens(build_judge_user_prompt(ji))
        remaining = max(0, budget - attempts_spent)
        res = judge_service.evaluate(
            judge_input=ji,
            estimated_prompt_tokens=est_toks,
            use_cache=use_cache,
            remaining_run_budget=remaining,
        )
        attempts_spent += res.live_attempts_in_run
        results_by_qid[ji.question_id] = res

    summary = summarize_judge_results(judge_inputs, results_by_qid)

    per_q_path = output_dir / "judge_per_question.jsonl"
    with per_q_path.open("w", encoding="utf-8", newline="\n") as handle:
        for ji in judge_inputs:
            res = results_by_qid[ji.question_id]
            handle.write(canonical_json(res.model_dump(mode="json")) + "\n")

    report: dict[str, object] = {
        "phase": "phase6_groq_judge_dev_pilot",
        "split": "dev",
        "provider": judge_service.config.provider,
        "configured_model": judge_service.config.model,
        "rubric_version": judge_service.config.rubric_version,
        "prompt_version": judge_service.config.prompt_version,
        "prompt_hash": judge_service.prompt_hash,
        "response_schema_version": judge_service.config.response_schema_version,
        "judge_implementation_version": judge_service.config.judge_implementation_version,
        "summary": summary,
        "per_question_file": str(per_q_path),
        "per_question_sha256": sha256_file(per_q_path),
        "created_at": datetime.now(UTC).isoformat(),
    }

    if gen_pilot_rows_by_qid is not None and gold_by_qid is not None:
        join_analysis = compute_exploratory_retrieval_faithfulness_join(
            results_by_qid, gen_pilot_rows_by_qid, gold_by_qid
        )
        join_path = output_dir / "retrieval_faithfulness_join_dev.json"
        join_path.write_text(
            json.dumps(join_analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        report["retrieval_faithfulness_join_file"] = str(join_path)

    summary_path = output_dir / "judge_summary.json"
    summary_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def build_validated_judge_audit(
    judge_jsonl_path: Path,
    arm_label: str,
) -> dict[str, object]:
    """Offline strict v1.1.0 re-validation audit of saved judge JSONL (never edits raw files).

    Explicitly separates:
    - Raw parsed HTTP/schema-valid verdict counts vs. strictly semantically valid verdict counts.
    - Semantically invalid records (excluded from valid faithfulness/abstention denominators).
    - Missing/failed/unexecuted evaluations.
    """
    from benchqa.evaluation.judge_provider import validate_judge_response
    from benchqa.evaluation.judge_schemas import JUDGE_VALIDATION_VERSION, JudgeChunk

    records = [
        JudgeResult.model_validate_json(ln)
        for ln in judge_jsonl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    raw_verdicts: Counter[str] = Counter()
    valid_verdicts: Counter[str] = Counter()
    gen_abstained = 0
    gen_substantive = 0
    invalid_records: list[dict[str, object]] = []
    failed_or_missing: list[str] = []
    valid_subst_scores: list[int] = []
    valid_abst_true = 0
    valid_abst_false = 0
    raw_abst_true = 0
    raw_abst_false = 0

    for res in records:
        if res.input_abstained:
            gen_abstained += 1
        else:
            gen_substantive += 1

        if res.status != "success" or res.structured_judgment is None:
            failed_or_missing.append(res.question_id)
            continue

        sj = res.structured_judgment
        raw_verdicts[sj.verdict] += 1
        if res.input_abstained:
            if sj.abstention_appropriate is True:
                raw_abst_true += 1
            elif sj.abstention_appropriate is False:
                raw_abst_false += 1

        # Re-validate against strict v1.1.0 semantic consistency rules (NO rewriting!)
        ji_stub = JudgeInput(
            question_id=res.question_id,
            paper_id=res.paper_id,
            question_text="",
            supplied_chunks=[
                JudgeChunk(chunk_id=cid, rank=i, text="")
                for i, cid in enumerate(res.supplied_chunk_ids, start=1)
            ],
            generated_answer="",
            cited_chunk_ids=res.cited_chunk_ids,
            abstained=res.input_abstained,
        )
        strict_val = validate_judge_response(sj, ji_stub)
        if not strict_val.is_semantically_valid:
            invalid_records.append(
                {
                    "question_id": res.question_id,
                    "input_abstained": res.input_abstained,
                    "raw_verdict": sj.verdict,
                    "raw_score": sj.score,
                    "raw_abstention_appropriate": sj.abstention_appropriate,
                    "evaluation_state": strict_val.evaluation_state,
                    "warnings": strict_val.warnings,
                }
            )
            continue

        valid_verdicts[sj.verdict] += 1
        if not res.input_abstained and sj.score is not None:
            valid_subst_scores.append(sj.score)
        elif res.input_abstained:
            if sj.abstention_appropriate is True:
                valid_abst_true += 1
            elif sj.abstention_appropriate is False:
                valid_abst_false += 1

    n_total = len(records)
    valid_subst_n = len(valid_subst_scores)
    valid_abst_n = valid_abst_true + valid_abst_false
    valid_total = valid_subst_n + valid_abst_n
    mean_raw = statistics.fmean(valid_subst_scores) if valid_subst_scores else None
    mean_norm = (mean_raw / 2.0) if mean_raw is not None else None

    return {
        "arm": arm_label,
        "source_file": str(judge_jsonl_path),
        "validation_version": JUDGE_VALIDATION_VERSION,
        "total_items": n_total,
        "generator_abstained_count": gen_abstained,
        "generator_substantive_count": gen_substantive,
        "raw_verdict_distribution": {
            "supported": raw_verdicts.get("supported", 0),
            "partially_supported": raw_verdicts.get("partially_supported", 0),
            "unsupported": raw_verdicts.get("unsupported", 0),
            "abstained": raw_verdicts.get("abstained", 0),
        },
        "validated_verdict_distribution": {
            "supported": valid_verdicts.get("supported", 0),
            "partially_supported": valid_verdicts.get("partially_supported", 0),
            "unsupported": valid_verdicts.get("unsupported", 0),
            "abstained": valid_verdicts.get("abstained", 0),
        },
        "invalid_judgment_count": len(invalid_records),
        "invalid_records": invalid_records,
        "failed_or_missing_count": len(failed_or_missing),
        "failed_or_missing_qids": failed_or_missing,
        "valid_evaluation_completeness_rate": (
            round(valid_total / n_total, 4) if n_total else None
        ),
        "faithfulness_substantive_valid_only": {
            "denominator": valid_subst_n,
            "mean_score_0_to_2": round(mean_raw, 4) if mean_raw is not None else None,
            "mean_normalized_0_to_1": round(mean_norm, 4) if mean_norm is not None else None,
        },
        "abstention_appropriateness_raw": {
            "denominator": raw_abst_true + raw_abst_false,
            "appropriate_count": raw_abst_true,
            "inappropriate_count": raw_abst_false,
            "appropriate_rate": (
                round(raw_abst_true / (raw_abst_true + raw_abst_false), 4)
                if (raw_abst_true + raw_abst_false)
                else None
            ),
        },
        "abstention_appropriateness_valid_only": {
            "denominator": valid_abst_n,
            "appropriate_count": valid_abst_true,
            "inappropriate_count": valid_abst_false,
            "appropriate_rate": (
                round(valid_abst_true / valid_abst_n, 4) if valid_abst_n else None
            ),
        },
        "supported_answer_coverage_all": {
            "denominator": n_total,
            "valid_supported_count": valid_verdicts.get("supported", 0),
            "valid_supported_rate": (
                round(valid_verdicts.get("supported", 0) / n_total, 4) if n_total else None
            ),
        },
    }
