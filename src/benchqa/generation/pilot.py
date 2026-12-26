"""Development-only stratified 24-question generation pilot, evaluation, and gap analysis.

Anti-leakage separation:
- Offline sampling uses `GoldReference` strictly to stratify answer types (20 answerable +
  4 unanswerable, seed=42).
- `GenerationInput` passed into context packing & `GeminiProvider` contains ONLY
  `question_id`, `paper_id`, `question_text`, and ranked `SuppliedChunk` texts.
- Gold references are re-joined strictly AFTER generation completes to compute Phase 1 EM,
  Token F1, abstention rates, citation validity, and exploratory retrieval-to-answer gap buckets.
"""

from __future__ import annotations

import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import canonical_json, sha256_file
from benchqa.evaluation.metrics import (
    evaluate_answer_against_annotations,
)
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.provider import GenerationService
from benchqa.generation.schemas import (
    GenerationConfig,
    GenerationInput,
    GenerationResult,
    PackedContext,
    SuppliedChunk,
)
from benchqa.schemas import GoldReference, QuestionInput


def select_stratified_dev_pilot(
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    answerable_target: int = 20,
    unanswerable_target: int = 4,
    seed: int = 42,
) -> list[QuestionInput]:
    """Deterministically sample `dev` questions balancing answerable types and unanswerable.

    Prefer `primary_eval_eligible` answerable questions (with mapped gold paragraphs) so
    preliminary retrieval-to-answer gap analysis is well-defined.
    """
    for q in questions:
        if q.split != "dev":
            raise ValueError(f"Pilot selector restricted strictly to 'dev' split, got {q.split}.")

    by_type: dict[str, list[QuestionInput]] = defaultdict(list)
    unanswerable_pool: list[QuestionInput] = []

    for q in sorted(questions, key=lambda x: x.question_id):
        g = gold_by_qid[q.question_id]
        if g.is_unanswerable:
            unanswerable_pool.append(q)
        elif g.is_primary_eval_eligible:
            by_type[g.primary_answer_type].append(q)

    rng = random.Random(seed)
    for bucket in by_type.values():
        rng.shuffle(bucket)
    rng.shuffle(unanswerable_pool)

    # Round-robin across answerable types (`extractive`, `abstractive`, `yes_no`)
    selected_ans: list[QuestionInput] = []
    type_order = sorted(by_type.keys())
    cursors = {t: 0 for t in type_order}
    while len(selected_ans) < answerable_target:
        progressed = False
        for t in type_order:
            if len(selected_ans) >= answerable_target:
                break
            idx = cursors[t]
            if idx < len(by_type[t]):
                selected_ans.append(by_type[t][idx])
                cursors[t] = idx + 1
                progressed = True
        if not progressed:
            break

    selected_unans = unanswerable_pool[:unanswerable_target]
    combined = sorted(selected_ans + selected_unans, key=lambda q: q.question_id)
    return combined


def load_saved_retrieval_rows(
    per_question_jsonl: Path,
    chunks_by_id: dict[str, dict[str, object]],
    top_k: int = 5,
) -> tuple[dict[str, list[SuppliedChunk]], dict[str, dict[str, object]]]:
    """Load saved Phase 4/3 retrieval rankings into Zone 1 `SuppliedChunk` lists."""
    chunks_by_qid: dict[str, list[SuppliedChunk]] = {}
    ret_meta_by_qid: dict[str, dict[str, object]] = {}
    ks = str(top_k)

    with per_question_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["question_id"])
            ranked_ids = list(row.get("ranked_chunk_ids", []))[:top_k]
            supplied: list[SuppliedChunk] = []
            for rank, cid in enumerate(ranked_ids, start=1):
                c_raw = chunks_by_id.get(cid)
                if c_raw is None:
                    raise KeyError(f"Chunk ID {cid} missing from chunk artifacts.")
                supplied.append(
                    SuppliedChunk(
                        chunk_id=cid,
                        paper_id=str(c_raw["paper_id"]),
                        rank=rank,
                        text=str(c_raw["text"]),
                        token_count=int(c_raw["token_count"]),
                        source_paragraph_ids=list(c_raw["source_paragraph_ids"]),
                        source_spans=list(c_raw.get("source_spans", [])),
                    )
                )
            chunks_by_qid[qid] = supplied
            mk = row.get("metrics_by_k", {}).get(ks, {})
            ret_meta_by_qid[qid] = {
                "retrieval_latency_ms": float(row.get("latency_ms", 0.0)),
                "recall_at_k": mk.get("recall_at_k"),
                "mrr_at_k": mk.get("mrr_at_k"),
                "coverage_weighted_recall_at_k": mk.get("coverage_weighted_recall_at_k"),
                "retrieval_metric_defined": bool(mk.get("defined", False)),
            }
    return chunks_by_qid, ret_meta_by_qid


def estimate_pilot_budget(
    questions: Sequence[QuestionInput],
    chunks_by_qid: dict[str, list[SuppliedChunk]],
    gen_config: GenerationConfig,
    ref_tokenizer: TokenCounter,
) -> dict[str, object]:
    """Estimate exact request count and reference token budget BEFORE calling any API."""
    packed_map: dict[str, PackedContext] = {}
    dropped_count = 0
    for q in questions:
        gen_input = GenerationInput(
            question_id=q.question_id,
            paper_id=q.paper_id,
            question_text=q.question_text,
            retrieved_chunks=chunks_by_qid.get(q.question_id, []),
        )
        packed = pack_context_for_generation(gen_input, gen_config, ref_tokenizer)
        packed_map[q.question_id] = packed
        if packed.truncated_or_dropped_chunks:
            dropped_count += 1

    input_toks = [p.reference_prompt_tokens for p in packed_map.values()]
    total_in = sum(input_toks)
    max_out = len(questions) * gen_config.max_output_tokens
    return {
        "question_count": len(questions),
        "estimated_requests_no_retry": len(questions),
        "max_approved_requests_budget": gen_config.max_total_requests_budget,
        "reference_tokenizer": ref_tokenizer.identifier,
        "estimated_input_tokens_total": total_in,
        "estimated_input_tokens_mean": round(statistics.fmean(input_toks), 1)
        if input_toks
        else 0.0,
        "estimated_input_tokens_max": max(input_toks) if input_toks else 0,
        "max_possible_output_tokens_total": max_out,
        "questions_with_dropped_tail_chunks": dropped_count,
        "configured_rpm": gen_config.requests_per_minute,
        "configured_rpd": gen_config.requests_per_day,
        "configured_model": gen_config.model,
    }


def evaluate_pilot_results(
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    results_by_qid: dict[str, GenerationResult],
    ret_meta_by_qid: dict[str, dict[str, object]],
    paragraph_lengths: dict[str, int],
    chunks_by_id: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Evaluate genuine generated answers using Phase 1 EM/F1 + abstention/citation/gap stats."""
    em_vals: list[float] = []
    f1_vals: list[float] = []
    by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"em": [], "f1": []})

    success_count = 0
    failed_count = 0
    quota_stopped_count = 0
    skipped_budget_count = 0
    cache_hits = 0

    ans_total = 0
    ans_abstained = 0
    unans_total = 0
    unans_abstained = 0

    cit_eval_total = 0
    cit_all_valid = 0
    cit_invalid_any = 0
    cit_missing_when_answered = 0
    abst_inconsistent = 0

    cit_non_abst_total = 0
    cit_non_abst_valid = 0
    cit_non_abst_complete = 0
    cit_abst_total = 0
    cit_abst_valid = 0

    orig_api_latencies: list[float] = []
    cache_lookup_latencies: list[float] = []
    ret_latencies: list[float] = []
    complete_live_latencies: list[float] = []
    complete_cached_latencies: list[float] = []
    hist_in_tok_total = 0
    hist_out_tok_total = 0
    hist_tot_tok_total = 0
    live_in_tok_total = 0
    live_out_tok_total = 0
    live_tot_tok_total = 0
    thoughts_tok_total: int | None = 0
    thoughts_tok_reported_count = 0
    live_attempts_total = 0
    historical_attempts_total = 0

    gap_counts: Counter[str] = Counter()
    per_question_rows: list[dict[str, object]] = []

    for q in questions:
        gold = gold_by_qid[q.question_id]
        res = results_by_qid[q.question_id]
        rmeta = ret_meta_by_qid.get(q.question_id, {})

        hist_att = res.historical_attempts_used or (
            res.attempts_used if not res.cache_hit else res.attempts_used
        )
        live_att = 0 if res.cache_hit else (res.live_attempts_in_run or res.attempts_used)
        live_attempts_total += live_att
        historical_attempts_total += hist_att
        if res.cache_hit:
            cache_hits += 1

        orig_api_ms = (
            res.original_api_latency_ms
            if res.original_api_latency_ms is not None
            else res.api_latency_ms
        )
        comp_live_ms = (
            res.complete_live_latency_ms
            if res.complete_live_latency_ms is not None
            else (
                round(orig_api_ms + res.retrieval_latency_ms, 2)
                if (
                    not res.cache_hit
                    and orig_api_ms is not None
                    and res.retrieval_latency_ms is not None
                )
                else (orig_api_ms if not res.cache_hit else None)
            )
        )
        comp_cached_ms = (
            res.complete_cached_latency_ms
            if res.complete_cached_latency_ms is not None
            else (
                round(res.cache_lookup_latency_ms + res.retrieval_latency_ms, 3)
                if (
                    res.cache_hit
                    and res.cache_lookup_latency_ms is not None
                    and res.retrieval_latency_ms is not None
                )
                else (res.cache_lookup_latency_ms if res.cache_hit else None)
            )
        )

        row: dict[str, object] = {
            "cache_key": res.cache_key,
            "question_id": q.question_id,
            "paper_id": q.paper_id,
            "primary_answer_type": gold.primary_answer_type,
            "is_unanswerable": gold.is_unanswerable,
            "is_primary_eval_eligible": gold.is_primary_eval_eligible,
            "status": res.status,
            "cache_hit": res.cache_hit,
            "attempts_used": live_att,
            "live_attempts_in_run": live_att,
            "historical_attempts_used": hist_att,
            "context_content_hash": res.context_content_hash,
            "retrieval_recall_at_5": rmeta.get("recall_at_k"),
            "retrieval_mrr_at_5": rmeta.get("mrr_at_k"),
            "retrieval_cov_weighted_at_5": rmeta.get("coverage_weighted_recall_at_k"),
            "included_chunk_ids": res.included_chunk_ids,
            "excluded_chunk_ids": res.excluded_chunk_ids,
            "reference_prompt_tokens": res.reference_prompt_tokens,
            "provider_usage": res.provider_usage.model_dump(),
            "original_api_latency_ms": orig_api_ms,
            "api_latency_ms": orig_api_ms,
            "cache_lookup_latency_ms": res.cache_lookup_latency_ms,
            "retrieval_latency_ms": res.retrieval_latency_ms,
            "complete_live_latency_ms": comp_live_ms,
            "complete_cached_latency_ms": comp_cached_ms,
            "total_latency_ms": comp_cached_ms if res.cache_hit else comp_live_ms,
            "reference_answers": [a.reference_strings for a in gold.annotations],
            "error_type": res.error_type,
            "error_message": res.error_message,
        }

        if res.status == "success" and res.structured_answer is not None:
            success_count += 1
            if orig_api_ms is not None:
                orig_api_latencies.append(orig_api_ms)
            if res.cache_lookup_latency_ms is not None:
                cache_lookup_latencies.append(res.cache_lookup_latency_ms)
            if res.retrieval_latency_ms is not None:
                ret_latencies.append(res.retrieval_latency_ms)
            if comp_live_ms is not None:
                complete_live_latencies.append(comp_live_ms)
            if comp_cached_ms is not None:
                complete_cached_latencies.append(comp_cached_ms)

            hist_in_tok_total += res.provider_usage.input_tokens or 0
            hist_out_tok_total += res.provider_usage.output_tokens or 0
            hist_tot_tok_total += res.provider_usage.total_tokens or 0
            if not res.cache_hit:
                live_in_tok_total += res.provider_usage.input_tokens or 0
                live_out_tok_total += res.provider_usage.output_tokens or 0
                live_tot_tok_total += res.provider_usage.total_tokens or 0
            if res.provider_usage.thoughts_tokens is not None:
                thoughts_tok_reported_count += 1
                thoughts_tok_total = (thoughts_tok_total or 0) + res.provider_usage.thoughts_tokens

            sa = res.structured_answer
            cv = res.citation_validation
            row["generated_answer"] = sa.answer
            row["abstained"] = sa.abstained
            row["cited_chunk_ids"] = sa.cited_chunk_ids
            row["citation_validation"] = cv.model_dump() if cv else None

            if gold.is_unanswerable:
                unans_total += 1
                if sa.abstained:
                    unans_abstained += 1
            else:
                ans_total += 1
                if sa.abstained:
                    ans_abstained += 1

            if cv is not None:
                cit_eval_total += 1
                if cv.all_citations_valid:
                    cit_all_valid += 1
                if cv.invalid_cited_chunk_ids:
                    cit_invalid_any += 1
                if cv.missing_citations_when_answered:
                    cit_missing_when_answered += 1
                if not cv.abstention_consistent:
                    abst_inconsistent += 1
                if sa.abstained:
                    cit_abst_total += 1
                    if cv.all_citations_valid:
                        cit_abst_valid += 1
                else:
                    cit_non_abst_total += 1
                    if cv.all_citations_valid:
                        cit_non_abst_valid += 1
                    if (
                        cv.all_citations_valid
                        and not cv.missing_citations_when_answered
                        and len(cv.valid_cited_chunk_ids) >= 1
                    ):
                        cit_non_abst_complete += 1

            # Evaluate actual lexical EM & Token F1 against human annotations
            ann_groups = [a.reference_strings for a in gold.annotations]
            metrics = evaluate_answer_against_annotations(
                prediction="" if sa.abstained else sa.answer,
                annotation_reference_groups=ann_groups,
                is_unanswerable=gold.is_unanswerable,
            )
            em_res = metrics["exact_match"]
            f1_res = metrics["token_f1"]
            row["exact_match"] = em_res.value
            row["token_f1"] = f1_res.value
            row["answer_metric_defined"] = em_res.defined

            if em_res.defined and em_res.value is not None and f1_res.value is not None:
                em_vals.append(em_res.value)
                f1_vals.append(f1_res.value)
                by_type[gold.primary_answer_type]["em"].append(em_res.value)
                by_type[gold.primary_answer_type]["f1"].append(f1_res.value)

            # Check gold paragraph coverage specifically in INCLUDED (supplied) chunks
            supplied_cov = _supplied_evidence_coverage(
                res.included_chunk_ids, gold.gold_paragraph_ids, chunks_by_id, paragraph_lengths
            )
            row["supplied_context_gold_coverage"] = supplied_cov

            # Exploratory retrieval-to-answer gap bucket (NOT faithfulness!)
            r_val = rmeta.get("recall_at_k")
            if gold.is_unanswerable:
                bucket = (
                    "unanswerable_abstained_correctly" if sa.abstained else "unanswerable_answered"
                )
            elif sa.abstained:
                bucket = (
                    "retrieved_but_abstained"
                    if (r_val is not None and r_val >= 0.5)
                    else "missed_and_abstained"
                )
            elif r_val is not None and f1_res.value is not None:
                ev_hit = r_val >= 0.5
                ans_ok = f1_res.value >= 0.5
                if ev_hit and ans_ok:
                    bucket = "evidence_retrieved_answer_match_f1_ge_0.5"
                elif ev_hit and not ans_ok:
                    bucket = "evidence_retrieved_answer_mismatch_f1_lt_0.5"
                elif not ev_hit and ans_ok:
                    bucket = "evidence_incomplete_answer_match_f1_ge_0.5"
                else:
                    bucket = "evidence_incomplete_answer_mismatch_f1_lt_0.5"
            else:
                bucket = "other_undefined"
            row["gap_bucket"] = bucket
            gap_counts[bucket] += 1
        else:
            if res.status == "failed":
                failed_count += 1
            elif res.status == "quota_stopped":
                quota_stopped_count += 1
            elif res.status == "skipped_budget":
                skipped_budget_count += 1
            row["generated_answer"] = None
            row["exact_match"] = None
            row["token_f1"] = None
            row["gap_bucket"] = f"request_{res.status}"
            gap_counts[f"request_{res.status}"] += 1

        per_question_rows.append(row)

    type_breakdown = {
        t: {
            "count": len(vals["em"]),
            "exact_match": round(statistics.fmean(vals["em"]), 4) if vals["em"] else None,
            "token_f1": round(statistics.fmean(vals["f1"]), 4) if vals["f1"] else None,
        }
        for t, vals in sorted(by_type.items())
    }

    n_total = len(questions)
    summary = {
        "total_questions": n_total,
        "generation_counts": {
            "success": success_count,
            "failed": failed_count,
            "quota_stopped": quota_stopped_count,
            "skipped_budget": skipped_budget_count,
            "cache_hits": cache_hits,
            "live_api_attempts_in_run": live_attempts_total,
            "historical_api_attempts_for_responses": historical_attempts_total,
            "total_api_attempts_in_run": live_attempts_total,
        },
        "generation_success_rate": round(success_count / n_total, 4) if n_total else None,
        "generation_failure_rate": round(failed_count / n_total, 4) if n_total else None,
        "answer_metrics_defined_denominator": len(em_vals),
        "exact_match": round(statistics.fmean(em_vals), 4) if em_vals else None,
        "token_f1": round(statistics.fmean(f1_vals), 4) if f1_vals else None,
        "by_answer_type": type_breakdown,
        "abstention": {
            "answerable_denominator": ans_total,
            "answerable_abstained_count": ans_abstained,
            "answerable_abstention_rate": (
                round(ans_abstained / ans_total, 4) if ans_total else None
            ),
            "unanswerable_denominator": unans_total,
            "unanswerable_abstained_count": unans_abstained,
            "unanswerable_abstention_rate": (
                round(unans_abstained / unans_total, 4) if unans_total else None
            ),
        },
        "citations": {
            "denominator": cit_eval_total,
            "all_citations_valid_count": cit_all_valid,
            "citation_validity_rate": (
                round(cit_all_valid / cit_eval_total, 4) if cit_eval_total else None
            ),
            "non_abstained_denominator": cit_non_abst_total,
            "non_abstained_all_valid_count": cit_non_abst_valid,
            "non_abstained_citation_validity_rate": (
                round(cit_non_abst_valid / cit_non_abst_total, 4)
                if cit_non_abst_total
                else None
            ),
            "non_abstained_citation_complete_count": cit_non_abst_complete,
            "non_abstained_citation_completeness_rate": (
                round(cit_non_abst_complete / cit_non_abst_total, 4)
                if cit_non_abst_total
                else None
            ),
            "abstained_denominator": cit_abst_total,
            "abstained_all_valid_count": cit_abst_valid,
            "abstained_citation_validity_rate": (
                round(cit_abst_valid / cit_abst_total, 4) if cit_abst_total else None
            ),
            "responses_with_invalid_chunk_id": cit_invalid_any,
            "missing_citations_when_answered": cit_missing_when_answered,
            "abstention_inconsistent_count": abst_inconsistent,
        },
        "token_usage_provider_reported": {
            "input_tokens": hist_in_tok_total,
            "output_tokens": hist_out_tok_total,
            "thoughts_tokens": thoughts_tok_total if thoughts_tok_reported_count > 0 else None,
            "thoughts_tokens_reported_for_count": thoughts_tok_reported_count,
            "total_tokens": hist_tot_tok_total,
            "live_input_tokens_in_run": live_in_tok_total,
            "live_output_tokens_in_run": live_out_tok_total,
            "live_total_tokens_in_run": live_tot_tok_total,
            "historical_input_tokens_for_responses": hist_in_tok_total,
            "historical_output_tokens_for_responses": hist_out_tok_total,
            "historical_total_tokens_for_responses": hist_tot_tok_total,
            "input_plus_output_equals_total": (
                (hist_in_tok_total + hist_out_tok_total) == hist_tot_tok_total
            ),
            "notes": (
                "Cached responses contribute 0 to live_*_tokens_in_run; historical_* totals "
                "reflect original provider usage across all included responses."
            ),
        },
        "latency_ms": {
            "original_api_mean": (
                round(statistics.fmean(orig_api_latencies), 2) if orig_api_latencies else None
            ),
            "original_api_median": (
                round(statistics.median(orig_api_latencies), 2) if orig_api_latencies else None
            ),
            "original_api_max": round(max(orig_api_latencies), 2) if orig_api_latencies else None,
            "cache_lookup_mean": (
                round(statistics.fmean(cache_lookup_latencies), 3)
                if cache_lookup_latencies
                else None
            ),
            "retrieval_search_only_mean": (
                round(statistics.fmean(ret_latencies), 4) if ret_latencies else None
            ),
            "complete_live_request_mean": (
                round(statistics.fmean(complete_live_latencies), 2)
                if complete_live_latencies
                else None
            ),
            "complete_live_request_count": len(complete_live_latencies),
            "complete_cached_request_mean": (
                round(statistics.fmean(complete_cached_latencies), 3)
                if complete_cached_latencies
                else None
            ),
            "complete_cached_request_count": len(complete_cached_latencies),
            "retrieval_latency_caveat": (
                "Phase 4 retrieval_latency_ms reflects FAISS search-only / batch-amortized "
                "query embedding timing, NOT standalone single-request live query embedding "
                "plus search latency."
            ),
        },
        "gap_buckets_exploratory": dict(sorted(gap_counts.items())),
        "notes": [
            "Exploratory development pilot only (not final frozen_eval results).",
            "EM and Token F1 measure lexical reference agreement, NOT faithfulness.",
            "Valid citations do NOT prove faithfulness (evaluated independently in Phase 6).",
            "Cache replays report live_api_attempts_in_run=0 separately from historical attempts.",
        ],
    }
    return {"summary": summary, "per_question": per_question_rows}


def _supplied_evidence_coverage(
    included_chunk_ids: Sequence[str],
    gold_paragraph_ids: Sequence[str],
    chunks_by_id: dict[str, dict[str, object]],
    paragraph_lengths: dict[str, int],
) -> float | None:
    gold_set = {pid for pid in gold_paragraph_ids if pid}
    if not gold_set:
        return None
    intervals: dict[str, list[tuple[int, int]]] = {pid: [] for pid in gold_set}
    for cid in included_chunk_ids:
        c_raw = chunks_by_id.get(cid)
        if not c_raw:
            continue
        for sp in c_raw.get("source_spans", []):  # type: ignore[union-attr]
            pid = sp["paragraph_id"]
            if pid in intervals:
                intervals[pid].append((int(sp["para_char_start"]), int(sp["para_char_end"])))
    ratios: list[float] = []
    for pid in sorted(gold_set):
        length = paragraph_lengths.get(pid, 0)
        if length <= 0:
            ratios.append(0.0)
            continue
        merged: list[tuple[int, int]] = []
        for s, e in sorted(intervals[pid]):
            sc, ec = max(0, min(s, length)), max(0, min(e, length))
            if not merged or sc > merged[-1][1]:
                merged.append((sc, ec))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], ec))
        ratios.append(sum(e - s for s, e in merged) / length)
    return round(sum(ratios) / len(ratios), 4)


def run_dev_pilot(
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    chunks_by_qid: dict[str, list[SuppliedChunk]],
    ret_meta_by_qid: dict[str, dict[str, object]],
    chunks_by_id: dict[str, dict[str, object]],
    paragraph_lengths: dict[str, int],
    gen_service: GenerationService,
    ref_tokenizer: TokenCounter,
    output_dir: Path,
    use_cache: bool = True,
) -> dict[str, object]:
    """Execute the resumable sequential dev generation pilot strictly within request budget."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results_by_qid: dict[str, GenerationResult] = {}
    attempts_spent = 0
    budget = gen_service.config.max_total_requests_budget

    for q in questions:
        gen_input = GenerationInput(
            question_id=q.question_id,
            paper_id=q.paper_id,
            question_text=q.question_text,
            retrieved_chunks=chunks_by_qid.get(q.question_id, []),
        )
        packed = pack_context_for_generation(gen_input, gen_service.config, ref_tokenizer)
        ret_ms = float(ret_meta_by_qid.get(q.question_id, {}).get("retrieval_latency_ms", 0.0))
        remaining = max(0, budget - attempts_spent)
        res = gen_service.generate(
            question_id=q.question_id,
            paper_id=q.paper_id,
            question_text=q.question_text,
            packed=packed,
            retrieval_latency_ms=ret_ms,
            use_cache=use_cache,
            remaining_run_budget=remaining,
        )
        attempts_spent += res.attempts_used
        results_by_qid[q.question_id] = res

    evaluated = evaluate_pilot_results(
        questions=questions,
        gold_by_qid=gold_by_qid,
        results_by_qid=results_by_qid,
        ret_meta_by_qid=ret_meta_by_qid,
        paragraph_lengths=paragraph_lengths,
        chunks_by_id=chunks_by_id,
    )

    per_q_path = output_dir / "pilot_per_question.jsonl"
    with per_q_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in evaluated["per_question"]:  # type: ignore[union-attr]
            handle.write(canonical_json(row) + "\n")

    report = {
        "phase": "phase5_gemini_dev_pilot",
        "split": "dev",
        "configured_model": gen_service.config.model,
        "provider": gen_service.config.provider,
        "prompt_version": gen_service.config.prompt_version,
        "prompt_hash": gen_service.prompt_hash,
        "response_schema_version": gen_service.config.response_schema_version,
        "generation_version": gen_service.config.generation_version,
        "packing_policy": gen_service.config.packing_policy,
        "max_input_context_tokens": gen_service.config.max_input_context_tokens,
        "max_output_tokens": gen_service.config.max_output_tokens,
        "selected_question_ids": [q.question_id for q in questions],
        "summary": evaluated["summary"],
        "per_question_file": str(per_q_path),
        "per_question_sha256": sha256_file(per_q_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    summary_path = output_dir / "pilot_summary.json"
    summary_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report
