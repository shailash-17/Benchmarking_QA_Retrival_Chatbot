"""Controlled Top-K retrieval-to-answer experiment (G3: K=5 vs. K=8 vs. K=10).

Strict controls:
- Keeps question set, paper IDs, corpus, benchmark revision, chunking v1.1.0, MiniLM model,
  dense FAISS retrieval, `qa_grounded_v1` prompt, generator/judge models,
  `max_input_context_tokens`, and `drop_tail_chunks` packing policy locked identically.
- Distinguishes raw retrieval `Recall@K` from actual **supplied-context recall** (after packing).
- Identifies identical effective contexts so valid cached generation/judge responses can be reused
  honestly without redundant API calls.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import canonical_json
from benchqa.evaluation.metrics import RetrievedItem, evidence_recall_at_k, mean_reciprocal_rank
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.pilot import _supplied_evidence_coverage
from benchqa.generation.schemas import (
    GenerationConfig,
    GenerationInput,
    GenerationResult,
    SuppliedChunk,
)
from benchqa.schemas import GoldReference, QuestionInput


def _build_supplied_chunks(
    ranked_ids: Sequence[str],
    chunks_by_id: dict[str, dict[str, object]],
    expected_paper_id: str,
) -> list[SuppliedChunk]:
    out: list[SuppliedChunk] = []
    for rank, cid in enumerate(ranked_ids, start=1):
        c_raw = chunks_by_id.get(cid)
        if c_raw is None:
            raise KeyError(f"Chunk ID '{cid}' missing from chunk artifacts.")
        if str(c_raw["paper_id"]) != expected_paper_id:
            raise ValueError(
                f"Cross-paper retrieval detected: chunk {cid} belongs to {c_raw['paper_id']}, "
                f"expected {expected_paper_id}."
            )
        out.append(
            SuppliedChunk(
                chunk_id=cid,
                paper_id=str(c_raw["paper_id"]),
                rank=rank,
                text=str(c_raw["text"]),
                token_count=int(c_raw["token_count"]),
                source_paragraph_ids=list(c_raw["source_paragraph_ids"]),  # type: ignore[arg-type]
                source_spans=list(c_raw.get("source_spans", [])),  # type: ignore[arg-type]
            )
        )
    return out


def verify_prefix_ordering(
    ranked_k5: Sequence[str], ranked_k8: Sequence[str], ranked_k10: Sequence[str]
) -> bool:
    """Confirm deterministic exact-search prefix nesting: K5 == K8[:5] and K8 == K10[:8]."""
    return list(ranked_k5) == list(ranked_k8[: len(ranked_k5)]) and list(ranked_k8) == list(
        ranked_k10[: len(ranked_k8)]
    )


def run_g3_preflight(
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    retrieval_jsonl_path: Path,
    chunks_by_id: dict[str, dict[str, object]],
    paragraph_lengths: dict[str, int],
    gen_config: GenerationConfig,
    ref_tokenizer: TokenCounter,
    g0_cached_by_qid: dict[str, GenerationResult],
    output_dir: Path,
    top_k_values: Sequence[int] = (5, 8, 10),
) -> dict[str, object]:
    """Run zero-API retrieval-only preflight for G0 (K=5), G3-K8, and G3-K10."""
    ret_rows: dict[str, dict[str, object]] = {}
    with retrieval_jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                ret_rows[str(r["question_id"])] = r

    per_k_records: dict[int, list[dict[str, object]]] = {k: [] for k in top_k_values}
    prefix_errors: list[str] = []
    g0_mismatch_errors: list[str] = []
    context_hashes_by_k: dict[int, dict[str, str]] = {k: {} for k in top_k_values}
    packing_excluded_gold_events: list[dict[str, object]] = []
    new_gold_at_k8: list[str] = []
    new_gold_at_k10_vs_k8: list[str] = []

    for q in sorted(questions, key=lambda x: x.question_id):
        rrow = ret_rows[q.question_id]
        ranked_all = list(rrow["ranked_chunk_ids"])
        scores_all = list(rrow["ranked_scores"])
        gold = gold_by_qid[q.question_id]
        gold_set = set(gold.gold_paragraph_ids)

        if not verify_prefix_ordering(ranked_all[:5], ranked_all[:8], ranked_all[:10]):
            prefix_errors.append(q.question_id)

        raw_rec_by_k: dict[int, float | None] = {}
        sup_rec_by_k: dict[int, float | None] = {}
        for k in top_k_values:
            rk_ids = ranked_all[:k]
            rk_scores = scores_all[:k]
            chunks = _build_supplied_chunks(rk_ids, chunks_by_id, q.paper_id)
            gen_input = GenerationInput(
                question_id=q.question_id,
                paper_id=q.paper_id,
                question_text=q.question_text,
                retrieved_chunks=chunks,
            )
            packed = pack_context_for_generation(gen_input, gen_config, ref_tokenizer)
            context_hashes_by_k[k][q.question_id] = packed.context_content_hash

            if k == 5:
                g0_res = g0_cached_by_qid[q.question_id]
                if (
                    packed.context_content_hash != g0_res.context_content_hash
                    or packed.included_chunk_ids != g0_res.included_chunk_ids
                    or packed.excluded_chunk_ids != g0_res.excluded_chunk_ids
                ):
                    g0_mismatch_errors.append(q.question_id)

            ret_items = [
                RetrievedItem(
                    chunk_id=c.chunk_id,
                    rank=c.rank,
                    score=float(rk_scores[i]),
                    paragraph_ids=tuple(c.source_paragraph_ids),
                    paper_id=c.paper_id,
                )
                for i, c in enumerate(chunks)
            ]
            sup_items = [it for it in ret_items if it.chunk_id in set(packed.included_chunk_ids)]
            exc_items = [it for it in ret_items if it.chunk_id in set(packed.excluded_chunk_ids)]

            r_rec = evidence_recall_at_k(ret_items, gold_set, k=k)
            r_mrr = mean_reciprocal_rank(ret_items, gold_set, k=k)
            s_rec = evidence_recall_at_k(sup_items, gold_set, k=len(sup_items))
            sup_cov = _supplied_evidence_coverage(
                packed.included_chunk_ids, gold.gold_paragraph_ids, chunks_by_id, paragraph_lengths
            )
            raw_rec_by_k[k] = r_rec.value if r_rec.defined else None
            sup_rec_by_k[k] = s_rec.value if s_rec.defined else None

            if (
                gold_set
                and r_rec.defined
                and s_rec.defined
                and (r_rec.value or 0) > (s_rec.value or 0)
            ):
                exc_gold_chunks = [
                    it.chunk_id for it in exc_items if set(it.paragraph_ids) & gold_set
                ]
                packing_excluded_gold_events.append(
                    {
                        "question_id": q.question_id,
                        "k": k,
                        "raw_recall": round(r_rec.value or 0.0, 4),
                        "supplied_recall": round(s_rec.value or 0.0, 4),
                        "excluded_gold_chunk_ids": exc_gold_chunks,
                    }
                )

            per_k_records[k].append(
                {
                    "question_id": q.question_id,
                    "paper_id": q.paper_id,
                    "primary_answer_type": gold.primary_answer_type,
                    "is_unanswerable": gold.is_unanswerable,
                    "retrieved_count": len(chunks),
                    "supplied_count": len(packed.included_chunk_ids),
                    "excluded_count": len(packed.excluded_chunk_ids),
                    "context_tokens": packed.reference_prompt_tokens,
                    "evidence_tokens": packed.reference_evidence_tokens,
                    "raw_recall_at_k": r_rec.value if r_rec.defined else None,
                    "raw_mrr_at_k": r_mrr.value if r_mrr.defined else None,
                    "supplied_context_recall": s_rec.value if s_rec.defined else None,
                    "supplied_evidence_coverage": sup_cov,
                    "context_content_hash": packed.context_content_hash,
                    "included_chunk_ids": packed.included_chunk_ids,
                    "excluded_chunk_ids": packed.excluded_chunk_ids,
                    "same_context_as_k5": (
                        packed.context_content_hash == context_hashes_by_k[5][q.question_id]
                    ),
                }
            )

        r5, r8, r10 = raw_rec_by_k.get(5), raw_rec_by_k.get(8), raw_rec_by_k.get(10)
        if r5 is not None and r8 is not None and r8 > r5 + 1e-9:
            new_gold_at_k8.append(q.question_id)
        if r8 is not None and r10 is not None and r10 > r8 + 1e-9:
            new_gold_at_k10_vs_k8.append(q.question_id)

    def _mean(vals: list[float | int | None]) -> float | None:
        clean = [float(v) for v in vals if v is not None]
        return round(statistics.fmean(clean), 4) if clean else None

    k_summaries: dict[str, dict[str, object]] = {}
    for k in top_k_values:
        recs = per_k_records[k]
        same_as_k5 = sum(1 for r in recs if r["same_context_as_k5"])
        est_new_in_toks = sum(int(r["context_tokens"]) for r in recs if not r["same_context_as_k5"])
        same_as_prev_k8 = 0
        if k == 10:
            same_as_prev_k8 = sum(
                1
                for r in recs
                if r["context_content_hash"] == context_hashes_by_k[8][str(r["question_id"])]
            )
        k_summaries[f"K{k}"] = {
            "question_count": len(recs),
            "defined_gold_recall_denominator": sum(
                1 for r in recs if r["raw_recall_at_k"] is not None
            ),
            "raw_recall_mean": _mean([r["raw_recall_at_k"] for r in recs]),  # type: ignore[arg-type]
            "raw_mrr_mean": _mean([r["raw_mrr_at_k"] for r in recs]),  # type: ignore[arg-type]
            "supplied_context_recall_mean": _mean(
                [r["supplied_context_recall"] for r in recs]  # type: ignore[arg-type]
            ),
            "supplied_evidence_coverage_mean": _mean(
                [r["supplied_evidence_coverage"] for r in recs]  # type: ignore[arg-type]
            ),
            "mean_retrieved_chunks": _mean([r["retrieved_count"] for r in recs]),  # type: ignore[arg-type]
            "mean_supplied_chunks": _mean([r["supplied_count"] for r in recs]),  # type: ignore[arg-type]
            "mean_excluded_chunks": _mean([r["excluded_count"] for r in recs]),  # type: ignore[arg-type]
            "questions_with_excluded_chunks": sum(
                1 for r in recs if int(r["excluded_count"]) > 0
            ),
            "mean_context_tokens": _mean([r["context_tokens"] for r in recs]),  # type: ignore[arg-type]
            "max_context_tokens": max(int(r["context_tokens"]) for r in recs),
            "identical_context_to_k5_count": same_as_k5,
            "identical_context_to_k8_count": same_as_prev_k8 if k == 10 else None,
            "new_live_gemini_calls_needed_vs_k5": len(recs) - same_as_k5,
            "new_live_gemini_calls_needed_incremental": (
                len(recs) - same_as_prev_k8 if k == 10 else len(recs) - same_as_k5
            ),
            "estimated_new_input_tokens_vs_k5": est_new_in_toks,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    for k in top_k_values:
        pq_path = output_dir / f"preflight_k{k}_per_question.jsonl"
        with pq_path.open("w", encoding="utf-8", newline="\n") as handle:
            for r in per_k_records[k]:
                handle.write(canonical_json(r) + "\n")

    k8_new = int(k_summaries["K8"]["new_live_gemini_calls_needed_vs_k5"])  # type: ignore[arg-type]
    k10_inc = int(k_summaries["K10"]["new_live_gemini_calls_needed_incremental"])  # type: ignore[arg-type]
    report: dict[str, object] = {
        "experiment": "G3_topk_retrieval_only_preflight",
        "split": "dev",
        "prompt_version": gen_config.prompt_version,
        "max_input_context_tokens": gen_config.max_input_context_tokens,
        "packing_policy": gen_config.packing_policy,
        "g0_k5_exact_reproduction": len(g0_mismatch_errors) == 0,
        "g0_mismatch_qids": g0_mismatch_errors,
        "prefix_ordering_valid": len(prefix_errors) == 0,
        "prefix_error_qids": prefix_errors,
        "by_k": k_summaries,
        "gold_newly_retrieved_at_k8_vs_k5": new_gold_at_k8,
        "gold_newly_retrieved_at_k10_vs_k8": new_gold_at_k10_vs_k8,
        "gold_excluded_by_packing_events": packing_excluded_gold_events,
        "unique_new_effective_contexts_total": k8_new + k10_inc,
        "estimated_max_live_gemini_calls_with_reuse": k8_new + k10_inc,
        "estimated_max_live_groq_calls_with_reuse": k8_new + k10_inc,
        "change_reasons_summary": dict(
            Counter(
                [
                    f"K8_same_as_K5:{k_summaries['K8']['identical_context_to_k5_count']}",
                    f"K10_same_as_K8:{k_summaries['K10']['identical_context_to_k8_count']}",
                    f"K10_same_as_K5:{k_summaries['K10']['identical_context_to_k5_count']}",
                ]
            )
        ),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (output_dir / "g3_preflight_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def compare_g0_g3k8_g3k10(
    arms: dict[str, dict[str, Path]],
    preflight_dir: Path,
    output_dir: Path,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute paired 3-way comparison and gap analysis across G0 (K5), G3-K8, and G3-K10.

    `arms` maps arm label (e.g., `"G0_K5"`, `"G3_K8"`, `"G3_K10"`) to:
    `{"gen_summary": Path, "gen_jsonl": Path, "judge_summary": Path, "judge_jsonl": Path}`.
    """
    from benchqa.experiments.g1_comparison import paper_level_paired_bootstrap

    gen_sum: dict[str, dict[str, object]] = {}
    gen_rows: dict[str, dict[str, dict[str, object]]] = {}
    jdg_sum: dict[str, dict[str, object]] = {}
    jdg_rows: dict[str, dict[str, dict[str, object]]] = {}
    for label, paths in arms.items():
        gen_sum[label] = json.loads(paths["gen_summary"].read_text(encoding="utf-8"))
        jdg_sum[label] = json.loads(paths["judge_summary"].read_text(encoding="utf-8"))
        gen_rows[label] = {
            str(json.loads(ln)["question_id"]): json.loads(ln)
            for ln in paths["gen_jsonl"].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        jdg_rows[label] = {
            str(json.loads(ln)["question_id"]): json.loads(ln)
            for ln in paths["judge_jsonl"].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    k_map = {"G0_K5": 5, "G3_K8": 8, "G3_K10": 10}
    pre_rows: dict[str, dict[str, dict[str, object]]] = {}
    for label, k in k_map.items():
        pfile = preflight_dir / f"preflight_k{k}_per_question.jsonl"
        if pfile.is_file():
            pre_rows[label] = {
                str(json.loads(ln)["question_id"]): json.loads(ln)
                for ln in pfile.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            }

    labels = list(arms.keys())
    common_qids = sorted(set.intersection(*(set(gen_rows[lb].keys()) for lb in labels)))

    arm_metrics: dict[str, dict[str, object]] = {}
    for lb in labels:
        gs = gen_sum[lb]["summary"]  # type: ignore[index]
        js = jdg_sum[lb]["summary"]  # type: ignore[index]
        vd = js["verdict_distribution"]  # type: ignore[index]
        sup_all = int(vd["supported"])
        unsup_all = int(vd["unsupported"])
        sup_ans = sum(
            1
            for qid in common_qids
            if not gen_rows[lb][qid].get("is_unanswerable")
            and ((jdg_rows[lb][qid].get("structured_judgment") or {}).get("verdict") == "supported")
        )
        ans_n = sum(1 for qid in common_qids if not gen_rows[lb][qid].get("is_unanswerable"))
        arm_metrics[lb] = {
            "exact_match": gs["exact_match"],  # type: ignore[index]
            "token_f1": gs["token_f1"],  # type: ignore[index]
            "by_answer_type": gs["by_answer_type"],  # type: ignore[index]
            "abstention": gs["abstention"],  # type: ignore[index]
            "citations": gs["citations"],  # type: ignore[index]
            "judge_verdicts": vd,
            "judge_faithfulness_non_abstained": js["faithfulness_non_abstained"],  # type: ignore[index]
            "abstention_appropriateness": js["abstention_appropriateness"],  # type: ignore[index]
            "supported_coverage_all": round(sup_all / len(common_qids), 4),
            "supported_count_all": sup_all,
            "unsupported_coverage_all": round(unsup_all / len(common_qids), 4),
            "unsupported_count_all": unsup_all,
            "supported_answerable_count": sup_ans,
            "supported_answerable_rate": round(sup_ans / ans_n, 4) if ans_n else None,
            "generation_counts": gs["generation_counts"],  # type: ignore[index]
            "generation_tokens": gs["token_usage_provider_reported"],  # type: ignore[index]
            "generation_latency_ms": gs["latency_ms"],  # type: ignore[index]
            "judge_counts": js["judge_counts"],  # type: ignore[index]
            "judge_tokens": js["token_usage_provider_reported"],  # type: ignore[index]
            "judge_latency_ms": js["latency_ms"],  # type: ignore[index]
        }

    # Paired bootstrap diffs vs. G0_K5
    paired_vs_g0: dict[str, dict[str, object]] = {}
    if "G0_K5" in arms:
        for lb in labels:
            if lb == "G0_K5":
                continue
            em_pids, em_d, f1_pids, f1_d = [], [], [], []
            f1_cnt: Counter[str] = Counter()
            for qid in common_qids:
                r0, r1 = gen_rows["G0_K5"][qid], gen_rows[lb][qid]
                pid = str(r0["paper_id"])
                e0, e1 = r0.get("exact_match"), r1.get("exact_match")
                f0, f1 = r0.get("token_f1"), r1.get("token_f1")
                if isinstance(e0, (int, float)) and isinstance(e1, (int, float)):
                    em_pids.append(pid)
                    em_d.append(float(e1) - float(e0))
                if isinstance(f0, (int, float)) and isinstance(f1, (int, float)):
                    d = float(f1) - float(f0)
                    f1_pids.append(pid)
                    f1_d.append(d)
                    if d > 1e-9:
                        f1_cnt["improved"] += 1
                    elif d < -1e-9:
                        f1_cnt["regressed"] += 1
                    else:
                        f1_cnt["unchanged"] += 1
            paired_vs_g0[f"{lb}_minus_G0_K5"] = {
                "exact_match_bootstrap": paper_level_paired_bootstrap(
                    em_pids, em_d, resamples=bootstrap_resamples, seed=seed
                ),
                "token_f1_bootstrap": paper_level_paired_bootstrap(
                    f1_pids, f1_d, resamples=bootstrap_resamples, seed=seed
                ),
                "f1_change_counts": dict(sorted(f1_cnt.items())),
            }

    # Retrieval-to-answer gap transitions for newly retrieved gold evidence
    gap_transitions: list[dict[str, object]] = []
    if "G0_K5" in pre_rows:
        for qid in common_qids:
            r5 = pre_rows["G0_K5"][qid].get("supplied_context_recall")
            entry: dict[str, object] = {
                "question_id": qid,
                "paper_id": gen_rows["G0_K5"][qid]["paper_id"],
                "primary_answer_type": gen_rows["G0_K5"][qid]["primary_answer_type"],
            }
            changed_any = False
            for lb in labels:
                rec = pre_rows[lb][qid].get("supplied_context_recall") if lb in pre_rows else None
                ver = (jdg_rows[lb][qid].get("structured_judgment") or {}).get("verdict")
                f1v = gen_rows[lb][qid].get("token_f1")
                entry[f"{lb}_supplied_recall"] = rec
                entry[f"{lb}_verdict"] = ver
                entry[f"{lb}_abstained"] = gen_rows[lb][qid].get("abstained")
                entry[f"{lb}_token_f1"] = f1v
                if lb != "G0_K5" and r5 is not None and rec is not None and float(rec) > float(r5):
                    changed_any = True
            if changed_any:
                gap_transitions.append(entry)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment": "G3_topk_paired_comparison",
        "split": "dev",
        "question_count": len(common_qids),
        "arms": arm_metrics,
        "paired_vs_g0": paired_vs_g0,
        "newly_retrieved_evidence_transitions": gap_transitions,
        "created_at": datetime.now(UTC).isoformat(),
        "caveat": (
            "Exploratory development comparison (n=24). Automated judge verdicts remain "
            "provisional until validated against genuine human annotations."
        ),
    }
    (output_dir / "g3_comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
