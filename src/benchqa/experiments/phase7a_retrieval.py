"""Phase 7A: Final frozen-evaluation retrieval-only benchmark runner (CPU-only, $0.00).

Strict controls:
- Executes ONLY retrieval-only Studies A (chunking), B (retrieval), C (embedding), and D (Top-K)
  plus matched-context-token-budget comparison (1024, 2048, 3072 reference tokens) on the
  frozen 144-paper evaluation split (`470` questions; `400` primary retrieval-eligible).
- Zero external LLM API calls.
- Never exposes `GoldReference` to retrievers or embedding engines.
- Sequential single-model CPU loading with explicit `unload()` between models.
- Retains records for all 470 questions with explicit undefined reasons on the 70 non-eligible.
"""

from __future__ import annotations

import csv
import gc
import json
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from benchqa.chunking.schemas import ChunkRecord
from benchqa.chunking.stats import get_process_rss_mb
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.chunking.validation import compute_paragraph_evidence_coverage
from benchqa.config import canonical_json, sha256_file
from benchqa.embeddings.engine import EmbeddingEngine
from benchqa.embeddings.schemas import EmbeddingModelProfile
from benchqa.evaluation.metrics import (
    RetrievedItem,
    evidence_recall_at_k,
    mean_reciprocal_rank,
)
from benchqa.experiments.g1_comparison import paper_level_paired_bootstrap
from benchqa.retrieval.bm25 import BM25Retriever
from benchqa.retrieval.dense import DenseFaissRetriever
from benchqa.retrieval.evaluator import (
    build_bm25_indexes,
    build_or_load_faiss_indexes,
    find_chunk_summary_for_strategy,
    group_chunks_by_paper,
    load_chunks_from_summary,
)
from benchqa.retrieval.hybrid import HybridRRFRetriever
from benchqa.retrieval.schemas import RetrievalConfig
from benchqa.schemas import GoldReference, PaperRecord, QuestionInput

PRIMARY_TOP_K_VALUES: tuple[int, ...] = (3, 5, 8, 10)
MATCHED_TOKEN_BUDGETS: tuple[int, ...] = (1024, 2048, 3072)
BASELINE_CONFIG_ID = "fixed_size__minilm_l6_v2__dense"

# Exactly 7 unique (chunker, embedding, retriever) index configs covering Studies A, B, C, D.
PHASE7A_UNIQUE_CONFIGS: tuple[dict[str, str | None], ...] = (
    {
        "config_id": "fixed_size__minilm_l6_v2__dense",
        "strategy": "fixed_size",
        "embedding": "minilm_l6_v2",
        "method": "dense",
    },
    {
        "config_id": "section_aware__minilm_l6_v2__dense",
        "strategy": "section_aware",
        "embedding": "minilm_l6_v2",
        "method": "dense",
    },
    {
        "config_id": "semantic__minilm_l6_v2__dense",
        "strategy": "semantic",
        "embedding": "minilm_l6_v2",
        "method": "dense",
    },
    {
        "config_id": "fixed_size__minilm_l6_v2__bm25",
        "strategy": "fixed_size",
        "embedding": None,
        "method": "bm25",
    },
    {
        "config_id": "fixed_size__minilm_l6_v2__hybrid_rrf",
        "strategy": "fixed_size",
        "embedding": "minilm_l6_v2",
        "method": "hybrid",
    },
    {
        "config_id": "fixed_size__bge_small_en_v1_5__dense",
        "strategy": "fixed_size",
        "embedding": "bge_small_en_v1_5",
        "method": "dense",
    },
    {
        "config_id": "fixed_size__gte_small__dense",
        "strategy": "fixed_size",
        "embedding": "gte_small",
        "method": "dense",
    },
)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def pack_chunks_under_token_budget(
    ranked_chunks: Sequence[ChunkRecord],
    budget_tokens: int,
    ref_tokenizer: TokenCounter,
) -> tuple[list[ChunkRecord], list[ChunkRecord], int]:
    """Pack whole chunks in rank order strictly under `budget_tokens` (no silent truncation)."""
    supplied: list[ChunkRecord] = []
    excluded: list[ChunkRecord] = []
    used = 0
    for c in ranked_chunks:
        toks = ref_tokenizer.count_tokens(c.text)
        if used + toks <= budget_tokens:
            supplied.append(c)
            used += toks
        else:
            excluded.append(c)
    return supplied, excluded, used


def _evaluate_ranked_list(
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    ranked_by_qid: dict[str, tuple[list[str], list[float], float]],
    chunks_by_id: dict[str, ChunkRecord],
    paragraph_lengths: dict[str, int],
    ref_tok_counts: dict[str, int],
    k_values: Sequence[int] = PRIMARY_TOP_K_VALUES,
    coverage_hit_threshold: float = 0.50,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    per_q_rows: list[dict[str, object]] = []
    agg_by_k: dict[str, dict[str, list[float]]] = {str(k): defaultdict(list) for k in k_values}
    by_type_k8: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    paper_rec_k8: dict[str, list[float]] = defaultdict(list)
    latencies: list[float] = []
    undefined_reasons: dict[str, int] = defaultdict(int)

    for q in sorted(questions, key=lambda x: (x.paper_id, x.question_id)):
        gold = gold_by_qid[q.question_id]
        ranked_ids, ranked_scores, lat_ms = ranked_by_qid[q.question_id]
        latencies.append(lat_ms)

        # Anti-leakage / scope assertion: zero cross-paper hits allowed
        r_chunks = [chunks_by_id[cid] for cid in ranked_ids]
        for c in r_chunks:
            if c.paper_id != q.paper_id:
                raise ValueError(
                    f"Cross-paper hit detected for {q.question_id}: "
                    f"chunk {c.chunk_id} in {c.paper_id} != {q.paper_id}"
                )

        items = [
            RetrievedItem(
                chunk_id=c.chunk_id,
                rank=idx,
                score=float(ranked_scores[idx - 1]),
                paragraph_ids=tuple(c.source_paragraph_ids),
                paper_id=c.paper_id,
            )
            for idx, c in enumerate(r_chunks, start=1)
        ]

        undefined_reason: str | None = None
        if not gold.is_primary_eval_eligible:
            undefined_reason = (
                "unanswerable_question" if gold.is_unanswerable else "no_mapped_gold_paragraphs"
            )
            undefined_reasons[undefined_reason] += 1

        metrics_by_k: dict[str, dict[str, object]] = {}
        for k in k_values:
            ks = str(k)
            top_c = r_chunks[:k]
            ctx_toks = sum(ref_tok_counts[c.chunk_id] for c in top_c)
            rec = evidence_recall_at_k(items, gold.gold_paragraph_ids, k=k)
            mrr = mean_reciprocal_rank(items, gold.gold_paragraph_ids, k=k)
            defined = gold.is_primary_eval_eligible and rec.defined and mrr.defined
            cov_w: float | None = None
            cov_hit: float | None = None
            if defined:
                cov_map = compute_paragraph_evidence_coverage(
                    top_c, gold.gold_paragraph_ids, paragraph_lengths
                )
                cov_w = sum(cov_map.values()) / len(cov_map) if cov_map else 0.0
                cov_hit = (
                    sum(1 for v in cov_map.values() if v >= coverage_hit_threshold) / len(cov_map)
                    if cov_map
                    else 0.0
                )
                agg_by_k[ks]["recall"].append(float(rec.value or 0.0))
                agg_by_k[ks]["mrr"].append(float(mrr.value or 0.0))
                agg_by_k[ks]["cov_weighted"].append(cov_w)
                agg_by_k[ks]["cov_hit_50"].append(cov_hit)
                agg_by_k[ks]["ctx_tokens"].append(float(ctx_toks))
                agg_by_k[ks]["chunk_count"].append(float(len(top_c)))
                if k == 8:
                    by_type_k8[gold.primary_answer_type]["recall"].append(float(rec.value or 0.0))
                    by_type_k8[gold.primary_answer_type]["mrr"].append(float(mrr.value or 0.0))
                    by_type_k8[gold.primary_answer_type]["cov_weighted"].append(cov_w)
                    paper_rec_k8[q.paper_id].append(float(rec.value or 0.0))
            metrics_by_k[ks] = {
                "defined": defined,
                "reason": None if defined else (undefined_reason or rec.reason),
                "recall_at_k": round(float(rec.value), 6)
                if defined and rec.value is not None
                else None,
                "mrr_at_k": round(float(mrr.value), 6)
                if defined and mrr.value is not None
                else None,
                "coverage_weighted_recall_at_k": round(cov_w, 6) if cov_w is not None else None,
                "coverage_hit_at_50_recall_at_k": round(cov_hit, 6)
                if cov_hit is not None
                else None,
                "retrieved_chunk_count": len(top_c),
                "context_tokens_ref": ctx_toks,
            }

        per_q_rows.append(
            {
                "question_id": q.question_id,
                "paper_id": q.paper_id,
                "split": q.split,
                "primary_answer_type": gold.primary_answer_type,
                "is_unanswerable": gold.is_unanswerable,
                "is_primary_eval_eligible": gold.is_primary_eval_eligible,
                "undefined_reason": undefined_reason,
                "gold_paragraph_count": len(gold.gold_paragraph_ids),
                "latency_ms": round(lat_ms, 4),
                "ranked_chunk_ids": ranked_ids,
                "ranked_scores": [round(float(s), 6) for s in ranked_scores],
                "metrics_by_k": metrics_by_k,
            }
        )

    def _m(vals: list[float]) -> float | None:
        return round(statistics.fmean(vals), 4) if vals else None

    summary_by_k: dict[str, dict[str, object]] = {}
    for k in k_values:
        ks = str(k)
        d = agg_by_k[ks]
        summary_by_k[ks] = {
            "defined_denominator": len(d["recall"]),
            "undefined_count": len(questions) - len(d["recall"]),
            "undefined_reasons": dict(sorted(undefined_reasons.items())),
            "recall_at_k": _m(d["recall"]),
            "mrr_at_k": _m(d["mrr"]),
            "coverage_weighted_recall_at_k": _m(d["cov_weighted"]),
            "coverage_hit_at_50_recall_at_k": _m(d["cov_hit_50"]),
            "mean_context_tokens_ref": _m(d["ctx_tokens"]),
            "mean_retrieved_chunks": _m(d["chunk_count"]),
            "search_latency_ms_mean": round(statistics.fmean(latencies), 4) if latencies else None,
            "search_latency_ms_median": round(statistics.median(latencies), 4)
            if latencies
            else None,
        }
        if k == 8:
            summary_by_k[ks]["by_answer_type"] = {
                t: {
                    "count": len(vals["recall"]),
                    "recall_at_8": _m(vals["recall"]),
                    "mrr_at_8": _m(vals["mrr"]),
                    "coverage_weighted_recall_at_8": _m(vals["cov_weighted"]),
                }
                for t, vals in sorted(by_type_k8.items())
            }
            p_means = [statistics.fmean(vs) for vs in paper_rec_k8.values()]
            summary_by_k[ks]["per_paper_recall_distribution"] = {
                "paper_count": len(p_means),
                "min": round(min(p_means), 4) if p_means else None,
                "median": round(statistics.median(p_means), 4) if p_means else None,
                "max": round(max(p_means), 4) if p_means else None,
                "mean": round(statistics.fmean(p_means), 4) if p_means else None,
            }

    return per_q_rows, summary_by_k


def _save_ranked_cache(
    path: Path, ranked_by_qid: dict[str, tuple[list[str], list[float], float]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for qid in sorted(ranked_by_qid.keys()):
            ids, scores, lat = ranked_by_qid[qid]
            handle.write(
                canonical_json(
                    {"question_id": qid, "chunk_ids": ids, "scores": scores, "latency_ms": lat}
                )
                + "\n"
            )


def _load_ranked_cache(path: Path) -> dict[str, tuple[list[str], list[float], float]] | None:
    if not path.is_file():
        return None
    out: dict[str, tuple[list[str], list[float], float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                out[str(r["question_id"])] = (
                    list(r["chunk_ids"]),
                    [float(x) for x in r["scores"]],
                    float(r["latency_ms"]),
                )
    return out


def run_phase7a_frozen_retrieval(
    papers: Sequence[PaperRecord],
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    chunk_artifacts_dir: Path,
    profiles: dict[str, EmbeddingModelProfile],
    embedding_cache_dir: Path,
    index_cache_dir: Path,
    retrieval_cache_dir: Path,
    output_dir: Path,
    ref_tokenizer: TokenCounter,
    cpu_threads: int = 2,
    batch_size: int = 16,
    bm25_k1: float = 1.5,
    bm25_b: float = 0.75,
    bm25_epsilon: float = 0.25,
    rrf_k: int = 60,
    candidate_depth: int = 50,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
    use_cache: bool = True,
) -> dict[str, object]:
    """Execute complete Phase 7A frozen retrieval study (strictly offline, CPU-only)."""
    t_all = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    for q in questions:
        if q.split != "eval":
            raise ValueError(f"Phase 7A runner restricted to 'eval' split, got {q.split}.")

    paragraph_lengths = {par.paragraph_id: len(par.text) for p in papers for par in p.paragraphs}
    max_k = max(PRIMARY_TOP_K_VALUES)

    # 1. Load all 3 frozen chunking strategies & precompute common reference token counts
    chunks_by_strat: dict[str, list[ChunkRecord]] = {}
    grouped_by_strat: dict[str, dict[str, list[ChunkRecord]]] = {}
    chunk_summary_by_strat: dict[str, dict[str, object]] = {}
    chunks_by_id_strat: dict[str, dict[str, ChunkRecord]] = {}
    ref_tok_counts_strat: dict[str, dict[str, int]] = {}

    for strat in ("fixed_size", "section_aware", "semantic"):
        sp = find_chunk_summary_for_strategy(chunk_artifacts_dir, strat)
        c_list, c_sum = load_chunks_from_summary(sp)
        chunks_by_strat[strat] = c_list
        chunk_summary_by_strat[strat] = c_sum
        grouped_by_strat[strat] = group_chunks_by_paper(c_list)
        chunks_by_id_strat[strat] = {c.chunk_id: c for c in c_list}
        ref_tok_counts_strat[strat] = {
            c.chunk_id: ref_tokenizer.count_tokens(c.text) for c in c_list
        }

    # 2. Build BM25 indexes for fixed_size (ZERO embedding dependency!)
    bm25_root = (
        index_cache_dir
        / "bm25"
        / f"fixed_size_{str(chunk_summary_by_strat['fixed_size']['config_hash'])[:8]}"
    )
    bm25_indexes, bm25_build_s = build_bm25_indexes(
        grouped_by_strat["fixed_size"],
        k1=bm25_k1,
        b=bm25_b,
        epsilon=bm25_epsilon,
        meta_root=bm25_root,
    )
    bm25_ret = BM25Retriever(
        RetrievalConfig(
            method="bm25", top_k=max_k, bm25_k1=bm25_k1, bm25_b=bm25_b, bm25_epsilon=bm25_epsilon
        ),
        bm25_indexes,
        chunk_config_hash=str(chunk_summary_by_strat["fixed_size"]["config_hash"]),
    )

    # 3. Compute rankings for all 7 unique configs — strictly ONE embedding model loaded at a time!
    ranked_by_cfg: dict[str, dict[str, tuple[list[str], list[float], float]]] = {}
    cache_hits_by_cfg: dict[str, bool] = {}
    timing_report: dict[str, dict[str, object]] = {
        "bm25_fixed_size": {"index_build_seconds": bm25_build_s, "embedding_model": None}
    }
    peak_rss_mb = get_process_rss_mb()

    def _run_bm25() -> None:
        cid = "fixed_size__minilm_l6_v2__bm25"
        cfile = retrieval_cache_dir / f"{cid}_ranked_top{max_k}.jsonl"
        loaded = _load_ranked_cache(cfile) if use_cache else None
        if loaded is not None:
            ranked_by_cfg[cid] = loaded
            cache_hits_by_cfg[cid] = True
            return
        res: dict[str, tuple[list[str], list[float], float]] = {}
        for q in sorted(questions, key=lambda x: (x.paper_id, x.question_id)):
            t0 = time.perf_counter()
            hits = bm25_ret.retrieve(q, top_k=max_k)
            lat = (time.perf_counter() - t0) * 1000.0
            res[q.question_id] = ([h.chunk_id for h in hits], [h.score for h in hits], lat)
        _save_ranked_cache(cfile, res)
        ranked_by_cfg[cid] = res
        cache_hits_by_cfg[cid] = False

    _run_bm25()

    # Group model-dependent configs by embedding alias so each model loads ONLY ONCE!
    model_jobs = {
        "minilm_l6_v2": [
            ("fixed_size__minilm_l6_v2__dense", "fixed_size", "dense"),
            ("section_aware__minilm_l6_v2__dense", "section_aware", "dense"),
            ("semantic__minilm_l6_v2__dense", "semantic", "dense"),
            ("fixed_size__minilm_l6_v2__hybrid_rrf", "fixed_size", "hybrid"),
        ],
        "bge_small_en_v1_5": [
            ("fixed_size__bge_small_en_v1_5__dense", "fixed_size", "dense"),
        ],
        "gte_small": [
            ("fixed_size__gte_small__dense", "fixed_size", "dense"),
        ],
    }

    for alias, jobs in model_jobs.items():
        profile = profiles[alias]
        emb_cfg = profile.to_embedding_config(cpu_threads=cpu_threads, batch_size=batch_size)
        engine = EmbeddingEngine(config=emb_cfg, cache_dir=embedding_cache_dir)

        t_q = time.perf_counter()
        q_sorted = sorted(questions, key=lambda x: (x.paper_id, x.question_id))
        q_vecs, q_meta, _ = engine.embed_queries(
            [q.question_id for q in q_sorted],
            [q.question_text for q in q_sorted],
            use_cache=use_cache,
            show_progress=False,
        )
        q_emb_s = round(time.perf_counter() - t_q, 3)
        q_vec_map = {q.question_id: q_vecs[i] for i, q in enumerate(q_sorted)}

        # Deduplicate strategy embeddings inside this model
        dense_rets: dict[str, DenseFaissRetriever] = {}
        for strat in sorted({s for _cid, s, _m in jobs}):
            grouped = grouped_by_strat[strat]
            ordered = [c for pid in sorted(grouped.keys()) for c in grouped[pid]]
            c_hash = str(chunk_summary_by_strat[strat]["config_hash"])
            t_d = time.perf_counter()
            d_vecs, d_meta, d_ws = engine.embed_documents(
                [c.chunk_id for c in ordered],
                [c.text for c in ordered],
                extra_fingerprint=f"eval:{strat}:{c_hash}",
                use_cache=use_cache,
                show_progress=False,
            )
            d_emb_s = round(time.perf_counter() - t_d, 3)
            vecs_by_paper: dict[str, np.ndarray] = {}
            off = 0
            for pid in sorted(grouped.keys()):
                n = len(grouped[pid])
                vecs_by_paper[pid] = d_vecs[off : off + n]
                off += n
            faiss_root = index_cache_dir / "faiss_eval" / f"{alias}_{strat}_{c_hash[:8]}"
            f_indexes, f_info = build_or_load_faiss_indexes(
                grouped,
                vecs_by_paper,
                emb_cfg.model_name,
                emb_cfg.model_revision,
                faiss_root,
                use_cache=use_cache,
            )
            dense_rets[strat] = DenseFaissRetriever(
                RetrievalConfig(
                    method="dense",
                    top_k=max_k,
                    embedding_model=emb_cfg.model_name,
                    embedding_revision=emb_cfg.model_revision,
                ),
                f_indexes,
                q_vec_map,
                chunk_config_hash=c_hash,
            )
            windowed_n = sum(1 for w in d_ws if w.window_count > 1)
            timing_report[f"{strat}__{alias}"] = {
                "doc_embed_seconds": d_emb_s,
                "doc_cache_hit": d_meta.cache_hit,
                "query_embed_seconds": q_emb_s,
                "query_cache_hit": q_meta.cache_hit,
                "doc_windowed_count": windowed_n,
                "doc_total_count": len(ordered),
                "faiss_info": f_info,
            }
            rss_now = get_process_rss_mb()
            if rss_now is not None and (peak_rss_mb is None or rss_now > peak_rss_mb):
                peak_rss_mb = rss_now

        for cfg_id, strat, method in jobs:
            cfile = retrieval_cache_dir / f"{cfg_id}_ranked_top{max_k}.jsonl"
            loaded = _load_ranked_cache(cfile) if use_cache else None
            if loaded is not None:
                ranked_by_cfg[cfg_id] = loaded
                cache_hits_by_cfg[cfg_id] = True
                continue
            retriever = (
                dense_rets[strat]
                if method == "dense"
                else HybridRRFRetriever(
                    RetrievalConfig(
                        method="hybrid",
                        top_k=max_k,
                        embedding_model=emb_cfg.model_name,
                        embedding_revision=emb_cfg.model_revision,
                        rrf_k=rrf_k,
                        candidate_depth=candidate_depth,
                    ),
                    bm25_retriever=bm25_ret,
                    dense_retriever=dense_rets[strat],
                    chunk_config_hash=str(chunk_summary_by_strat[strat]["config_hash"]),
                )
            )
            res_map: dict[str, tuple[list[str], list[float], float]] = {}
            for q in q_sorted:
                t0 = time.perf_counter()
                hits = retriever.retrieve(q, top_k=max_k)
                lat = (time.perf_counter() - t0) * 1000.0
                res_map[q.question_id] = ([h.chunk_id for h in hits], [h.score for h in hits], lat)
            _save_ranked_cache(cfile, res_map)
            ranked_by_cfg[cfg_id] = res_map
            cache_hits_by_cfg[cfg_id] = False

        # Explicitly unload model before loading the next model (strict single-model RAM policy)
        engine.unload()
        del engine, dense_rets, q_vecs, q_vec_map
        gc.collect()

    # 4. Evaluate all 28 extended config x K combinations + save per-question JSONL (all 470 Qs)
    extended_rows: list[dict[str, object]] = []
    per_q_by_cfg: dict[str, list[dict[str, object]]] = {}
    summary_by_cfg: dict[str, dict[str, dict[str, object]]] = {}
    pq_dir = output_dir / "per_question"
    pq_dir.mkdir(parents=True, exist_ok=True)

    for spec in PHASE7A_UNIQUE_CONFIGS:
        cid = str(spec["config_id"])
        strat = str(spec["strategy"])
        pq_rows, sum_k = _evaluate_ranked_list(
            questions=questions,
            gold_by_qid=gold_by_qid,
            ranked_by_qid=ranked_by_cfg[cid],
            chunks_by_id=chunks_by_id_strat[strat],
            paragraph_lengths=paragraph_lengths,
            ref_tok_counts=ref_tok_counts_strat[strat],
            k_values=PRIMARY_TOP_K_VALUES,
        )
        per_q_by_cfg[cid] = pq_rows
        summary_by_cfg[cid] = sum_k
        pq_path = pq_dir / f"{cid}_per_question.jsonl"
        with pq_path.open("w", encoding="utf-8", newline="\n") as handle:
            for r in pq_rows:
                handle.write(canonical_json(r) + "\n")
        for k in PRIMARY_TOP_K_VALUES:
            ks = str(k)
            sk = sum_k[ks]
            extended_rows.append(
                {
                    "config_id": cid,
                    "strategy": strat,
                    "embedding": spec["embedding"] or "none",
                    "method": spec["method"],
                    "top_k": k,
                    "retrieval_cache_hit": cache_hits_by_cfg[cid],
                    "defined_denominator": sk["defined_denominator"],
                    "undefined_count": sk["undefined_count"],
                    "recall_at_k": sk["recall_at_k"],
                    "mrr_at_k": sk["mrr_at_k"],
                    "coverage_weighted_recall_at_k": sk["coverage_weighted_recall_at_k"],
                    "coverage_hit_at_50_recall_at_k": sk["coverage_hit_at_50_recall_at_k"],
                    "mean_context_tokens_ref": sk["mean_context_tokens_ref"],
                    "mean_retrieved_chunks": sk["mean_retrieved_chunks"],
                    "search_latency_ms_mean": sk["search_latency_ms_mean"],
                }
            )

    # 5. Extract the 10 pre-registered unique primary study rows
    primary_specs = [
        ("Study_A_Chunking", "fixed_size__minilm_l6_v2__dense", 8),
        ("Study_A_Chunking", "section_aware__minilm_l6_v2__dense", 8),
        ("Study_A_Chunking", "semantic__minilm_l6_v2__dense", 8),
        ("Study_B_Retrieval", "fixed_size__minilm_l6_v2__bm25", 8),
        ("Study_B_Retrieval", "fixed_size__minilm_l6_v2__hybrid_rrf", 8),
        ("Study_C_Embedding", "fixed_size__bge_small_en_v1_5__dense", 8),
        ("Study_C_Embedding", "fixed_size__gte_small__dense", 8),
        ("Study_D_TopK", "fixed_size__minilm_l6_v2__dense", 3),
        ("Study_D_TopK", "fixed_size__minilm_l6_v2__dense", 5),
        ("Study_D_TopK", "fixed_size__minilm_l6_v2__dense", 10),
    ]
    ext_lookup = {(r["config_id"], r["top_k"]): r for r in extended_rows}
    primary_rows = [{"study": st, **ext_lookup[(cid, k)]} for st, cid, k in primary_specs]

    # 6. Matched-context-token-budget comparison (Study A: 1024, 2048, 3072 ref tokens)
    matched_rows: list[dict[str, object]] = []
    for strat in ("fixed_size", "section_aware", "semantic"):
        cid = f"{strat}__minilm_l6_v2__dense"
        for budget in MATCHED_TOKEN_BUDGETS:
            recs, covs, toks_used, utils, sup_n, exc_n = [], [], [], [], [], []
            for q in sorted(questions, key=lambda x: (x.paper_id, x.question_id)):
                gold = gold_by_qid[q.question_id]
                if not gold.is_primary_eval_eligible:
                    continue
                r_ids, r_scores, _ = ranked_by_cfg[cid][q.question_id]
                r_chunks = [chunks_by_id_strat[strat][x] for x in r_ids]
                sup, exc, used = pack_chunks_under_token_budget(r_chunks, budget, ref_tokenizer)
                sup_items = [
                    RetrievedItem(
                        chunk_id=c.chunk_id,
                        rank=i,
                        score=1.0,
                        paragraph_ids=tuple(c.source_paragraph_ids),
                        paper_id=c.paper_id,
                    )
                    for i, c in enumerate(sup, start=1)
                ]
                rec = evidence_recall_at_k(sup_items, gold.gold_paragraph_ids, k=len(sup_items))
                cov_map = compute_paragraph_evidence_coverage(
                    sup, gold.gold_paragraph_ids, paragraph_lengths
                )
                recs.append(float(rec.value or 0.0))
                covs.append(sum(cov_map.values()) / len(cov_map) if cov_map else 0.0)
                toks_used.append(float(used))
                utils.append(used / budget)
                sup_n.append(float(len(sup)))
                exc_n.append(float(len(exc)))
            matched_rows.append(
                {
                    "strategy": strat,
                    "config_id": cid,
                    "nominal_token_budget": budget,
                    "defined_denominator": len(recs),
                    "supplied_context_recall": round(statistics.fmean(recs), 4),
                    "coverage_weighted_recall": round(statistics.fmean(covs), 4),
                    "mean_supplied_tokens": round(statistics.fmean(toks_used), 1),
                    "mean_budget_utilization": round(statistics.fmean(utils), 4),
                    "mean_supplied_chunks": round(statistics.fmean(sup_n), 2),
                    "mean_excluded_chunks": round(statistics.fmean(exc_n), 2),
                }
            )

    # 7. Paper-clustered paired bootstrap 95% CIs vs. locked baseline (K=8)
    base_map = {r["question_id"]: r for r in per_q_by_cfg[BASELINE_CONFIG_ID]}
    bootstrap_results: dict[str, dict[str, object]] = {}
    for cid in [
        s["config_id"] for s in PHASE7A_UNIQUE_CONFIGS if s["config_id"] != BASELINE_CONFIG_ID
    ]:
        cid_s = str(cid)
        other_map = {r["question_id"]: r for r in per_q_by_cfg[cid_s]}
        pids, d_rec, d_mrr, d_cov = [], [], [], []
        for qid in sorted(base_map.keys()):
            rb = base_map[qid]["metrics_by_k"]["8"]  # type: ignore[index]
            ro = other_map[qid]["metrics_by_k"]["8"]  # type: ignore[index]
            if rb["defined"] and ro["defined"]:
                pids.append(str(base_map[qid]["paper_id"]))
                d_rec.append(float(ro["recall_at_k"]) - float(rb["recall_at_k"]))
                d_mrr.append(float(ro["mrr_at_k"]) - float(rb["mrr_at_k"]))
                d_cov.append(
                    float(ro["coverage_weighted_recall_at_k"])
                    - float(rb["coverage_weighted_recall_at_k"])
                )
        bootstrap_results[f"{cid_s}_minus_baseline_K8"] = {
            "recall_at_8": paper_level_paired_bootstrap(
                pids, d_rec, bootstrap_resamples, 0.95, seed
            ),
            "mrr_at_8": paper_level_paired_bootstrap(pids, d_mrr, bootstrap_resamples, 0.95, seed),
            "coverage_weighted_recall_at_8": paper_level_paired_bootstrap(
                pids, d_cov, bootstrap_resamples, 0.95, seed
            ),
        }

    # Export CSV & JSON artifacts
    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(output_dir / "primary_10_comparison.csv", primary_rows)
    _write_csv(output_dir / "extended_28_comparison.csv", extended_rows)
    _write_csv(output_dir / "matched_token_budget.csv", matched_rows)
    (output_dir / "primary_10_comparison.json").write_text(
        json.dumps(primary_rows, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "extended_28_comparison.json").write_text(
        json.dumps(extended_rows, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "matched_token_budget.json").write_text(
        json.dumps(matched_rows, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "bootstrap_comparisons.json").write_text(
        json.dumps(bootstrap_results, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "answer_type_breakdowns_k8.json").write_text(
        json.dumps(
            {cid: summary_by_cfg[cid]["8"].get("by_answer_type", {}) for cid in summary_by_cfg},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    elapsed_s = round(time.perf_counter() - t_all, 2)
    run_manifest = {
        "phase": "phase7a_frozen_retrieval_benchmark",
        "split": "eval",
        "paper_count": len(papers),
        "question_count": len(questions),
        "primary_eval_eligible_count": sum(
            1 for g in gold_by_qid.values() if g.split == "eval" and g.is_primary_eval_eligible
        ),
        "baseline_config_id": BASELINE_CONFIG_ID,
        "unique_index_config_count": len(PHASE7A_UNIQUE_CONFIGS),
        "primary_study_row_count": len(primary_rows),
        "extended_config_by_k_count": len(extended_rows),
        "retrieval_cache_hits": cache_hits_by_cfg,
        "timing_and_embedding_stats": timing_report,
        "resource_usage": {
            "cpu_threads": cpu_threads,
            "batch_size": batch_size,
            "peak_process_rss_mb": peak_rss_mb,
            "embedding_cache_eval_mb": _dir_size_mb(embedding_cache_dir),
            "index_cache_eval_mb": _dir_size_mb(index_cache_dir),
            "retrieval_cache_eval_mb": _dir_size_mb(retrieval_cache_dir),
            "elapsed_seconds": elapsed_s,
        },
        "artifact_hashes": {
            "primary_10_csv": sha256_file(output_dir / "primary_10_comparison.csv"),
            "extended_28_csv": sha256_file(output_dir / "extended_28_comparison.csv"),
            "matched_budget_csv": sha256_file(output_dir / "matched_token_budget.csv"),
            "bootstrap_json": sha256_file(output_dir / "bootstrap_comparisons.json"),
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "run_manifest": run_manifest,
        "primary_10": primary_rows,
        "extended_28": extended_rows,
        "matched_token_budget": matched_rows,
        "bootstrap": bootstrap_results,
    }
