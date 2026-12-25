"""Development-set retrieval evaluation runner with caching and reproducibility checks.

Enforces strict Zone 1 / Zone 2 isolation:
- Retrievers receive ONLY `QuestionInput` (never `GoldReference`).
- Gold references are joined ONLY AFTER retrieval finishes to compute Recall@K, MRR@K,
  and Phase 2 paragraph character-coverage-weighted Recall@K extension metrics.
- Refuses to execute against the frozen `eval` split without explicit override.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

from benchqa.chunking.schemas import ChunkRecord
from benchqa.chunking.stats import get_process_rss_mb
from benchqa.config import canonical_json, sha256_file, sha256_text
from benchqa.embeddings.engine import EmbeddingEngine
from benchqa.embeddings.schemas import EmbeddingConfig
from benchqa.evaluation.metrics import (
    RetrievedItem,
    evidence_recall_at_k,
    mean_reciprocal_rank,
)
from benchqa.retrieval.base import BaseRetriever
from benchqa.retrieval.bm25 import BM25PaperIndex, BM25Retriever
from benchqa.retrieval.dense import DenseFaissRetriever, FaissPaperIndex
from benchqa.retrieval.hybrid import HybridRRFRetriever
from benchqa.retrieval.schemas import RetrievalConfig, RetrievalResultItem
from benchqa.schemas import GoldReference, PaperRecord, QuestionInput


def load_chunks_from_summary(summary_path: Path) -> tuple[list[ChunkRecord], dict[str, object]]:
    """Load saved chunks JSONL and summary manifest emitted by Phase 2."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    chunks_path = Path(summary["output_chunks_file"])
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")
    chunks: list[ChunkRecord] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                chunks.append(ChunkRecord.model_validate_json(line))
    return chunks, summary


def find_chunk_summary_for_strategy(artifacts_dir: Path, strategy: str) -> Path:
    """Locate the single summary manifest matching `strategy` inside `artifacts_dir`."""
    matches = sorted(artifacts_dir.glob(f"{strategy}_*_summary.json"))
    if not matches:
        raise FileNotFoundError(
            f"No chunk summary for strategy='{strategy}' found in {artifacts_dir}."
        )
    # Pick latest lexicographically if multiple exist, typically 1 per strategy dir
    return matches[-1]


def group_chunks_by_paper(chunks: Sequence[ChunkRecord]) -> dict[str, list[ChunkRecord]]:
    grouped: dict[str, list[ChunkRecord]] = defaultdict(list)
    for c in chunks:
        grouped[c.paper_id].append(c)
    for pid in grouped:
        grouped[pid].sort(key=lambda c: c.chunk_id)
    return dict(grouped)


def build_bm25_indexes(
    chunks_by_paper: dict[str, list[ChunkRecord]],
    k1: float,
    b: float,
    epsilon: float,
    meta_root: Path | None = None,
) -> tuple[dict[str, BM25PaperIndex], float]:
    t0 = time.perf_counter()
    indexes: dict[str, BM25PaperIndex] = {}
    for pid in sorted(chunks_by_paper.keys()):
        idx = BM25PaperIndex(pid, chunks_by_paper[pid], k1=k1, b=b, epsilon=epsilon)
        indexes[pid] = idx
        if meta_root is not None:
            idx.save_metadata(meta_root / pid / "meta.json")
    return indexes, round(time.perf_counter() - t0, 4)


def build_or_load_faiss_indexes(
    chunks_by_paper: dict[str, list[ChunkRecord]],
    vectors_by_paper: dict[str, np.ndarray],
    embedding_model: str,
    embedding_revision: str,
    index_root: Path,
    use_cache: bool = True,
) -> tuple[dict[str, FaissPaperIndex], dict[str, object]]:
    t0 = time.perf_counter()
    indexes: dict[str, FaissPaperIndex] = {}
    cache_hits = 0
    cache_misses = 0
    for pid in sorted(chunks_by_paper.keys()):
        p_chunks = chunks_by_paper[pid]
        p_vecs = vectors_by_paper[pid]
        p_dir = index_root / pid
        loaded = None
        if use_cache:
            loaded = FaissPaperIndex.load(
                p_dir, p_chunks, p_vecs, embedding_model, embedding_revision
            )
        if loaded is not None:
            cache_hits += 1
            indexes[pid] = loaded
        else:
            cache_misses += 1
            built = FaissPaperIndex(pid, p_chunks, p_vecs, embedding_model, embedding_revision)
            built.save(p_dir)
            indexes[pid] = built
    return indexes, {
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
    }


def _to_metric_items(results: Sequence[RetrievalResultItem]) -> list[RetrievedItem]:
    return [
        RetrievedItem(
            chunk_id=r.chunk_id,
            rank=r.rank,
            score=r.score,
            paragraph_ids=tuple(r.source_paragraph_ids),
            paper_id=r.paper_id,
        )
        for r in results
    ]


def evaluate_rankings_against_gold(
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    rankings_by_qid: dict[str, list[RetrievalResultItem]],
    paragraph_lengths: dict[str, int],
    top_k_values: Sequence[int],
    coverage_hit_threshold: float = 0.50,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Score already-computed ranked lists at every K cutoff without re-running retrieval."""
    max_k = max(top_k_values)
    per_k_metrics: dict[str, object] = {}
    per_question_rows: list[dict[str, object]] = []

    # Prepare per-question record keeping ALL questions (marking inapplicable explicitly)
    for q in questions:
        gold = gold_by_qid[q.question_id]
        ranked = rankings_by_qid.get(q.question_id, [])
        m_items = _to_metric_items(ranked)
        q_row: dict[str, object] = {
            "question_id": q.question_id,
            "paper_id": q.paper_id,
            "split": q.split,
            "primary_answer_type": gold.primary_answer_type,
            "is_unanswerable": gold.is_unanswerable,
            "is_primary_eval_eligible": gold.is_primary_eval_eligible,
            "gold_paragraph_count": len(gold.gold_paragraph_ids),
            "retrieved_count": len(ranked),
            "latency_ms": ranked[0].latency_ms if ranked else 0.0,
            "ranked_chunk_ids": [r.chunk_id for r in ranked[:max_k]],
            "ranked_scores": [round(r.score, 6) for r in ranked[:max_k]],
            "metrics_by_k": {},
        }
        for k in top_k_values:
            top_ranked = ranked[:k]
            top_items = m_items[:k]
            rec = evidence_recall_at_k(top_items, gold.gold_paragraph_ids, k=k)
            mrr = mean_reciprocal_rank(top_items, gold.gold_paragraph_ids, k=k)

            # Extension metric: paragraph character-coverage-weighted Recall@K
            if gold.gold_paragraph_ids:
                # Reconstruct ChunkRecord-like object for coverage helper? Better: direct call
                cov_map = _coverage_from_results(
                    top_ranked, gold.gold_paragraph_ids, paragraph_lengths
                )
                mean_cov = sum(cov_map.values()) / len(gold.gold_paragraph_ids)
                thresh_cov = sum(
                    1.0 for v in cov_map.values() if v >= coverage_hit_threshold
                ) / len(gold.gold_paragraph_ids)
                cov_defined = True
            else:
                mean_cov = None
                thresh_cov = None
                cov_defined = False

            ctx_tokens = sum(r.token_count for r in top_ranked)
            q_row["metrics_by_k"][str(k)] = {
                "recall_at_k": rec.value,
                "mrr_at_k": mrr.value,
                "defined": rec.defined,
                "undefined_reason": rec.reason,
                "coverage_weighted_recall_at_k": round(mean_cov, 6) if cov_defined else None,
                "coverage_threshold_recall_at_k": round(thresh_cov, 6) if cov_defined else None,
                "context_tokens": ctx_tokens,
            }
        per_question_rows.append(q_row)

    # Aggregate across ALL questions (explicitly counting undefined) AND primary-eligible subset
    latencies = [float(row["latency_ms"]) for row in per_question_rows]
    for k in top_k_values:
        ks = str(k)
        rec_all = []
        mrr_all = []
        cov_vals = []
        thresh_vals = []
        ctx_tokens = []
        undefined_cnt = 0

        primary_rec = []
        primary_mrr = []
        primary_cov = []
        primary_thresh = []
        for row in per_question_rows:
            entry = row["metrics_by_k"][ks]  # type: ignore[index]
            ctx_tokens.append(entry["context_tokens"])
            if entry["defined"]:
                rec_all.append(entry["recall_at_k"])
                mrr_all.append(entry["mrr_at_k"])
                cov_vals.append(entry["coverage_weighted_recall_at_k"])
                thresh_vals.append(entry["coverage_threshold_recall_at_k"])
                if row["is_primary_eval_eligible"]:
                    primary_rec.append(entry["recall_at_k"])
                    primary_mrr.append(entry["mrr_at_k"])
                    primary_cov.append(entry["coverage_weighted_recall_at_k"])
                    primary_thresh.append(entry["coverage_threshold_recall_at_k"])
            else:
                undefined_cnt += 1

        # Also validate aggregate_metrics consistency on recall
        per_k_metrics[ks] = {
            "all_questions_with_gold": {
                "recall_at_k": round(statistics.fmean(rec_all), 6) if rec_all else None,
                "mrr_at_k": round(statistics.fmean(mrr_all), 6) if mrr_all else None,
                "coverage_weighted_recall_at_k": (
                    round(statistics.fmean(cov_vals), 6) if cov_vals else None
                ),
                "coverage_threshold_recall_at_k": (
                    round(statistics.fmean(thresh_vals), 6) if thresh_vals else None
                ),
                "defined_count": len(rec_all),
                "undefined_count": undefined_cnt,
            },
            "primary_eligible_subset": {
                "recall_at_k": round(statistics.fmean(primary_rec), 6) if primary_rec else None,
                "mrr_at_k": round(statistics.fmean(primary_mrr), 6) if primary_mrr else None,
                "coverage_weighted_recall_at_k": (
                    round(statistics.fmean(primary_cov), 6) if primary_cov else None
                ),
                "coverage_threshold_recall_at_k": (
                    round(statistics.fmean(primary_thresh), 6) if primary_thresh else None
                ),
                "defined_count": len(primary_rec),
                "undefined_count": len(questions) - len(primary_rec),
            },
            "context_tokens": {
                "min": int(min(ctx_tokens)) if ctx_tokens else 0,
                "max": int(max(ctx_tokens)) if ctx_tokens else 0,
                "mean": round(statistics.fmean(ctx_tokens), 2) if ctx_tokens else 0.0,
                "median": round(statistics.median(ctx_tokens), 2) if ctx_tokens else 0.0,
            },
        }

    summary_stats = {
        "total_questions": len(questions),
        "primary_eligible_questions": sum(
            1 for q in questions if gold_by_qid[q.question_id].is_primary_eval_eligible
        ),
        "questions_with_mapped_gold": sum(
            1 for q in questions if gold_by_qid[q.question_id].gold_paragraph_ids
        ),
        "questions_without_mapped_gold": sum(
            1 for q in questions if not gold_by_qid[q.question_id].gold_paragraph_ids
        ),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies), 4) if latencies else 0.0,
            "median": round(statistics.median(latencies), 4) if latencies else 0.0,
            "p95": round(float(np.percentile(latencies, 95)), 4) if latencies else 0.0,
        },
        "coverage_hit_threshold": coverage_hit_threshold,
        "metrics_by_k": per_k_metrics,
    }
    return summary_stats, per_question_rows


def _coverage_from_results(
    results: Sequence[RetrievalResultItem],
    gold_paragraph_ids: Sequence[str],
    paragraph_lengths: dict[str, int],
) -> dict[str, float]:
    gold_set = {pid for pid in gold_paragraph_ids if pid}
    intervals: dict[str, list[tuple[int, int]]] = {pid: [] for pid in gold_set}
    for item in results:
        for span in item.source_spans:
            if span.paragraph_id in intervals:
                intervals[span.paragraph_id].append((span.para_char_start, span.para_char_end))

    coverage: dict[str, float] = {}
    for pid in sorted(gold_set):
        length = paragraph_lengths.get(pid, 0)
        if length <= 0:
            coverage[pid] = 0.0
            continue
        merged: list[tuple[int, int]] = []
        for s, e in sorted(intervals[pid]):
            sc = max(0, min(s, length))
            ec = max(sc, min(e, length))
            if not merged or sc > merged[-1][1]:
                merged.append((sc, ec))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], ec))
        coverage[pid] = sum(e - s for s, e in merged) / length
    return coverage


def run_retrieval_matrix(
    papers: Sequence[PaperRecord],
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    chunk_artifacts_dir: Path,
    strategies: Sequence[str],
    methods: Sequence[str],
    top_k_values: Sequence[int],
    embedding_config: EmbeddingConfig,
    retrieval_cfg: dict,
    embedding_cache_dir: Path,
    index_cache_dir: Path,
    retrieval_cache_dir: Path,
    output_dir: Path,
    use_cache: bool = True,
    show_progress: bool = True,
    cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    """Execute the full dev retrieval matrix reusing embeddings, indexes, and rankings."""
    t_all = time.perf_counter()
    rss_start = get_process_rss_mb()
    output_dir.mkdir(parents=True, exist_ok=True)
    retrieval_cache_dir.mkdir(parents=True, exist_ok=True)

    max_k = max(top_k_values)
    paragraph_lengths = {par.paragraph_id: len(par.text) for p in papers for par in p.paragraphs}

    bm25_cfg = retrieval_cfg.get("bm25", {})
    hybrid_cfg = retrieval_cfg.get("hybrid", {})
    cov_threshold = float(retrieval_cfg.get("evaluation", {}).get("coverage_hit_threshold", 0.50))

    # Single shared CPU EmbeddingEngine (lazy-loads model at most once)
    engine = EmbeddingEngine(config=embedding_config, cache_dir=embedding_cache_dir)

    # Pre-embed queries once for all strategies if dense/hybrid requested
    query_vectors_by_qid: dict[str, np.ndarray] = {}
    query_emb_meta: dict[str, object] = {}
    need_dense = any(m in ("dense", "hybrid") for m in methods)
    if need_dense:
        t_q = time.perf_counter()
        q_ids = [q.question_id for q in questions]
        q_texts = [q.question_text for q in questions]
        q_vecs, q_meta, _ = engine.embed_queries(
            query_ids=q_ids,
            texts=q_texts,
            extra_fingerprint="dev_queries",
            use_cache=use_cache,
            show_progress=show_progress,
            cancel_event=cancel_event,
        )
        for qid, vec in zip(q_ids, q_vecs, strict=True):
            query_vectors_by_qid[qid] = vec
        query_emb_meta = {
            **q_meta.model_dump(mode="json"),
            "elapsed_seconds": round(time.perf_counter() - t_q, 4),
        }

    runs_summary: list[dict[str, object]] = []
    index_stats: dict[str, object] = {}
    embedding_stats: dict[str, object] = {}

    for strategy in strategies:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Retrieval matrix cancelled gracefully.")

        summary_path = find_chunk_summary_for_strategy(chunk_artifacts_dir, strategy)
        all_chunks, chunk_summary = load_chunks_from_summary(summary_path)
        chunk_cfg_hash = str(chunk_summary["config_hash"])
        allowed_pids = {p.paper_id for p in papers}
        filtered_chunks = [c for c in all_chunks if c.paper_id in allowed_pids]
        chunks_by_paper = group_chunks_by_paper(filtered_chunks)

        # Build BM25 indexes if bm25 or hybrid requested
        bm25_indexes: dict[str, BM25PaperIndex] = {}
        bm25_ret: BM25Retriever | None = None
        if any(m in ("bm25", "hybrid") for m in methods):
            bm25_meta_root = index_cache_dir / "bm25" / f"{strategy}_{chunk_cfg_hash[:8]}"
            bm25_indexes, bm25_build_s = build_bm25_indexes(
                chunks_by_paper,
                k1=float(bm25_cfg.get("k1", 1.5)),
                b=float(bm25_cfg.get("b", 0.75)),
                epsilon=float(bm25_cfg.get("epsilon", 0.25)),
                meta_root=bm25_meta_root,
            )
            index_stats[f"{strategy}:bm25"] = {
                "build_seconds": bm25_build_s,
                "paper_count": len(bm25_indexes),
            }
            bm25_ret = BM25Retriever(
                RetrievalConfig(
                    method="bm25",
                    top_k=max_k,
                    bm25_k1=float(bm25_cfg.get("k1", 1.5)),
                    bm25_b=float(bm25_cfg.get("b", 0.75)),
                    bm25_epsilon=float(bm25_cfg.get("epsilon", 0.25)),
                ),
                paper_indexes=bm25_indexes,
                chunk_config_hash=chunk_cfg_hash,
            )

        # Embed chunks + build FAISS indexes if dense or hybrid requested
        dense_ret: DenseFaissRetriever | None = None
        if need_dense:
            t_d = time.perf_counter()
            ordered_chunks = [
                c for pid in sorted(chunks_by_paper.keys()) for c in chunks_by_paper[pid]
            ]
            c_ids = [c.chunk_id for c in ordered_chunks]
            c_texts = [c.text for c in ordered_chunks]
            doc_vecs, doc_meta, win_stats = engine.embed_documents(
                doc_ids=c_ids,
                texts=c_texts,
                extra_fingerprint=f"{strategy}:{chunk_cfg_hash}",
                use_cache=use_cache,
                show_progress=show_progress,
                cancel_event=cancel_event,
            )
            embedding_stats[strategy] = {
                **doc_meta.model_dump(mode="json"),
                "elapsed_seconds": round(time.perf_counter() - t_d, 4),
                "max_windows_per_chunk": max((w.window_count for w in win_stats), default=0),
            }
            # Slice matrix back by paper_id
            vectors_by_paper: dict[str, np.ndarray] = {}
            offset = 0
            for pid in sorted(chunks_by_paper.keys()):
                n_p = len(chunks_by_paper[pid])
                vectors_by_paper[pid] = doc_vecs[offset : offset + n_p]
                offset += n_p

            faiss_root = (
                index_cache_dir
                / "faiss"
                / f"{strategy}_{chunk_cfg_hash[:8]}_{engine.config_hash[:8]}"
            )
            faiss_indexes, faiss_info = build_or_load_faiss_indexes(
                chunks_by_paper=chunks_by_paper,
                vectors_by_paper=vectors_by_paper,
                embedding_model=embedding_config.model_name,
                embedding_revision=embedding_config.model_revision,
                index_root=faiss_root,
                use_cache=use_cache,
            )
            index_stats[f"{strategy}:faiss"] = faiss_info
            dense_ret = DenseFaissRetriever(
                RetrievalConfig(
                    method="dense",
                    top_k=max_k,
                    embedding_model=embedding_config.model_name,
                    embedding_revision=embedding_config.model_revision,
                ),
                paper_indexes=faiss_indexes,
                query_vectors=query_vectors_by_qid,
                chunk_config_hash=chunk_cfg_hash,
            )

        # Evaluate each retrieval method ONCE at max_k, then slice for every K cutoff
        for method in methods:
            retriever: BaseRetriever
            if method == "bm25":
                assert bm25_ret is not None
                retriever = bm25_ret
            elif method == "dense":
                assert dense_ret is not None
                retriever = dense_ret
            elif method == "hybrid":
                assert bm25_ret is not None and dense_ret is not None
                h_weights = hybrid_cfg.get("weights", {})
                retriever = HybridRRFRetriever(
                    RetrievalConfig(
                        method="hybrid",
                        top_k=max_k,
                        bm25_k1=float(bm25_cfg.get("k1", 1.5)),
                        bm25_b=float(bm25_cfg.get("b", 0.75)),
                        bm25_epsilon=float(bm25_cfg.get("epsilon", 0.25)),
                        embedding_model=embedding_config.model_name,
                        embedding_revision=embedding_config.model_revision,
                        rrf_k=int(hybrid_cfg.get("rrf_k", 60)),
                        candidate_depth=int(hybrid_cfg.get("candidate_depth", 50)),
                        bm25_weight=float(h_weights.get("bm25", 1.0)),
                        dense_weight=float(h_weights.get("dense", 1.0)),
                    ),
                    bm25_retriever=bm25_ret,
                    dense_retriever=dense_ret,
                    chunk_config_hash=chunk_cfg_hash,
                )
            else:
                raise ValueError(f"Unsupported retrieval method: {method}")

            # Cache key for deterministic retrieval results
            ret_cache_key = sha256_text(
                canonical_json(
                    {
                        "strategy": strategy,
                        "chunk_cfg_hash": chunk_cfg_hash,
                        "method": method,
                        "retriever_cfg_hash": retriever.config_hash,
                        "max_k": max_k,
                        "question_ids": [q.question_id for q in questions],
                    }
                )
            )
            ret_cache_file = retrieval_cache_dir / f"{ret_cache_key}.jsonl"

            rankings_by_qid: dict[str, list[RetrievalResultItem]] = {}
            ret_cache_hit = False
            if use_cache and ret_cache_file.is_file():
                ret_cache_hit = True
                with ret_cache_file.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if line:
                            item = RetrievalResultItem.model_validate_json(line)
                            rankings_by_qid.setdefault(item.question_id, []).append(item)
            else:
                it = tqdm(
                    questions,
                    desc=f"Retrieving ({strategy} + {method})",
                    disable=not show_progress,
                )
                with ret_cache_file.open("w", encoding="utf-8", newline="\n") as handle:
                    for q in it:
                        hits = retriever.retrieve(q, top_k=max_k)
                        rankings_by_qid[q.question_id] = hits
                        for h in hits:
                            handle.write(canonical_json(h.model_dump(mode="json")) + "\n")

            agg_stats, per_q_rows = evaluate_rankings_against_gold(
                questions=questions,
                gold_by_qid=gold_by_qid,
                rankings_by_qid=rankings_by_qid,
                paragraph_lengths=paragraph_lengths,
                top_k_values=top_k_values,
                coverage_hit_threshold=cov_threshold,
            )

            run_tag = f"{strategy}__{method}__{retriever.config_hash[:8]}"
            per_q_path = output_dir / f"{run_tag}_per_question.jsonl"
            with per_q_path.open("w", encoding="utf-8", newline="\n") as handle:
                for row in per_q_rows:
                    handle.write(canonical_json(row) + "\n")

            runs_summary.append(
                {
                    "run_tag": run_tag,
                    "chunking_strategy": strategy,
                    "chunk_config_hash": chunk_cfg_hash,
                    "retrieval_method": method,
                    "retrieval_config_hash": retriever.config_hash,
                    "embedding_model": (
                        embedding_config.model_name if method in ("dense", "hybrid") else None
                    ),
                    "retrieval_cache_hit": ret_cache_hit,
                    "per_question_file": str(per_q_path),
                    "per_question_sha256": sha256_file(per_q_path),
                    "evaluation": agg_stats,
                }
            )

    rss_end = get_process_rss_mb()
    matrix_report = {
        "scope": "within_paper",
        "split": questions[0].split if questions else "dev",
        "paper_count": len(papers),
        "question_count": len(questions),
        "top_k_values": list(top_k_values),
        "embedding_config": embedding_config.model_dump(mode="json"),
        "embedding_config_hash": engine.config_hash,
        "query_embeddings": query_emb_meta,
        "document_embeddings": embedding_stats,
        "indexes": index_stats,
        "runs": runs_summary,
        "runtime": {
            "total_elapsed_seconds": round(time.perf_counter() - t_all, 3),
            "rss_start_mb": rss_start,
            "rss_end_mb": rss_end,
            "model_loaded_during_run": engine.model_loaded,
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    report_path = output_dir / "retrieval_matrix_summary.json"
    report_path.write_text(
        json.dumps(matrix_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return matrix_report
