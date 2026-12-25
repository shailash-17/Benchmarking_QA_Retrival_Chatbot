"""Controlled single-factor multi-embedding comparison & paper-level paired bootstrap stats."""

from __future__ import annotations

import json
import re
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from benchqa.chunking.stats import get_process_memory_mb
from benchqa.config import canonical_json, sha256_file
from benchqa.embeddings.engine import EmbeddingEngine
from benchqa.embeddings.schemas import EmbeddingModelProfile
from benchqa.embeddings.windowing import l2_normalize
from benchqa.retrieval.dense import DenseFaissRetriever, FaissPaperIndex
from benchqa.retrieval.evaluator import (
    evaluate_rankings_against_gold,
    group_chunks_by_paper,
    load_chunks_from_summary,
)
from benchqa.retrieval.schemas import RetrievalConfig, RetrievalResultItem
from benchqa.schemas import GoldReference, PaperRecord, QuestionInput


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


def paired_paper_bootstrap(
    rows_a: Sequence[dict[str, object]],
    rows_b: Sequence[dict[str, object]],
    metric_key: str,
    k: int,
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, object]:
    """Compare model B minus model A on identical eligible questions using paper-level bootstrap.

    Resampling papers with replacement accounts for intra-paper correlation across questions
    belonging to the same scientific paper.
    """
    ks = str(k)
    map_a = {str(r["question_id"]): r for r in rows_a}
    map_b = {str(r["question_id"]): r for r in rows_b}
    common_qids = sorted(set(map_a.keys()) & set(map_b.keys()))

    diffs_by_paper: dict[str, list[float]] = defaultdict(list)
    vals_a: list[float] = []
    vals_b: list[float] = []
    improved = 0
    worsened = 0
    unchanged = 0
    eps = 1e-12

    for qid in common_qids:
        ra, rb = map_a[qid], map_b[qid]
        if not (ra.get("is_primary_eval_eligible") and rb.get("is_primary_eval_eligible")):
            continue
        ma = ra["metrics_by_k"][ks]  # type: ignore[index]
        mb = rb["metrics_by_k"][ks]  # type: ignore[index]
        if not (ma.get("defined") and mb.get("defined")):
            continue
        va = float(ma[metric_key])
        vb = float(mb[metric_key])
        diff = vb - va
        vals_a.append(va)
        vals_b.append(vb)
        diffs_by_paper[str(ra["paper_id"])].append(diff)
        if diff > eps:
            improved += 1
        elif diff < -eps:
            worsened += 1
        else:
            unchanged += 1

    if not vals_a:
        return {
            "metric": metric_key,
            "k": k,
            "question_count": 0,
            "paper_count": 0,
            "mean_a": None,
            "mean_b": None,
            "mean_diff_b_minus_a": None,
            "ci_low": None,
            "ci_high": None,
            "improved": 0,
            "worsened": 0,
            "unchanged": 0,
        }

    mean_a = statistics.fmean(vals_a)
    mean_b = statistics.fmean(vals_b)
    mean_diff = mean_b - mean_a

    # Cluster bootstrap over papers
    paper_keys = sorted(diffs_by_paper.keys())
    paper_sums = np.asarray([sum(diffs_by_paper[p]) for p in paper_keys], dtype=np.float64)
    paper_counts = np.asarray([len(diffs_by_paper[p]) for p in paper_keys], dtype=np.float64)
    n_papers = len(paper_keys)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    for b_idx in range(n_resamples):
        sampled = rng.integers(0, n_papers, size=n_papers)
        boot_means[b_idx] = paper_sums[sampled].sum() / paper_counts[sampled].sum()

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "metric": metric_key,
        "k": k,
        "question_count": len(vals_a),
        "paper_count": n_papers,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff_b_minus_a": round(mean_diff, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "confidence_level": confidence_level,
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "improved": improved,
        "worsened": worsened,
        "unchanged": unchanged,
    }


def _verify_faiss_vs_numpy_sample(
    faiss_idx: FaissPaperIndex,
    query_vec: np.ndarray,
    top_k: int = 10,
) -> dict[str, object]:
    """Verify exact FAISS IndexFlatIP rankings against independent NumPy cosine similarity."""
    f_hits = faiss_idx.search(query_vec, top_k=top_k)
    q = l2_normalize(query_vec)
    scores = faiss_idx.vectors @ q
    expected = sorted(
        zip([c.chunk_id for c in faiss_idx.chunks], [float(s) for s in scores], strict=True),
        key=lambda x: (-round(x[1], 7), x[0]),
    )[:top_k]
    ids_match = [c.chunk_id for c, _ in f_hits] == [cid for cid, _ in expected]
    max_score_diff = (
        max(abs(s - es) for (_, s), (_, es) in zip(f_hits, expected, strict=True))
        if f_hits
        else 0.0
    )
    return {"ids_match": ids_match, "max_score_diff": round(float(max_score_diff), 8)}


def run_embedding_model_comparison(
    profiles: Sequence[EmbeddingModelProfile],
    papers: Sequence[PaperRecord],
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    chunk_summary_path: Path,
    embedding_cache_dir: Path,
    index_cache_dir: Path,
    output_dir: Path,
    top_k_values: Sequence[int] = (3, 5, 8, 10),
    coverage_hit_threshold: float = 0.50,
    cpu_threads: int = 2,
    batch_size: int = 16,
    bootstrap_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
    embedding_version: str = "1.1.0",
    use_cache: bool = True,
    show_progress: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict[str, object]:
    """Run controlled single-factor dense retrieval comparison strictly one model at a time."""
    t_all = time.perf_counter()
    mem_start = get_process_memory_mb()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_chunks, chunk_summary = load_chunks_from_summary(chunk_summary_path)
    chunk_cfg_hash = str(chunk_summary["config_hash"])
    allowed_pids = {p.paper_id for p in papers}
    fixed_chunks = [c for c in all_chunks if c.paper_id in allowed_pids]
    chunks_by_paper = group_chunks_by_paper(fixed_chunks)
    ordered_chunks = [c for pid in sorted(chunks_by_paper.keys()) for c in chunks_by_paper[pid]]
    doc_ids = [c.chunk_id for c in ordered_chunks]
    doc_texts = [c.text for c in ordered_chunks]
    q_ids = [q.question_id for q in questions]
    q_texts = [q.question_text for q in questions]
    paragraph_lengths = {par.paragraph_id: len(par.text) for p in papers for par in p.paragraphs}
    max_k = max(top_k_values)

    model_results: list[dict[str, object]] = []
    rows_by_alias: dict[str, list[dict[str, object]]] = {}

    for profile in profiles:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Embedding comparison cancelled gracefully.")

        emb_cfg = profile.to_embedding_config(
            embedding_version=embedding_version,
            cpu_threads=cpu_threads,
            batch_size=batch_size,
        )
        engine = EmbeddingEngine(config=emb_cfg, cache_dir=embedding_cache_dir)
        model_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", profile.model_name)

        try:
            # 1. Document embeddings
            t_doc = time.perf_counter()
            doc_vecs, doc_meta, doc_win_stats = engine.embed_documents(
                doc_ids=doc_ids,
                texts=doc_texts,
                extra_fingerprint=f"fixed_size:{chunk_cfg_hash}",
                use_cache=use_cache,
                show_progress=show_progress,
                cancel_event=cancel_event,
            )
            doc_embed_s = round(time.perf_counter() - t_doc, 4)

            # Validate vector norms & finiteness
            doc_norms = np.linalg.norm(doc_vecs, axis=1)
            doc_norm_ok = bool(np.allclose(doc_norms, 1.0, atol=1e-4))
            doc_finite_ok = bool(np.isfinite(doc_vecs).all())

            # 2. Query embeddings (measure per-query end-to-end latency separately too)
            t_q = time.perf_counter()
            q_vecs, q_meta, q_win_stats = engine.embed_queries(
                query_ids=q_ids,
                texts=q_texts,
                extra_fingerprint=f"{profile.alias}:{len(q_ids)}",
                use_cache=use_cache,
                show_progress=show_progress,
                cancel_event=cancel_event,
            )
            query_embed_s = round(time.perf_counter() - t_q, 4)
            q_norms = np.linalg.norm(q_vecs, axis=1)
            q_norm_ok = bool(np.allclose(q_norms, 1.0, atol=1e-4))
            q_vec_map = {qid: vec for qid, vec in zip(q_ids, q_vecs, strict=True)}

            # Per-query amortized embed time (explicitly documented as batch-amortized)
            avg_q_embed_ms = (query_embed_s * 1000.0) / max(1, len(q_ids))

            # 3. Build model-isolated FAISS indexes (measure build vs reload time)
            idx_key = (
                f"{model_slug}_{profile.model_revision[:8]}"
                f"_{chunk_cfg_hash[:8]}_{engine.config_hash[:8]}"
            )
            faiss_root = index_cache_dir / "faiss_models" / idx_key
            vectors_by_paper: dict[str, np.ndarray] = {}
            offset = 0
            for pid in sorted(chunks_by_paper.keys()):
                n_p = len(chunks_by_paper[pid])
                vectors_by_paper[pid] = doc_vecs[offset : offset + n_p]
                offset += n_p

            t_build = time.perf_counter()
            faiss_indexes: dict[str, FaissPaperIndex] = {}
            idx_hits = 0
            idx_misses = 0
            for pid in sorted(chunks_by_paper.keys()):
                p_dir = faiss_root / pid
                loaded = (
                    FaissPaperIndex.load(
                        p_dir,
                        chunks_by_paper[pid],
                        vectors_by_paper[pid],
                        profile.model_name,
                        profile.model_revision,
                    )
                    if use_cache
                    else None
                )
                if loaded is not None:
                    idx_hits += 1
                    faiss_indexes[pid] = loaded
                else:
                    idx_misses += 1
                    built = FaissPaperIndex(
                        pid,
                        chunks_by_paper[pid],
                        vectors_by_paper[pid],
                        profile.model_name,
                        profile.model_revision,
                    )
                    built.save(p_dir)
                    faiss_indexes[pid] = built
            index_build_s = round(time.perf_counter() - t_build, 4)

            # Measure clean index reload time across all 36 papers
            t_load = time.perf_counter()
            for pid in sorted(chunks_by_paper.keys()):
                reloaded = FaissPaperIndex.load(
                    faiss_root / pid,
                    chunks_by_paper[pid],
                    vectors_by_paper[pid],
                    profile.model_name,
                    profile.model_revision,
                )
                if reloaded is None:
                    raise RuntimeError(f"Failed to reload persisted FAISS index for {pid}.")
            index_load_s = round(time.perf_counter() - t_load, 4)

            # Independent NumPy cosine equivalence check on first eligible question
            sample_q = questions[0]
            numpy_check = _verify_faiss_vs_numpy_sample(
                faiss_indexes[sample_q.paper_id], q_vec_map[sample_q.question_id], top_k=max_k
            )

            # 4. Exact dense retrieval for every dev question (Zone 1 QuestionInput only)
            retriever = DenseFaissRetriever(
                RetrievalConfig(
                    method="dense",
                    top_k=max_k,
                    embedding_model=profile.model_name,
                    embedding_revision=profile.model_revision,
                ),
                paper_indexes=faiss_indexes,
                query_vectors=q_vec_map,
                chunk_config_hash=chunk_cfg_hash,
            )
            rankings_by_qid: dict[str, list[RetrievalResultItem]] = {}
            search_latencies_ms: list[float] = []
            for q in questions:
                hits = retriever.retrieve(q, top_k=max_k)
                rankings_by_qid[q.question_id] = hits
                search_latencies_ms.append(hits[0].latency_ms if hits else 0.0)

            eval_stats, per_q_rows = evaluate_rankings_against_gold(
                questions=questions,
                gold_by_qid=gold_by_qid,
                rankings_by_qid=rankings_by_qid,
                paragraph_lengths=paragraph_lengths,
                top_k_values=top_k_values,
                coverage_hit_threshold=coverage_hit_threshold,
            )

            # Measure end-to-end latency = query embed (amortized) + search-only latency
            mean_search_ms = statistics.fmean(search_latencies_ms) if search_latencies_ms else 0.0
            e2e_latencies = [avg_q_embed_ms + s for s in search_latencies_ms]

            per_q_path = (
                output_dir / f"{profile.alias}__{engine.config_hash[:8]}_per_question.jsonl"
            )
            with per_q_path.open("w", encoding="utf-8", newline="\n") as handle:
                for row in per_q_rows:
                    handle.write(canonical_json(row) + "\n")

            # Disk usage per model
            emb_dir = embedding_cache_dir / f"{model_slug}_{profile.model_revision[:8]}"
            mem_after = get_process_memory_mb()

            model_results.append(
                {
                    "profile": profile.model_dump(mode="json"),
                    "embedding_config_hash": engine.config_hash,
                    "chunk_config_hash": chunk_cfg_hash,
                    "validation": {
                        "doc_norm_ok": doc_norm_ok,
                        "doc_finite_ok": doc_finite_ok,
                        "query_norm_ok": q_norm_ok,
                        "all_doc_tokens_covered": doc_meta.all_tokens_covered,
                        "all_query_tokens_covered": q_meta.all_tokens_covered,
                        "faiss_vs_numpy_check": numpy_check,
                    },
                    "windowing": {
                        "doc_item_count": doc_meta.item_count,
                        "doc_windowed_count": doc_meta.windowed_item_count,
                        "doc_total_windows": doc_meta.total_windows_encoded,
                        "doc_max_windows": max((w.window_count for w in doc_win_stats), default=0),
                        "doc_total_model_tokens": doc_meta.total_content_tokens,
                        "query_item_count": q_meta.item_count,
                        "query_windowed_count": q_meta.windowed_item_count,
                        "query_total_windows": q_meta.total_windows_encoded,
                        "query_total_model_tokens": q_meta.total_content_tokens,
                    },
                    "cache": {
                        "doc_embedding_cache_hit": doc_meta.cache_hit,
                        "query_embedding_cache_hit": q_meta.cache_hit,
                        "faiss_index_cache_hits": idx_hits,
                        "faiss_index_cache_misses": idx_misses,
                    },
                    "timing": {
                        "doc_embed_seconds": doc_embed_s,
                        "query_embed_seconds": query_embed_s,
                        "index_build_seconds": index_build_s,
                        "index_load_seconds": index_load_s,
                        "search_only_latency_ms": {
                            "mean": round(mean_search_ms, 4),
                            "median": round(statistics.median(search_latencies_ms), 4),
                            "p95": round(float(np.percentile(search_latencies_ms, 95)), 4),
                        },
                        "end_to_end_latency_ms": {
                            "note": "batch-amortized query embedding ms + search-only ms",
                            "mean": round(statistics.fmean(e2e_latencies), 4),
                            "median": round(statistics.median(e2e_latencies), 4),
                            "p95": round(float(np.percentile(e2e_latencies, 95)), 4),
                        },
                    },
                    "storage_mb": {
                        "embedding_cache_mb": _dir_size_mb(emb_dir),
                        "faiss_index_mb": _dir_size_mb(faiss_root),
                    },
                    "memory_mb": mem_after,
                    "per_question_file": str(per_q_path),
                    "per_question_sha256": sha256_file(per_q_path),
                    "evaluation": eval_stats,
                }
            )
            rows_by_alias[profile.alias] = per_q_rows
        finally:
            # Strictly unload model before loading the next one
            engine.unload()

    # Paired paper-level bootstrap comparisons across every model pair
    pairwise: list[dict[str, object]] = []
    aliases = [p.alias for p in profiles]
    for i in range(len(aliases)):
        for j in range(i + 1, len(aliases)):
            a, b = aliases[i], aliases[j]
            pair_entry: dict[str, object] = {"model_a": a, "model_b": b, "comparisons": []}
            for k in top_k_values:
                for metric_key in ("recall_at_k", "mrr_at_k", "coverage_weighted_recall_at_k"):
                    pair_entry["comparisons"].append(  # type: ignore[attr-defined]
                        paired_paper_bootstrap(
                            rows_a=rows_by_alias[a],
                            rows_b=rows_by_alias[b],
                            metric_key=metric_key,
                            k=k,
                            n_resamples=bootstrap_resamples,
                            confidence_level=confidence_level,
                            seed=seed,
                        )
                    )
            pairwise.append(pair_entry)

    report = {
        "phase": "phase4_multi_embedding_comparison",
        "split": questions[0].split if questions else "dev",
        "chunk_strategy": chunk_summary["strategy"],
        "chunk_config_hash": chunk_cfg_hash,
        "chunk_file_sha256": chunk_summary["output_chunks_sha256"],
        "chunk_count": len(ordered_chunks),
        "paper_count": len(papers),
        "question_count": len(questions),
        "retrieval_scope": "within_paper",
        "retrieval_backend": "faiss_cpu_IndexFlatIP",
        "top_k_values": list(top_k_values),
        "seed": seed,
        "models": model_results,
        "pairwise_comparisons": pairwise,
        "runtime": {
            "total_elapsed_seconds": round(time.perf_counter() - t_all, 3),
            "memory_start_mb": mem_start,
            "memory_end_mb": get_process_memory_mb(),
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    report_path = output_dir / "embedding_comparison_summary.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report
