"""Phase 7A.1: Unconstrained full-depth matched-token-budget correction & deep index validator.

Strictly offline methodological amendment:
- Removes the `top_10` candidate-depth truncation from Phase 7A's matched-token-budget analysis
  by computing complete exact within-paper FAISS rankings from existing frozen caches/indexes.
- Preserves original Phase 7A outputs untouched and writes corrected outputs to a separate
  versioned directory (`artifacts/frozen_retrieval_phase7a1_matched_budget/`).
- Provides deep integrity validation across all 720 FAISS + 144 BM25 frozen eval indexes.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from benchqa.chunking.schemas import ChunkRecord
from benchqa.chunking.stats import get_process_rss_mb
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.chunking.validation import compute_paragraph_evidence_coverage
from benchqa.config import canonical_json, sha256_file, sha256_text
from benchqa.embeddings.engine import EmbeddingEngine
from benchqa.embeddings.schemas import EmbeddingModelProfile
from benchqa.evaluation.metrics import RetrievedItem, evidence_recall_at_k
from benchqa.experiments.g1_comparison import paper_level_paired_bootstrap
from benchqa.experiments.phase7a_retrieval import (
    MATCHED_TOKEN_BUDGETS,
    _load_ranked_cache,
    pack_chunks_under_token_budget,
)
from benchqa.retrieval.dense import FaissPaperIndex
from benchqa.retrieval.evaluator import (
    find_chunk_summary_for_strategy,
    group_chunks_by_paper,
    load_chunks_from_summary,
)
from benchqa.schemas import GoldReference, PaperRecord, QuestionInput


def _sha256_chunk_ids(chunk_ids: Sequence[str]) -> str:
    return sha256_text(canonical_json(list(chunk_ids)))


def validate_frozen_indexes_deep(
    index_root: Path,
    chunk_artifacts_dir: Path,
    expected_paper_ids: set[str],
    dev_paper_ids: set[str],
    expected_models: dict[str, dict[str, object]],
    faiss_subdir: str = "faiss_eval",
) -> dict[str, object]:
    """Deep integrity audit of all frozen FAISS & BM25 indexes (not just file counts)."""
    t0 = time.perf_counter()
    errors: list[str] = []

    chunks_by_strat: dict[str, dict[str, list[ChunkRecord]]] = {}
    chunk_hash_by_strat: dict[str, str] = {}
    for strat in ("fixed_size", "section_aware", "semantic"):
        sp = find_chunk_summary_for_strategy(chunk_artifacts_dir, strat)
        c_list, c_sum = load_chunks_from_summary(sp)
        chunks_by_strat[strat] = group_chunks_by_paper(c_list)
        chunk_hash_by_strat[strat] = str(c_sum["config_hash"])

    # 1. Validate BM25 metadata
    bm25_metas = sorted((index_root / "bm25").rglob("meta.json"))
    bm25_papers: set[str] = set()
    for mp in bm25_metas:
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"BM25 unreadable meta {mp}: {exc}")
            continue
        pid = str(meta.get("paper_id", ""))
        bm25_papers.add(pid)
        if pid in dev_paper_ids:
            errors.append(f"BM25 split leakage: dev paper {pid} in eval index {mp}")
        if pid not in expected_paper_ids:
            errors.append(f"BM25 unexpected paper {pid} in {mp}")
        expected_chunks = chunks_by_strat["fixed_size"].get(pid, [])
        exp_ids = [c.chunk_id for c in expected_chunks]
        if meta.get("chunk_ids") != exp_ids:
            errors.append(f"BM25 chunk_ids mismatch for {pid}")
        if meta.get("chunk_count") != len(exp_ids):
            errors.append(f"BM25 chunk_count mismatch for {pid}")
        if meta.get("chunk_ids_sha256") != _sha256_chunk_ids(exp_ids):
            errors.append(f"BM25 chunk_ids_sha256 mismatch for {pid}")
        if meta.get("tokenizer") != "scientific_alnum_v1":
            errors.append(f"BM25 tokenizer mismatch for {pid}: {meta.get('tokenizer')}")

    if bm25_papers != expected_paper_ids:
        missing = len(expected_paper_ids - bm25_papers)
        errors.append(f"BM25 paper coverage mismatch: missing={missing}")

    # 2. Validate ALL FAISS indexes deeply (read_index, dims, ntotal, revisions, hashes, ownership)
    faiss_base = index_root / faiss_subdir
    faiss_metas = sorted(faiss_base.rglob("meta.json")) if faiss_base.is_dir() else []
    checked_sets: dict[str, int] = {}
    for mp in faiss_metas:
        set_name = mp.parent.parent.name
        checked_sets[set_name] = checked_sets.get(set_name, 0) + 1
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"FAISS unreadable meta {mp}: {exc}")
            continue
        pid = str(meta.get("paper_id", ""))
        if pid in dev_paper_ids:
            errors.append(f"FAISS split leakage: dev paper {pid} in {mp}")
        if pid not in expected_paper_ids:
            errors.append(f"FAISS unexpected paper {pid} in {mp}")
        if meta.get("index_type") != "IndexFlatIP":
            errors.append(f"FAISS unexpected index_type {meta.get('index_type')} in {mp}")

        # Determine matching strategy & model alias from directory name
        strat = next(
            (s for s in ("section_aware", "fixed_size", "semantic") if f"_{s}_" in set_name),
            None,
        )
        if strat is None:
            errors.append(f"FAISS unknown strategy dir {set_name}")
            continue
        exp_c_prefix = chunk_hash_by_strat[strat][:8]
        if not set_name.endswith(exp_c_prefix):
            errors.append(
                f"FAISS chunk hash suffix mismatch in {set_name}, expected {exp_c_prefix}"
            )

        model_name = str(meta.get("embedding_model", ""))
        model_rev = str(meta.get("embedding_revision", ""))
        exp_model = expected_models.get(model_name)
        if exp_model is None:
            errors.append(f"FAISS unexpected model {model_name} in {mp}")
        else:
            if model_rev != exp_model["revision"]:
                errors.append(f"FAISS revision mismatch for {model_name} in {mp}")
            if int(meta.get("dim", 0)) != int(exp_model["dim"]):
                errors.append(f"FAISS meta dim mismatch for {pid} in {mp}")

        expected_chunks = chunks_by_strat[strat].get(pid, [])
        exp_ids = [c.chunk_id for c in expected_chunks]
        if meta.get("chunk_ids") != exp_ids:
            errors.append(f"FAISS chunk_ids mismatch for {pid} in {set_name}")
        if meta.get("chunk_ids_sha256") != _sha256_chunk_ids(exp_ids):
            errors.append(f"FAISS chunk_ids_sha256 mismatch for {pid} in {set_name}")
        if any(not cid.startswith(f"{pid}::") for cid in meta.get("chunk_ids", [])):
            errors.append(f"FAISS cross-paper chunk ownership violation for {pid} in {set_name}")

        idx_file = mp.parent / "index.faiss"
        if not idx_file.is_file():
            errors.append(f"Missing index.faiss for {mp}")
            continue
        try:
            idx = faiss.read_index(str(idx_file))
        except Exception as exc:
            errors.append(f"FAISS unreadable binary {idx_file}: {exc}")
            continue
        if int(idx.ntotal) != len(exp_ids) or int(idx.ntotal) != int(meta.get("ntotal", -1)):
            errors.append(
                f"FAISS ntotal mismatch for {pid} in {set_name}: "
                f"idx={idx.ntotal}, meta={meta.get('ntotal')}, expected={len(exp_ids)}"
            )
        if int(idx.d) != int(meta.get("dim", -1)):
            errors.append(
                f"FAISS dim mismatch for {pid} in {set_name}: idx={idx.d}, meta={meta.get('dim')}"
            )

    return {
        "valid": len(errors) == 0,
        "bm25_index_count": len(bm25_metas),
        "faiss_index_count": len(faiss_metas),
        "faiss_sets": dict(sorted(checked_sets.items())),
        "error_count": len(errors),
        "errors_sample": errors[:25],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def run_corrected_matched_token_budget(
    papers: Sequence[PaperRecord],
    questions: Sequence[QuestionInput],
    gold_by_qid: dict[str, GoldReference],
    chunk_artifacts_dir: Path,
    minilm_profile: EmbeddingModelProfile,
    embedding_cache_dir: Path,
    index_cache_dir: Path,
    retrieval_cache_dir: Path,
    original_matched_json: Path,
    output_dir: Path,
    ref_tokenizer: TokenCounter,
    budgets: Sequence[int] = MATCHED_TOKEN_BUDGETS,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
    use_cache: bool = True,
) -> dict[str, object]:
    """Compute unconstrained full-depth within-paper matched-token-budget comparison."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    paragraph_lengths = {par.paragraph_id: len(par.text) for p in papers for par in p.paragraphs}
    original_rows = {
        (r["strategy"], int(r["nominal_token_budget"])): r
        for r in json.loads(original_matched_json.read_text(encoding="utf-8"))
    }

    emb_cfg = minilm_profile.to_embedding_config(cpu_threads=2, batch_size=16)
    engine = EmbeddingEngine(config=emb_cfg, cache_dir=embedding_cache_dir)
    q_sorted = sorted(questions, key=lambda x: (x.paper_id, x.question_id))
    # Load ONLY cached query vectors (raises if missing — zero fresh inference!)
    q_vecs, q_meta, _ = engine.embed_queries(
        [q.question_id for q in q_sorted],
        [q.question_text for q in q_sorted],
        use_cache=True,
        show_progress=False,
    )
    if not q_meta.cache_hit:
        raise RuntimeError("Expected cached MiniLM query embeddings for Phase 7A.1 audit.")
    q_vec_map = {q.question_id: q_vecs[i] for i, q in enumerate(q_sorted)}

    prefix_checks: dict[str, dict[str, object]] = {}
    corrected_rows: list[dict[str, object]] = []
    per_q_metrics: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    cache_dir_full = output_dir / "full_rankings_cache"
    cache_dir_full.mkdir(parents=True, exist_ok=True)
    full_cache_hits: dict[str, bool] = {}

    for strat in ("fixed_size", "section_aware", "semantic"):
        cid = f"{strat}__minilm_l6_v2__dense"
        sp = find_chunk_summary_for_strategy(chunk_artifacts_dir, strat)
        c_list, c_sum = load_chunks_from_summary(sp)
        c_hash = str(c_sum["config_hash"])
        grouped = group_chunks_by_paper(c_list)
        chunks_by_id = {c.chunk_id: c for c in c_list}
        orig_top10 = _load_ranked_cache(retrieval_cache_dir / f"{cid}_ranked_top10.jsonl")
        if orig_top10 is None:
            raise FileNotFoundError(f"Missing original top-10 cache for {cid}")

        full_cache_file = cache_dir_full / f"{cid}_full_rankings.jsonl"
        full_ranked = _load_ranked_cache(full_cache_file) if use_cache else None
        if full_ranked is not None:
            full_cache_hits[strat] = True
        else:
            full_cache_hits[strat] = False
            ordered = [c for pid in sorted(grouped.keys()) for c in grouped[pid]]
            d_vecs, d_meta, _ = engine.embed_documents(
                [c.chunk_id for c in ordered],
                [c.text for c in ordered],
                extra_fingerprint=f"eval:{strat}:{c_hash}",
                use_cache=True,
                show_progress=False,
            )
            if not d_meta.cache_hit:
                raise RuntimeError(f"Expected cached MiniLM doc embeddings for {strat}.")
            vecs_by_paper: dict[str, np.ndarray] = {}
            off = 0
            for pid in sorted(grouped.keys()):
                n = len(grouped[pid])
                vecs_by_paper[pid] = d_vecs[off : off + n]
                off += n
            faiss_root = index_cache_dir / "faiss_eval" / f"minilm_l6_v2_{strat}_{c_hash[:8]}"
            full_ranked = {}
            f_indexes: dict[str, FaissPaperIndex] = {}
            for pid in sorted(grouped.keys()):
                idx = FaissPaperIndex.load(
                    faiss_root / pid,
                    grouped[pid],
                    vecs_by_paper[pid],
                    emb_cfg.model_name,
                    emb_cfg.model_revision,
                )
                if idx is None:
                    raise RuntimeError(f"Missing/invalid FAISS index for {strat}/{pid}")
                f_indexes[pid] = idx
            for q in q_sorted:
                idx = f_indexes[q.paper_id]
                depth = len(grouped[q.paper_id])
                hits = idx.search(q_vec_map[q.question_id], top_k=depth)
                full_ranked[q.question_id] = (
                    [h[0].chunk_id for h in hits],
                    [float(h[1]) for h in hits],
                    0.0,
                )
            with full_cache_file.open("w", encoding="utf-8", newline="\n") as handle:
                for qid in sorted(full_ranked.keys()):
                    ids, scores, lat = full_ranked[qid]
                    handle.write(
                        canonical_json(
                            {
                                "question_id": qid,
                                "chunk_ids": ids,
                                "scores": scores,
                                "latency_ms": lat,
                            }
                        )
                        + "\n"
                    )

        # Verify exact top-10 prefix reproduction across ALL 470 eval questions
        mismatches = 0
        for q in q_sorted:
            orig_ids = orig_top10[q.question_id][0]
            new_ids = full_ranked[q.question_id][0][: len(orig_ids)]
            if orig_ids != new_ids:
                mismatches += 1
        prefix_checks[strat] = {
            "total_questions_checked": len(q_sorted),
            "top10_exact_match": mismatches == 0,
            "mismatch_count": mismatches,
        }

        # Precompute total available paper tokens for insufficient-content count
        paper_total_toks = {
            pid: sum(ref_tokenizer.count_tokens(c.text) for c in pcs)
            for pid, pcs in grouped.items()
        }

        for budget in budgets:
            recs, covs, toks_used, utils, sup_n, exc_n = [], [], [], [], [], []
            cand_exhausted = 0
            budget_stopped = 0
            insufficient_papers: set[str] = set()
            q_metrics: dict[str, dict[str, float]] = {}

            for q in q_sorted:
                gold = gold_by_qid[q.question_id]
                if not gold.is_primary_eval_eligible:
                    continue
                if paper_total_toks[q.paper_id] < budget:
                    insufficient_papers.add(q.paper_id)
                r_chunks = [chunks_by_id[x] for x in full_ranked[q.question_id][0]]
                sup, exc, used = pack_chunks_under_token_budget(r_chunks, budget, ref_tokenizer)
                if len(exc) == 0:
                    cand_exhausted += 1
                else:
                    budget_stopped += 1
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
                r_val = float(rec.value or 0.0)
                c_val = sum(cov_map.values()) / len(cov_map) if cov_map else 0.0
                recs.append(r_val)
                covs.append(c_val)
                toks_used.append(float(used))
                utils.append(used / budget)
                sup_n.append(float(len(sup)))
                exc_n.append(float(len(exc)))
                q_metrics[q.question_id] = {
                    "paper_id": q.paper_id,  # type: ignore[dict-item]
                    "recall": r_val,
                    "cov": c_val,
                }

            per_q_metrics[(strat, budget)] = q_metrics
            orig = original_rows.get((strat, budget), {})
            corrected_rows.append(
                {
                    "strategy": strat,
                    "nominal_token_budget": budget,
                    "defined_denominator": len(recs),
                    "orig_recall_top10_cap": orig.get("supplied_context_recall"),
                    "corrected_recall_full_depth": round(statistics.fmean(recs), 4),
                    "orig_cov_weighted_top10_cap": orig.get("coverage_weighted_recall"),
                    "corrected_cov_weighted_full_depth": round(statistics.fmean(covs), 4),
                    "orig_mean_tokens": orig.get("mean_supplied_tokens"),
                    "corrected_mean_tokens": round(statistics.fmean(toks_used), 1),
                    "orig_utilization": orig.get("mean_budget_utilization"),
                    "corrected_utilization": round(statistics.fmean(utils), 4),
                    "corrected_mean_supplied_chunks": round(statistics.fmean(sup_n), 2),
                    "corrected_mean_excluded_chunks": round(statistics.fmean(exc_n), 2),
                    "candidate_exhaustion_count": cand_exhausted,
                    "budget_stopped_count": budget_stopped,
                    "papers_insufficient_total_tokens": len(insufficient_papers),
                }
            )

    # Paired paper-clustered bootstrap 95% CIs (2000 resamples, seed=42)
    bootstrap: dict[str, dict[str, object]] = {}
    for budget in budgets:
        b_key = str(budget)
        bootstrap[b_key] = {}
        for sa, sb in [
            ("section_aware", "fixed_size"),
            ("semantic", "fixed_size"),
            ("semantic", "section_aware"),
        ]:
            ma = per_q_metrics[(sa, budget)]
            mb = per_q_metrics[(sb, budget)]
            qids = sorted(ma.keys())
            pids = [str(ma[q]["paper_id"]) for q in qids]
            d_rec = [ma[q]["recall"] - mb[q]["recall"] for q in qids]
            d_cov = [ma[q]["cov"] - mb[q]["cov"] for q in qids]
            bootstrap[b_key][f"{sa}_minus_{sb}"] = {
                "supplied_context_recall": paper_level_paired_bootstrap(
                    pids, d_rec, bootstrap_resamples, 0.95, seed
                ),
                "coverage_weighted_recall": paper_level_paired_bootstrap(
                    pids, d_cov, bootstrap_resamples, 0.95, seed
                ),
            }

    csv_path = output_dir / "corrected_matched_token_budget.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(corrected_rows[0].keys()))
        w.writeheader()
        w.writerows(corrected_rows)
    (output_dir / "corrected_matched_token_budget.json").write_text(
        json.dumps(corrected_rows, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "corrected_bootstrap.json").write_text(
        json.dumps(bootstrap, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "phase": "phase7a1_post_execution_methodological_amendment",
        "note": (
            "Post-execution amendment removing top_10 candidate-depth truncation from the "
            "matched-context-token-budget comparison only. Not part of original pre-registration."
        ),
        "full_rankings_cache_hits": full_cache_hits,
        "top10_prefix_checks": prefix_checks,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "peak_process_rss_mb": get_process_rss_mb(),
        "artifact_hashes": {
            "corrected_csv": sha256_file(csv_path),
            "corrected_bootstrap_json": sha256_file(output_dir / "corrected_bootstrap.json"),
        },
        "created_at": datetime.now(UTC).isoformat(),
    }
    (output_dir / "amendment_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "manifest": manifest,
        "corrected_rows": corrected_rows,
        "bootstrap": bootstrap,
    }
