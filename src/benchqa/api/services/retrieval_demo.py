"""Lazy, CPU-only, concurrency-bounded local retrieval demo over `dev` papers ONLY.

Strict safeguards:
- Restricts queries strictly to `split == "dev"` papers (rejects frozen `eval` paper IDs).
- Zero gold answer or gold evidence access.
- Zero cloud API calls; sets `HF_HUB_OFFLINE=1` so models are NEVER downloaded silently.
- Lazy single-model loading (unloads previous model before switching embedding models).
- Concurrency bounded by a threading lock (`max_concurrent_retrievals = 1`).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from benchqa.api.config import ApiSettings
from benchqa.api.errors import ApiError
from benchqa.api.schemas import DemoRetrieveRequest, DemoRetrieveResponse, RetrievedChunkDTO
from benchqa.api.services.artifacts import ResearchArtifactService
from benchqa.chunking.schemas import ChunkRecord


class LocalRetrievalDemoService:
    """Thread-safe lazy retrieval engine over persisted `dev` BM25 & FAISS indexes."""

    def __init__(self, settings: ApiSettings, artifacts: ResearchArtifactService) -> None:
        self._settings = settings
        self._artifacts = artifacts
        self._lock = threading.Lock()
        self._chunks_by_strat: dict[str, dict[str, list[ChunkRecord]]] = {}
        self._chunk_hash_by_strat: dict[str, str] = {}
        self._bm25_meta_by_strat: dict[str, Path] = {}
        self._active_model_alias: str | None = None
        self._active_engine: object | None = None

    def _ensure_dev_paper(self, paper_id: str) -> None:
        papers = self._artifacts.get_papers()
        paper = papers.get(paper_id)
        if paper is None:
            raise ApiError(404, "paper_not_found", f"Paper '{paper_id}' was not found.")
        if paper.get("split") != "dev":
            raise ApiError(
                403,
                "frozen_paper_restricted",
                "Interactive demo is strictly restricted to development ('dev') papers.",
            )

    def _load_strategy_chunks(self, strategy: str) -> tuple[dict[str, list[ChunkRecord]], str]:
        if strategy in self._chunks_by_strat:
            return self._chunks_by_strat[strategy], self._chunk_hash_by_strat[strategy]
        c_dir = self._settings.chunk_dev_dir
        matches = sorted(c_dir.glob(f"{strategy}_*_summary.json"))
        if not matches:
            raise ApiError(
                503,
                "chunks_missing",
                f"Development chunks for strategy '{strategy}' are unavailable.",
            )
        summary = json.loads(matches[0].read_text(encoding="utf-8"))
        c_hash = str(summary["config_hash"])
        c_file = Path(str(summary["output_chunks_file"]))
        if not c_file.is_file():
            c_file = c_dir / c_file.name
        if not c_file.is_file():
            raise ApiError(503, "chunks_missing", f"Chunk JSONL missing for '{strategy}'.")
        grouped: dict[str, list[ChunkRecord]] = {}
        with c_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = ChunkRecord.model_validate_json(line)
                    grouped.setdefault(rec.paper_id, []).append(rec)
        for pid in grouped:
            grouped[pid].sort(key=lambda r: r.chunk_order)
        self._chunks_by_strat[strategy] = grouped
        self._chunk_hash_by_strat[strategy] = c_hash
        return grouped, c_hash

    def _get_engine(self, alias: str) -> tuple[object, float]:
        t0 = time.perf_counter()
        if (
            self._active_model_alias == alias
            and self._active_engine is not None
            and bool(getattr(self._active_engine, "model_loaded", True))
        ):
            return self._active_engine, 0.0
        # Unload any previously active model so two models are never in RAM together
        if self._active_engine is not None:
            unload = getattr(self._active_engine, "unload", None)
            if callable(unload):
                unload()
            self._active_engine = None
            self._active_model_alias = None

        os.environ["HF_HOME"] = str(self._settings.hf_cache_dir)
        os.environ["HF_HUB_OFFLINE"] = "1"
        from benchqa.embeddings.engine import EmbeddingEngine, load_model_profiles

        profiles, _ = load_model_profiles(
            self._settings.repo_root / "configs" / "embedding_models.yaml"
        )
        if alias not in profiles:
            raise ApiError(
                400, "unsupported_embedding_model", f"Unsupported embedding model '{alias}'."
            )
        emb_cfg = profiles[alias].to_embedding_config(
            cpu_threads=self._settings.cpu_threads, batch_size=16
        )
        engine = EmbeddingEngine(
            config=emb_cfg, cache_dir=self._settings.repo_root / "cache" / "embeddings"
        )
        # Initialize tokenizer & SentenceTransformer weights now so cold load is timed
        # under model_load_latency_ms rather than leaking into query embedding / search.
        engine.ensure_loaded()
        self._active_engine = engine
        self._active_model_alias = alias
        return engine, round((time.perf_counter() - t0) * 1000.0, 3)

    def _find_faiss_paper_dir(
        self, strategy: str, c_hash: str, model_alias: str, paper_id: str
    ) -> Path:
        # Check Phase 3 default layout (`faiss/`) for MiniLM, then Phase 4 layout (`faiss_models/`)
        c8 = c_hash[:8]
        if model_alias == "minilm_l6_v2":
            base = self._settings.index_dev_dir / "faiss"
            if base.is_dir():
                for sd in sorted(base.iterdir()):
                    cand = sd / paper_id
                    if sd.name.startswith(f"{strategy}_{c8}_") and (cand / "index.faiss").is_file():
                        return cand
        fm = self._settings.index_dev_dir / "faiss_models"
        if fm.is_dir() and strategy == "fixed_size":
            token = model_alias.replace("_", "-").split("-")[0]
            for sd in sorted(fm.iterdir()):
                cand = sd / paper_id
                if token in sd.name.lower() and c8 in sd.name and (cand / "index.faiss").is_file():
                    return cand
        raise ApiError(
            400,
            "index_unavailable",
            f"No persisted dev FAISS index for strategy='{strategy}', "
            f"embedding_model='{model_alias}', paper_id='{paper_id}'.",
        )

    def retrieve(self, req: DemoRetrieveRequest) -> DemoRetrieveResponse:
        """Execute a single bounded local retrieval request over a `dev` paper."""
        self._ensure_dev_paper(req.paper_id)
        t_total = time.perf_counter()
        t_q = time.perf_counter()
        if not self._lock.acquire(timeout=self._settings.retrieval_timeout_seconds):
            raise ApiError(
                429,
                "retrieval_busy",
                "Local retrieval worker is busy; please retry shortly.",
            )
        queue_wait_ms = round((time.perf_counter() - t_q) * 1000.0, 3)
        try:
            grouped, c_hash = self._load_strategy_chunks(req.strategy)
            paper_chunks = grouped.get(req.paper_id)
            if not paper_chunks:
                raise ApiError(
                    404,
                    "paper_chunks_missing",
                    f"No chunks found for dev paper '{req.paper_id}' ({req.strategy}).",
                )
            model_load_ms = 0.0
            query_embedding_ms = 0.0
            index_load_ms = 0.0
            search_ms = 0.0
            hits: list[tuple[ChunkRecord, float]] = []
            emb_label: str | None = None
            score_type: str
            score_note: str

            if req.method == "bm25":
                from benchqa.retrieval.bm25 import BM25PaperIndex

                t_idx = time.perf_counter()
                bm_idx = BM25PaperIndex(req.paper_id, paper_chunks)
                index_load_ms = round((time.perf_counter() - t_idx) * 1000.0, 3)

                t_s = time.perf_counter()
                hits = bm_idx.search(req.query, top_k=req.top_k)
                search_ms = round((time.perf_counter() - t_s) * 1000.0, 3)
                score_type = "bm25"
                score_note = "BM25 lexical score (unbounded; not a probability)."
            else:
                import faiss  # noqa: F401
                import numpy as np

                emb_label = req.embedding_model
                f_dir = self._find_faiss_paper_dir(
                    req.strategy, c_hash, req.embedding_model, req.paper_id
                )
                engine, model_load_ms = self._get_engine(req.embedding_model)

                t_emb = time.perf_counter()
                q_vecs, _, _ = engine.embed_queries(  # type: ignore[attr-defined]
                    ["__api_demo__"], [req.query], use_cache=False, show_progress=False
                )
                query_embedding_ms = round((time.perf_counter() - t_emb) * 1000.0, 3)

                t_idx = time.perf_counter()
                idx = faiss.read_index(str(f_dir / "index.faiss"))
                meta = json.loads((f_dir / "meta.json").read_text(encoding="utf-8"))
                chunk_map = {c.chunk_id: c for c in paper_chunks}
                c_ids = [str(cid) for cid in meta["chunk_ids"]]
                q_vec = np.asarray(q_vecs[0:1], dtype=np.float32)

                if req.method == "dense":
                    index_load_ms = round((time.perf_counter() - t_idx) * 1000.0, 3)
                    t_s = time.perf_counter()
                    k_eff = min(req.top_k, idx.ntotal)
                    scores, idxs = idx.search(q_vec, k_eff)
                    dense_hits = [
                        (chunk_map[c_ids[int(i)]], float(s))
                        for s, i in zip(scores[0], idxs[0], strict=True)
                        if int(i) >= 0 and c_ids[int(i)] in chunk_map
                    ]
                    hits = dense_hits
                    search_ms = round((time.perf_counter() - t_s) * 1000.0, 3)
                    score_type = "cosine_similarity"
                    score_note = (
                        "Exact FAISS IndexFlatIP cosine similarity on L2-normalized vectors."
                    )
                else:
                    from benchqa.retrieval.bm25 import BM25PaperIndex

                    bm_idx = BM25PaperIndex(req.paper_id, paper_chunks)
                    index_load_ms = round((time.perf_counter() - t_idx) * 1000.0, 3)

                    t_s = time.perf_counter()
                    depth = min(50, len(paper_chunks))
                    bm_hits = bm_idx.search(req.query, top_k=depth)
                    d_scores, d_idxs = idx.search(q_vec, min(depth, idx.ntotal))
                    dn_hits = [
                        (chunk_map[c_ids[int(i)]], float(s))
                        for s, i in zip(d_scores[0], d_idxs[0], strict=True)
                        if int(i) >= 0 and c_ids[int(i)] in chunk_map
                    ]
                    rrf_k = 60
                    rrf_scores: dict[str, float] = {}
                    for rk, (ch, _) in enumerate(bm_hits, start=1):
                        rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (
                            rrf_k + rk
                        )
                    for rk, (ch, _) in enumerate(dn_hits, start=1):
                        rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (
                            rrf_k + rk
                        )
                    ordered = sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))[: req.top_k]
                    hits = [(chunk_map[cid], float(sc)) for cid, sc in ordered]
                    search_ms = round((time.perf_counter() - t_s) * 1000.0, 3)
                    score_type = "rrf_rank_fusion"
                    score_note = (
                        "Reciprocal Rank Fusion (k=60) score; not comparable to cosine/BM25."
                    )

            dtos = [
                RetrievedChunkDTO(
                    rank=rk,
                    chunk_id=ch.chunk_id,
                    section_path=ch.section_path,
                    source_paragraph_ids=list(ch.source_paragraph_ids),
                    text=ch.text,
                    score=round(float(sc), 6),
                    score_type=score_type,  # type: ignore[arg-type]
                    token_count=ch.token_count,
                )
                for rk, (ch, sc) in enumerate(hits, start=1)
            ]
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 3)
            return DemoRetrieveResponse(
                paper_id=req.paper_id,
                strategy=req.strategy,
                method=req.method,
                embedding_model=emb_label,
                top_k=req.top_k,
                score_note=score_note,
                context_tokens_total=sum(d.token_count for d in dtos),
                queue_wait_latency_ms=queue_wait_ms,
                model_load_latency_ms=model_load_ms,
                query_embedding_latency_ms=query_embedding_ms,
                index_load_latency_ms=index_load_ms,
                search_latency_ms=search_ms,
                end_to_end_latency_ms=total_ms,
                chunks=dtos,
            )
        finally:
            self._lock.release()
