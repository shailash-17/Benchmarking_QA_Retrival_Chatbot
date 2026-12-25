"""Hybrid retrieval using deterministic Reciprocal Rank Fusion (RRF).

Formula:
    RRF(d) = sum_{m in methods} weight_m / (rrf_k + rank_m(d))

Raw BM25 scores and cosine similarity scores are never added directly; only rank-based
reciprocal fusion is used to keep heterogeneous score scales strictly comparable.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from benchqa.retrieval.base import BaseRetriever, compute_retrieval_config_hash
from benchqa.retrieval.schemas import ComponentRank, RetrievalConfig, RetrievalResultItem
from benchqa.schemas import QuestionInput


def reciprocal_rank_fusion(
    rankings: dict[str, Sequence[RetrievalResultItem]],
    rrf_k: int = 60,
    weights: dict[str, float] | None = None,
    top_k: int = 10,
) -> list[tuple[RetrievalResultItem, float, list[ComponentRank]]]:
    """Fuse multiple ranked retrieval lists deterministically with duplicate removal."""
    if rrf_k < 1:
        raise ValueError(f"rrf_k must be >= 1, got {rrf_k}")
    if top_k <= 0:
        return []

    w_map = weights or {m: 1.0 for m in rankings}
    fused_scores: dict[str, float] = {}
    exemplars: dict[str, RetrievalResultItem] = {}
    component_map: dict[str, list[ComponentRank]] = {}

    for method_name in sorted(rankings.keys()):
        weight = w_map.get(method_name, 1.0)
        seen_in_method: set[str] = set()
        for item in sorted(rankings[method_name], key=lambda x: (x.rank, x.chunk_id)):
            cid = item.chunk_id
            if cid in seen_in_method:
                continue
            seen_in_method.add(cid)
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (weight / (rrf_k + item.rank))
            if cid not in exemplars:
                exemplars[cid] = item
            component_map.setdefault(cid, []).append(
                ComponentRank(
                    method=method_name,  # type: ignore[arg-type]
                    rank=item.rank,
                    score=item.score,
                )
            )

    ordered = sorted(
        fused_scores.keys(),
        key=lambda cid: (-round(fused_scores[cid], 12), cid),
    )[:top_k]
    return [(exemplars[cid], fused_scores[cid], component_map[cid]) for cid in ordered]


class HybridRRFRetriever(BaseRetriever):
    """Combines genuine BM25 and FAISS dense rankings using Reciprocal Rank Fusion."""

    def __init__(
        self,
        config: RetrievalConfig,
        bm25_retriever: BaseRetriever,
        dense_retriever: BaseRetriever,
        chunk_config_hash: str = "",
    ) -> None:
        if config.method != "hybrid":
            raise ValueError(f"HybridRRFRetriever requires method='hybrid', got {config.method}")
        super().__init__(config, compute_retrieval_config_hash(config, chunk_config_hash))
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever

    def retrieve(
        self,
        question: QuestionInput,
        top_k: int | None = None,
    ) -> list[RetrievalResultItem]:
        k = self.config.top_k if top_k is None else top_k
        if k <= 0:
            return []
        depth = max(self.config.candidate_depth, k)

        t0 = time.perf_counter()
        bm25_hits = self.bm25_retriever.retrieve(question, top_k=depth)
        dense_hits = self.dense_retriever.retrieve(question, top_k=depth)
        fused = reciprocal_rank_fusion(
            rankings={"bm25": bm25_hits, "dense": dense_hits},
            rrf_k=self.config.rrf_k,
            weights={"bm25": self.config.bm25_weight, "dense": self.config.dense_weight},
            top_k=k,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        results: list[RetrievalResultItem] = []
        for rank, (item, rrf_score, comp_ranks) in enumerate(fused, start=1):
            assert item.paper_id == question.paper_id
            results.append(
                RetrievalResultItem(
                    question_id=question.question_id,
                    paper_id=question.paper_id,
                    chunk_id=item.chunk_id,
                    rank=rank,
                    score=rrf_score,
                    retrieval_method="hybrid",
                    chunking_strategy=item.chunking_strategy,
                    embedding_model=self.config.embedding_model,
                    config_hash=self.config_hash,
                    text=item.text,
                    source_paragraph_ids=list(item.source_paragraph_ids),
                    source_spans=list(item.source_spans),
                    latency_ms=latency_ms,
                    token_count=item.token_count,
                    component_ranks=comp_ranks,
                )
            )
        return results
