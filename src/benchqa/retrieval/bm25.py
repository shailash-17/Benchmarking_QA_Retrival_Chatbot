"""Sparse BM25 retriever using `rank-bm25` with scientific-text tokenization."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from rank_bm25 import BM25Okapi

from benchqa.chunking.schemas import ChunkRecord
from benchqa.config import canonical_json, sha256_text
from benchqa.retrieval.base import BaseRetriever, compute_retrieval_config_hash
from benchqa.retrieval.schemas import RetrievalConfig, RetrievalResultItem
from benchqa.schemas import QuestionInput

# Preserves hyphenated terms, alphanumeric model/dataset identifiers (e.g., F1, BERT-base, BLEU-4)
_SCIENTIFIC_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize_scientific_text(text: str) -> list[str]:
    """Deterministic lowercase scientific-text tokenizer for BM25."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []
    for match in _SCIENTIFIC_TOKEN_RE.finditer(lowered):
        tok = match.group(0)
        tokens.append(tok)
        # Also index constituent parts of hyphenated terms for partial recall
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class BM25PaperIndex:
    """Within-paper BM25Okapi index with deterministic tie-breaking and metadata persistence."""

    def __init__(
        self,
        paper_id: str,
        chunks: Sequence[ChunkRecord],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self.paper_id = paper_id
        self.chunks = sorted(chunks, key=lambda c: c.chunk_id)
        for chunk in self.chunks:
            if chunk.paper_id != paper_id:
                raise ValueError(
                    f"Cross-paper chunk {chunk.chunk_id} ({chunk.paper_id}) in index for {paper_id}"
                )
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.tokenized_corpus = [tokenize_scientific_text(c.text) for c in self.chunks]
        self._bm25 = (
            BM25Okapi(self.tokenized_corpus, k1=k1, b=b, epsilon=epsilon)
            if self.chunks and any(self.tokenized_corpus)
            else None
        )

    @property
    def chunk_ids_sha256(self) -> str:
        return sha256_text(canonical_json([c.chunk_id for c in self.chunks]))

    def save_metadata(self, meta_path: Path) -> None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "paper_id": self.paper_id,
            "chunk_count": len(self.chunks),
            "chunk_ids": [c.chunk_id for c in self.chunks],
            "chunk_ids_sha256": self.chunk_ids_sha256,
            "tokenizer": "scientific_alnum_v1",
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "created_at": datetime.now(UTC).isoformat(),
        }
        meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def search(self, query_text: str, top_k: int) -> list[tuple[ChunkRecord, float]]:
        """Return deterministically sorted `(chunk, score)` pairs (score desc, chunk_id asc)."""
        if top_k <= 0 or not self.chunks:
            return []
        q_tokens = tokenize_scientific_text(query_text)
        if not q_tokens or self._bm25 is None:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(
            zip(self.chunks, (float(s) for s in scores), strict=True),
            key=lambda pair: (-pair[1], pair[0].chunk_id),
        )
        return ranked[:top_k]


class BM25Retriever(BaseRetriever):
    """Within-paper sparse BM25 retriever accepting strictly `QuestionInput`."""

    def __init__(
        self,
        config: RetrievalConfig,
        paper_indexes: dict[str, BM25PaperIndex],
        chunk_config_hash: str = "",
    ) -> None:
        if config.method != "bm25":
            raise ValueError(f"BM25Retriever requires method='bm25', got {config.method}")
        super().__init__(config, compute_retrieval_config_hash(config, chunk_config_hash))
        self.paper_indexes = paper_indexes

    def retrieve(
        self,
        question: QuestionInput,
        top_k: int | None = None,
    ) -> list[RetrievalResultItem]:
        k = self.config.top_k if top_k is None else top_k
        index = self.paper_indexes.get(question.paper_id)
        if index is None or k <= 0:
            return []

        t0 = time.perf_counter()
        hits = index.search(question.question_text, top_k=k)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        results: list[RetrievalResultItem] = []
        for rank, (chunk, score) in enumerate(hits, start=1):
            assert chunk.paper_id == question.paper_id
            results.append(
                RetrievalResultItem(
                    question_id=question.question_id,
                    paper_id=question.paper_id,
                    chunk_id=chunk.chunk_id,
                    rank=rank,
                    score=score,
                    retrieval_method="bm25",
                    chunking_strategy=chunk.strategy,
                    embedding_model=None,
                    config_hash=self.config_hash,
                    text=chunk.text,
                    source_paragraph_ids=list(chunk.source_paragraph_ids),
                    source_spans=list(chunk.source_spans),
                    latency_ms=latency_ms,
                    token_count=chunk.token_count,
                )
            )
        return results
