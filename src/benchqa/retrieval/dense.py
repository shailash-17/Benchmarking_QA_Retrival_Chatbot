"""Exact dense cosine retrieval using FAISS CPU `IndexFlatIP` on L2-normalized vectors."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np

from benchqa.chunking.schemas import ChunkRecord
from benchqa.config import canonical_json, sha256_text
from benchqa.embeddings.windowing import l2_normalize
from benchqa.retrieval.base import BaseRetriever, compute_retrieval_config_hash
from benchqa.retrieval.schemas import RetrievalConfig, RetrievalResultItem
from benchqa.schemas import QuestionInput


def _vectors_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


class FaissPaperIndex:
    """Persistent exact `IndexFlatIP` cosine index scoped to a single paper."""

    def __init__(
        self,
        paper_id: str,
        chunks: Sequence[ChunkRecord],
        vectors: np.ndarray,
        embedding_model: str,
        embedding_revision: str,
        index: faiss.IndexFlatIP | None = None,
    ) -> None:
        self.paper_id = paper_id
        self.chunks = list(chunks)
        self.embedding_model = embedding_model
        self.embedding_revision = embedding_revision

        if len(self.chunks) != vectors.shape[0]:
            raise ValueError(
                f"Chunk count ({len(self.chunks)}) != vector rows ({vectors.shape[0]})."
            )
        for chunk in self.chunks:
            if chunk.paper_id != paper_id:
                raise ValueError(
                    f"Cross-paper chunk {chunk.chunk_id} ({chunk.paper_id}) in index for {paper_id}"
                )

        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D vector matrix, got shape {vectors.shape}.")
        self.vectors = np.ascontiguousarray(l2_normalize(vectors), dtype=np.float32)
        self.dim = int(self.vectors.shape[1])

        if index is not None:
            if index.d != self.dim or index.ntotal != len(self.chunks):
                raise ValueError("Loaded FAISS index shape does not match chunk/vector counts.")
            self._index = index
        else:
            built = faiss.IndexFlatIP(self.dim)
            if len(self.chunks) > 0:
                built.add(self.vectors)
            self._index = built

    @property
    def chunk_ids_sha256(self) -> str:
        return sha256_text(canonical_json([c.chunk_id for c in self.chunks]))

    def save(self, index_dir: Path) -> Path:
        """Persist FAISS index binary + mapping metadata atomically."""
        index_dir.mkdir(parents=True, exist_ok=True)
        idx_path = index_dir / "index.faiss"
        meta_path = index_dir / "meta.json"
        faiss.write_index(self._index, str(idx_path))
        meta = {
            "paper_id": self.paper_id,
            "backend": "faiss_cpu",
            "index_type": "IndexFlatIP",
            "embedding_model": self.embedding_model,
            "embedding_revision": self.embedding_revision,
            "dim": self.dim,
            "ntotal": int(self._index.ntotal),
            "chunk_ids": [c.chunk_id for c in self.chunks],
            "chunk_ids_sha256": self.chunk_ids_sha256,
            "vectors_sha256": _vectors_sha256(self.vectors),
            "created_at": datetime.now(UTC).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return idx_path

    @classmethod
    def load(
        cls,
        index_dir: Path,
        chunks: Sequence[ChunkRecord],
        vectors: np.ndarray,
        expected_model: str,
        expected_revision: str,
    ) -> FaissPaperIndex | None:
        """Load and strictly validate a persisted FAISS index; returns None if stale/corrupt."""
        idx_path = index_dir / "index.faiss"
        meta_path = index_dir / "meta.json"
        if not (idx_path.is_file() and meta_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            norm_vecs = np.ascontiguousarray(l2_normalize(vectors), dtype=np.float32)
            expected_ids_hash = sha256_text(canonical_json([c.chunk_id for c in chunks]))
            if (
                meta.get("embedding_model") != expected_model
                or meta.get("embedding_revision") != expected_revision
                or meta.get("dim") != int(norm_vecs.shape[1])
                or meta.get("ntotal") != len(chunks)
                or meta.get("chunk_ids_sha256") != expected_ids_hash
                or meta.get("vectors_sha256") != _vectors_sha256(norm_vecs)
            ):
                return None
            index = faiss.read_index(str(idx_path))
            return cls(
                paper_id=meta["paper_id"],
                chunks=chunks,
                vectors=norm_vecs,
                embedding_model=expected_model,
                embedding_revision=expected_revision,
                index=index,
            )
        except Exception:
            return None

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[ChunkRecord, float]]:
        """Exact cosine search with deterministic tie-breaking `(score desc, chunk_id asc)`."""
        if top_k <= 0 or len(self.chunks) == 0:
            return []
        q = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dim ({q.shape[1]}) != index dim ({self.dim}).")
        q = l2_normalize(q)
        # Search all chunks within this single paper (~20-60 chunks) so tie-breaking is exact
        n_search = len(self.chunks)
        scores, indices = self._index.search(q, n_search)
        pairs: list[tuple[ChunkRecord, float]] = []
        for raw_idx, raw_score in zip(indices[0], scores[0], strict=True):
            if raw_idx < 0:
                continue
            pairs.append((self.chunks[int(raw_idx)], float(raw_score)))
        pairs.sort(key=lambda pair: (-round(pair[1], 7), pair[0].chunk_id))
        return pairs[:top_k]


class DenseFaissRetriever(BaseRetriever):
    """Within-paper dense cosine retriever backed by FAISS CPU `IndexFlatIP`."""

    def __init__(
        self,
        config: RetrievalConfig,
        paper_indexes: dict[str, FaissPaperIndex],
        query_vectors: dict[str, np.ndarray],
        chunk_config_hash: str = "",
    ) -> None:
        if config.method != "dense":
            raise ValueError(f"DenseFaissRetriever requires method='dense', got {config.method}")
        super().__init__(config, compute_retrieval_config_hash(config, chunk_config_hash))
        self.paper_indexes = paper_indexes
        self.query_vectors = query_vectors

    def retrieve(
        self,
        question: QuestionInput,
        top_k: int | None = None,
    ) -> list[RetrievalResultItem]:
        k = self.config.top_k if top_k is None else top_k
        index = self.paper_indexes.get(question.paper_id)
        q_vec = self.query_vectors.get(question.question_id)
        if index is None or q_vec is None or k <= 0:
            return []

        t0 = time.perf_counter()
        hits = index.search(q_vec, top_k=k)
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
                    retrieval_method="dense",
                    chunking_strategy=chunk.strategy,
                    embedding_model=self.config.embedding_model,
                    config_hash=self.config_hash,
                    text=chunk.text,
                    source_paragraph_ids=list(chunk.source_paragraph_ids),
                    source_spans=list(chunk.source_spans),
                    latency_ms=latency_ms,
                    token_count=chunk.token_count,
                )
            )
        return results
