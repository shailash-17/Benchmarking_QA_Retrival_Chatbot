"""Common Retriever contract enforcing Zone 1 anti-leakage and within-paper isolation."""

from __future__ import annotations

from abc import ABC, abstractmethod

from benchqa.config import canonical_json, sha256_text
from benchqa.retrieval.schemas import RetrievalConfig, RetrievalResultItem
from benchqa.schemas import QuestionInput


def compute_retrieval_config_hash(config: RetrievalConfig, chunk_config_hash: str = "") -> str:
    """Deterministic SHA-256 hash of effective retrieval configuration."""
    payload: dict[str, object] = {
        "retrieval_version": config.retrieval_version,
        "method": config.method,
        "scope": config.scope,
        "chunk_config_hash": chunk_config_hash,
    }
    if config.method in ("bm25", "hybrid"):
        payload["bm25_k1"] = config.bm25_k1
        payload["bm25_b"] = config.bm25_b
        payload["bm25_epsilon"] = config.bm25_epsilon
        payload["bm25_tokenizer"] = config.bm25_tokenizer
    if config.method in ("dense", "hybrid"):
        payload["dense_backend"] = config.dense_backend
        payload["embedding_model"] = config.embedding_model
        payload["embedding_revision"] = config.embedding_revision
    if config.method == "hybrid":
        payload["rrf_k"] = config.rrf_k
        payload["candidate_depth"] = config.candidate_depth
        payload["bm25_weight"] = config.bm25_weight
        payload["dense_weight"] = config.dense_weight
    return sha256_text(canonical_json(payload))


class BaseRetriever(ABC):
    """Abstract base class for all BenchQA retrievers.

    Accepts strictly `QuestionInput` (NO gold reference answers or gold evidence).
    Guarantees every returned chunk belongs to `question.paper_id` under `within_paper` scope.
    """

    def __init__(self, config: RetrievalConfig, config_hash: str) -> None:
        self.config = config
        self.config_hash = config_hash

    @abstractmethod
    def retrieve(
        self,
        question: QuestionInput,
        top_k: int | None = None,
    ) -> list[RetrievalResultItem]:
        """Retrieve ranked chunks for `question` strictly within its own paper."""
        ...
