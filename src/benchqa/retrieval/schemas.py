"""Typed schemas for BenchQA retrieval engine with strict anti-leakage contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from benchqa.chunking.schemas import ChunkingStrategy, SourceSpan

RETRIEVAL_VERSION = "1.0.0"

RetrievalMethod = Literal["bm25", "dense", "hybrid"]
RetrievalScope = Literal["within_paper"]


class RetrievalConfig(BaseModel):
    """Validated configuration governing a retrieval index or query."""

    model_config = ConfigDict(extra="forbid")
    retrieval_version: str = RETRIEVAL_VERSION
    method: RetrievalMethod
    scope: RetrievalScope = "within_paper"
    top_k: int = Field(default=10, ge=1)
    # BM25 parameters
    bm25_k1: float = Field(default=1.5, gt=0.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    bm25_epsilon: float = Field(default=0.25, ge=0.0)
    bm25_tokenizer: str = "scientific_alnum_v1"
    # Dense parameters
    dense_backend: Literal["faiss_cpu"] = "faiss_cpu"
    embedding_model: str | None = None
    embedding_revision: str | None = None
    # Hybrid RRF parameters
    rrf_k: int = Field(default=60, ge=1)
    candidate_depth: int = Field(default=50, ge=1)
    bm25_weight: float = Field(default=1.0, gt=0.0)
    dense_weight: float = Field(default=1.0, gt=0.0)


class ComponentRank(BaseModel):
    """Individual method rank and score preserved inside hybrid RRF outputs."""

    model_config = ConfigDict(extra="forbid")
    method: Literal["bm25", "dense"]
    rank: int
    score: float


class RetrievalResultItem(BaseModel):
    """Single retrieved chunk preserving full provenance, latency, and token count."""

    model_config = ConfigDict(extra="forbid")
    question_id: str
    paper_id: str
    chunk_id: str
    rank: int
    score: float
    retrieval_method: RetrievalMethod
    chunking_strategy: ChunkingStrategy
    embedding_model: str | None = None
    config_hash: str
    text: str
    source_paragraph_ids: list[str]
    source_spans: list[SourceSpan]
    latency_ms: float
    token_count: int
    component_ranks: list[ComponentRank] = Field(default_factory=list)
