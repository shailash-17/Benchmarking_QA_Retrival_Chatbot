"""Typed schemas for BenchQA embedding engine with token-safe windowing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EMBEDDING_VERSION = "1.0.0"

PoolingMethod = Literal["token_weighted_mean"]


class EmbeddingConfig(BaseModel):
    """Validated, reproducible configuration for CPU-only dense embeddings."""

    model_config = ConfigDict(extra="forbid")
    embedding_version: str = EMBEDDING_VERSION
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    tokenizer_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    query_prefix: str = ""
    document_prefix: str = ""
    window_overlap_tokens: int = Field(default=32, ge=0)
    pooling_method: PoolingMethod = "token_weighted_mean"
    normalize_l2: bool = True
    device: Literal["cpu"] = "cpu"
    cpu_threads: int = Field(default=2, ge=1, le=8)
    batch_size: int = Field(default=16, ge=1, le=128)


class WindowEmbeddingStats(BaseModel):
    """Audit metadata tracking how an input was windowed without silent truncation."""

    model_config = ConfigDict(extra="forbid")
    item_id: str
    total_tokens: int
    prefix_tokens: int
    max_content_tokens: int
    window_count: int
    covered_tokens: int
    all_tokens_covered: bool
    used_windowing: bool


class EmbeddingBatchResult(BaseModel):
    """Summary metadata accompanying cached embedding matrices."""

    model_config = ConfigDict(extra="forbid")
    cache_key: str
    config_hash: str
    model_name: str
    model_revision: str
    tokenizer_revision: str
    embedding_dim: int
    max_seq_length: int
    pooling_method: PoolingMethod
    role: Literal["document", "query"]
    item_count: int
    windowed_item_count: int
    total_windows_encoded: int
    all_tokens_covered: bool
    cache_hit: bool
    vectors_sha256: str
    created_at: str
