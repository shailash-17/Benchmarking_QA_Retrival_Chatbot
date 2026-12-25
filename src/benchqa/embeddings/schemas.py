"""Typed schemas for BenchQA embedding engine, model profiles, and token-safe windowing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EMBEDDING_VERSION = "1.1.0"

PoolingMethod = Literal["token_weighted_mean"]
NativePoolingMode = Literal["mean_tokens", "cls_token", "max_tokens", "unknown"]


class EmbeddingModelProfile(BaseModel):
    """Verified, immutable specification for a single CPU-compatible embedding model."""

    model_config = ConfigDict(extra="forbid")
    alias: str
    model_name: str
    model_revision: str
    tokenizer_name: str
    tokenizer_revision: str
    license: str
    architecture: str
    embedding_dim: int = Field(ge=1)
    max_seq_length: int = Field(ge=16)
    do_lower_case: bool = False
    native_pooling: NativePoolingMode = "mean_tokens"
    query_prefix: str = ""
    document_prefix: str = ""
    cross_window_pooling: PoolingMethod = "token_weighted_mean"
    window_overlap_tokens: int = Field(default=32, ge=0)
    normalize_l2: bool = True
    estimated_download_mb: float = Field(default=0.0, ge=0.0)
    trust_remote_code: Literal[False] = False

    def to_embedding_config(
        self,
        embedding_version: str = EMBEDDING_VERSION,
        cpu_threads: int = 2,
        batch_size: int = 16,
    ) -> EmbeddingConfig:
        return EmbeddingConfig(
            embedding_version=embedding_version,
            model_name=self.model_name,
            model_revision=self.model_revision,
            tokenizer_name=self.tokenizer_name,
            tokenizer_revision=self.tokenizer_revision,
            native_pooling=self.native_pooling,
            query_prefix=self.query_prefix,
            document_prefix=self.document_prefix,
            window_overlap_tokens=self.window_overlap_tokens,
            pooling_method=self.cross_window_pooling,
            normalize_l2=self.normalize_l2,
            expected_embedding_dim=self.embedding_dim,
            expected_max_seq_length=self.max_seq_length,
            device="cpu",
            cpu_threads=cpu_threads,
            batch_size=batch_size,
            trust_remote_code=False,
        )


class EmbeddingConfig(BaseModel):
    """Validated, reproducible configuration for CPU-only dense embeddings."""

    model_config = ConfigDict(extra="forbid")
    embedding_version: str = EMBEDDING_VERSION
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    model_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    tokenizer_name: str | None = None
    tokenizer_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    native_pooling: NativePoolingMode = "mean_tokens"
    query_prefix: str = ""
    document_prefix: str = ""
    window_overlap_tokens: int = Field(default=32, ge=0)
    pooling_method: PoolingMethod = "token_weighted_mean"
    normalize_l2: bool = True
    expected_embedding_dim: int | None = None
    expected_max_seq_length: int | None = None
    device: Literal["cpu"] = "cpu"
    cpu_threads: int = Field(default=2, ge=1, le=8)
    batch_size: int = Field(default=16, ge=1, le=128)
    trust_remote_code: Literal[False] = False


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
    native_pooling: NativePoolingMode = "mean_tokens"
    embedding_dim: int
    max_seq_length: int
    pooling_method: PoolingMethod
    role: Literal["document", "query"]
    item_count: int
    windowed_item_count: int
    total_windows_encoded: int
    total_content_tokens: int = 0
    all_tokens_covered: bool
    cache_hit: bool
    vectors_sha256: str
    created_at: str
