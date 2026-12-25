"""Typed schemas for BenchQA chunking engine, provenance spans, and cache manifests."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CHUNKING_VERSION = "1.1.0"

ChunkingStrategy = Literal["fixed_size", "section_aware", "semantic"]
ThresholdMode = Literal["fixed", "percentile"]


class SourceSpan(BaseModel):
    """Exact character span mapping a chunk slice back to its source paragraph."""

    model_config = ConfigDict(extra="forbid")
    paragraph_id: str
    section_index: int
    section_name: str
    section_path: str
    para_char_start: int
    para_char_end: int
    paragraph_char_length: int
    coverage_fraction: float


class ChunkRecord(BaseModel):
    """Canonical chunk preserving deterministic ID and full source provenance."""

    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    paper_id: str
    strategy: ChunkingStrategy
    chunking_version: str = CHUNKING_VERSION
    config_hash: str
    chunk_order: int
    section_name: str
    section_path: str
    source_paragraph_ids: list[str]
    source_spans: list[SourceSpan]
    text: str
    token_count: int
    source_doc_hash: str


class ChunkingConfig(BaseModel):
    """Validated configuration governing a single chunking run."""

    model_config = ConfigDict(extra="forbid")
    strategy: ChunkingStrategy
    chunking_version: str = CHUNKING_VERSION
    # Token budgets
    target_tokens: int = Field(default=256, ge=16)
    overlap_tokens: int = Field(default=32, ge=0)
    max_tokens: int = Field(default=384, ge=32)
    min_tokens: int = Field(default=32, ge=1)
    # Tokenizer pinning (shared across strategies for comparable token counts)
    tokenizer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    # Section-aware policy
    merge_short_sections: bool = False
    section_overlap_paragraphs: int = Field(default=0, ge=0)
    # Semantic chunking policy
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_model_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    semantic_threshold_mode: ThresholdMode = "percentile"
    semantic_similarity_threshold: float = Field(default=0.55, ge=-1.0, le=1.0)
    semantic_similarity_percentile: float = Field(default=25.0, ge=0.0, le=100.0)
    # CPU / memory safety settings
    cpu_threads: int = Field(default=2, ge=1, le=8)
    batch_size: int = Field(default=16, ge=1, le=128)


class ChunkValidationReport(BaseModel):
    """Validation result verifying provenance, bounds, IDs, and 100% source text coverage."""

    model_config = ConfigDict(extra="forbid")
    paper_id: str
    strategy: ChunkingStrategy
    valid: bool
    chunk_count: int
    total_source_paragraphs: int
    covered_source_paragraphs: int
    total_source_chars: int
    covered_source_chars: int
    char_coverage_ratio: float
    paragraph_coverage_ratio: float
    max_chunk_tokens: int
    min_chunk_tokens: int
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PaperChunkCacheEntry(BaseModel):
    """Metadata stored alongside cached per-paper chunks for integrity & invalidation."""

    model_config = ConfigDict(extra="forbid")
    cache_key: str
    paper_id: str
    source_doc_hash: str
    strategy: ChunkingStrategy
    config_hash: str
    chunking_version: str
    tokenizer_model: str
    tokenizer_revision: str
    semantic_model: str | None = None
    semantic_model_revision: str | None = None
    chunk_count: int
    chunks_sha256: str
    created_at: str
