"""Typed schemas for BenchQA Phase 5 answer generation with strict anti-leakage contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from benchqa.chunking.schemas import SourceSpan

GENERATION_VERSION = "1.0.0"
RESPONSE_SCHEMA_VERSION = "1.0.0"
ABSTENTION_TEXT = "Insufficient evidence in the provided excerpts."

GenerationStatus = Literal["success", "failed", "quota_stopped", "skipped_budget"]
PackingPolicy = Literal["drop_tail_chunks"]


class SuppliedChunk(BaseModel):
    """Zone 1 runtime chunk passed into prompt construction (NO gold metadata)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: str
    paper_id: str
    rank: int
    text: str
    token_count: int
    source_paragraph_ids: list[str]
    source_spans: list[SourceSpan] = Field(default_factory=list)


class GenerationConfig(BaseModel):
    """Validated configuration governing cloud-based answer generation."""

    model_config = ConfigDict(extra="forbid")
    generation_version: str = GENERATION_VERSION
    response_schema_version: str = RESPONSE_SCHEMA_VERSION
    provider: Literal["google_genai"] = "google_genai"
    api_key_env: str = "GEMINI_API_KEY"
    model: str
    allow_fallback: Literal[False] = False
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=512, ge=32, le=4096)
    max_input_context_tokens: int = Field(default=4096, ge=256)
    packing_policy: PackingPolicy = "drop_tail_chunks"
    prompt_version: str = "qa_grounded_v1"
    thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] | None = "MINIMAL"
    thinking_budget: int | None = Field(default=None, ge=0)
    # Client-side rate limiting (conservative defaults; override from verified account limits)
    requests_per_minute: int = Field(default=5, ge=1)
    requests_per_day: int = Field(default=20, ge=1)
    tokens_per_minute: int = Field(default=100_000, ge=1)
    # Retry controls
    max_attempts: int = Field(default=3, ge=1, le=5)
    initial_backoff_seconds: float = Field(default=4.0, ge=0.5)
    max_backoff_seconds: float = Field(default=60.0, ge=1.0)
    timeout_seconds: float = Field(default=60.0, ge=5.0)
    # Hard budget ceiling for pilot safety
    max_total_requests_budget: int = Field(default=30, ge=1)


class GenerationInput(BaseModel):
    """Zone 1 (Runtime): SAFE input to answer generation.

    Strictly forbids extra fields so reference answers, gold evidence, answer types,
    or evaluation labels can NEVER enter generation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    question_id: str
    paper_id: str
    question_text: str
    retrieved_chunks: list[SuppliedChunk]


class StructuredAnswer(BaseModel):
    """Validated JSON structure returned by the answer generator."""

    model_config = ConfigDict(extra="forbid")
    answer: str
    abstained: bool
    cited_chunk_ids: list[str] = Field(default_factory=list)


class PackedContext(BaseModel):
    """Result of explicit context-token budgeting preserving rank order."""

    model_config = ConfigDict(extra="forbid")
    system_instruction: str
    user_prompt: str
    included_chunk_ids: list[str]
    excluded_chunk_ids: list[str]
    included_chunks: list[SuppliedChunk]
    context_content_hash: str
    reference_tokenizer_model: str
    reference_system_tokens: int
    reference_question_tokens: int
    reference_evidence_tokens: int
    reference_prompt_tokens: int
    max_input_context_tokens: int
    packing_policy: PackingPolicy
    truncated_or_dropped_chunks: bool


class TokenUsage(BaseModel):
    """Provider-reported token consumption (null when provider omits a field)."""

    model_config = ConfigDict(extra="forbid")
    input_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None
    total_tokens: int | None = None


class CitationValidation(BaseModel):
    """Explicit validation result for model-supplied citations and abstention consistency."""

    model_config = ConfigDict(extra="forbid")
    all_citations_valid: bool
    valid_cited_chunk_ids: list[str]
    invalid_cited_chunk_ids: list[str]
    missing_citations_when_answered: bool
    abstention_consistent: bool
    warnings: list[str] = Field(default_factory=list)


class GenerationResult(BaseModel):
    """Complete audited output for a single generation call (or cache hit)."""

    model_config = ConfigDict(extra="forbid")
    cache_key: str
    question_id: str
    paper_id: str
    provider: str
    configured_model: str
    returned_model_version: str | None = None
    prompt_version: str
    prompt_hash: str
    response_schema_version: str = RESPONSE_SCHEMA_VERSION
    generation_version: str = GENERATION_VERSION
    status: GenerationStatus
    cache_hit: bool = False
    structured_answer: StructuredAnswer | None = None
    citation_validation: CitationValidation | None = None
    included_chunk_ids: list[str] = Field(default_factory=list)
    excluded_chunk_ids: list[str] = Field(default_factory=list)
    context_content_hash: str = ""
    reference_prompt_tokens: int = 0
    provider_usage: TokenUsage = Field(default_factory=TokenUsage)
    attempts_used: int = 0
    historical_attempts_used: int = 0
    live_attempts_in_run: int = 0
    api_latency_ms: float | None = None
    original_api_latency_ms: float | None = None
    cache_lookup_latency_ms: float | None = None
    retrieval_latency_ms: float | None = None
    total_latency_ms: float | None = None
    complete_live_latency_ms: float | None = None
    complete_cached_latency_ms: float | None = None
    raw_response_text: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    created_at: str
