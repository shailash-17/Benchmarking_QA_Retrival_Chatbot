"""Grounded answer generation adapters with caching, rate limiting, and anti-leakage guards."""

from benchqa.generation.cache import (
    GenerationStore,
    compute_generation_cache_key,
    init_generation_tables,
)
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.prompts import (
    PROMPT_VERSION,
    build_user_prompt,
    compute_prompt_hash,
    get_system_instruction,
)
from benchqa.generation.provider import (
    GeminiProvider,
    GenerationProvider,
    GenerationService,
    ProviderResponse,
    load_api_key,
)
from benchqa.generation.rate_limiter import QuotaExhaustedError, RateLimiter
from benchqa.generation.redaction import redact_secrets
from benchqa.generation.schemas import (
    ABSTENTION_TEXT,
    GENERATION_VERSION,
    RESPONSE_SCHEMA_VERSION,
    CitationValidation,
    GenerationConfig,
    GenerationInput,
    GenerationResult,
    PackedContext,
    StructuredAnswer,
    SuppliedChunk,
    TokenUsage,
)
from benchqa.generation.validation import (
    parse_structured_answer,
    validate_citations_and_abstention,
)

__all__ = [
    "ABSTENTION_TEXT",
    "GENERATION_VERSION",
    "PROMPT_VERSION",
    "RESPONSE_SCHEMA_VERSION",
    "CitationValidation",
    "GeminiProvider",
    "GenerationConfig",
    "GenerationInput",
    "GenerationProvider",
    "GenerationResult",
    "GenerationService",
    "GenerationStore",
    "PackedContext",
    "ProviderResponse",
    "QuotaExhaustedError",
    "RateLimiter",
    "StructuredAnswer",
    "SuppliedChunk",
    "TokenUsage",
    "build_user_prompt",
    "compute_generation_cache_key",
    "compute_prompt_hash",
    "get_system_instruction",
    "init_generation_tables",
    "load_api_key",
    "pack_context_for_generation",
    "parse_structured_answer",
    "redact_secrets",
    "validate_citations_and_abstention",
]
