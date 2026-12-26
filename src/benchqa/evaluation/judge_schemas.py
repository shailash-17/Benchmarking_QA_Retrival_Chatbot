"""Typed schemas for BenchQA Phase 6 independent LLM faithfulness judge.

Strict anti-leakage boundary:
- `JudgeInput` uses `extra="forbid"` and accepts ONLY the question ID/text, exact supplied
  evidence chunks given to the generator, generated answer, cited chunk IDs, and abstention flag.
- Reference answers, gold evidence annotations, retrieval scores, EM/F1, and human labels
  can NEVER enter judge inputs.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JUDGE_IMPLEMENTATION_VERSION = "1.0.0"
JUDGE_VALIDATION_VERSION = "1.1.0"
JUDGE_SCHEMA_VERSION = "1.0.0"
FAITHFULNESS_RUBRIC_VERSION = "faithfulness_rubric_v1"
JUDGE_PROMPT_VERSION = "faithfulness_judge_v1"

JudgeVerdict = Literal["supported", "partially_supported", "unsupported", "abstained"]
JudgeStatus = Literal["success", "failed", "quota_stopped", "skipped_budget"]
EvaluationState = Literal[
    "valid",
    "invalid_semantic",
    "invalid_schema",
    "missing",
    "failed",
    "quota_stopped",
    "skipped_budget",
]

VERDICT_TO_SCORE: dict[str, int | None] = {
    "supported": 2,
    "partially_supported": 1,
    "unsupported": 0,
    "abstained": None,
}


class JudgeChunk(BaseModel):
    """Exact excerpt supplied to the generator (NO gold metadata)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: str
    rank: int
    text: str


class JudgeInput(BaseModel):
    """Zone 1 (Evaluation-blind): SAFE input to the independent faithfulness judge.

    Strictly forbids extra fields so reference answers, gold evidence, retrieval scores,
    EM/F1, or human labels can NEVER be passed to the judge.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    question_id: str
    paper_id: str
    question_text: str
    supplied_chunks: list[JudgeChunk]
    generated_answer: str
    cited_chunk_ids: list[str]
    abstained: bool


class JudgeConfig(BaseModel):
    """Validated configuration governing independent Groq faithfulness judging."""

    model_config = ConfigDict(extra="forbid")
    judge_implementation_version: str = JUDGE_IMPLEMENTATION_VERSION
    response_schema_version: str = JUDGE_SCHEMA_VERSION
    rubric_version: str = FAITHFULNESS_RUBRIC_VERSION
    prompt_version: str = JUDGE_PROMPT_VERSION
    provider: Literal["groq"] = "groq"
    api_key_env: str = "GROQ_API_KEY"
    base_url: str = "https://api.groq.com/openai/v1"
    model: str
    allow_fallback: Literal[False] = False
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=64, le=4096)
    reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    response_format: Literal["json_object"] = "json_object"
    # Client-side rate limits (conservative defaults for free tier ~8K TPM)
    requests_per_minute: int = Field(default=3, ge=1)
    requests_per_day: int = Field(default=30, ge=1)
    tokens_per_minute: int = Field(default=7000, ge=1)
    tokens_per_day: int = Field(default=180_000, ge=1)
    # Retry controls
    max_attempts: int = Field(default=3, ge=1, le=5)
    initial_backoff_seconds: float = Field(default=5.0, ge=0.5)
    max_backoff_seconds: float = Field(default=90.0, ge=1.0)
    timeout_seconds: float = Field(default=60.0, ge=5.0)
    # Hard request budget ceiling
    max_total_requests_budget: int = Field(default=30, ge=1)


class JudgeStructuredResponse(BaseModel):
    """Validated JSON structure returned by the faithfulness judge."""

    model_config = ConfigDict(extra="forbid")
    verdict: JudgeVerdict
    score: int | None
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    contradicted_claims: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    concise_evidence_based_rationale: str
    abstention_appropriate: bool | None = None


class JudgeUsage(BaseModel):
    """Provider-reported token consumption from Groq."""

    model_config = ConfigDict(extra="forbid")
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class JudgeValidation(BaseModel):
    """Explicit consistency validation for judge output against input metadata.

    Backward-compatible defaults allow existing v1.0.0 SQLite cache records to load
    cleanly; callers computing strict metrics should re-run `validate_judge_response`
    or `build_validated_judge_audit`.
    """

    model_config = ConfigDict(extra="forbid")
    validation_version: str = JUDGE_VALIDATION_VERSION
    is_semantically_valid: bool = True
    evaluation_state: EvaluationState = "valid"
    verdict_score_consistent: bool
    abstention_status_consistent: bool
    all_supporting_chunks_valid: bool
    valid_supporting_chunk_ids: list[str]
    invalid_supporting_chunk_ids: list[str]
    warnings: list[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    """Complete audited output for a single judge evaluation (or cache replay)."""

    model_config = ConfigDict(extra="forbid")
    cache_key: str
    question_id: str
    paper_id: str
    provider: str
    configured_model: str
    returned_model_version: str | None = None
    prompt_version: str
    prompt_hash: str
    rubric_version: str = FAITHFULNESS_RUBRIC_VERSION
    response_schema_version: str = JUDGE_SCHEMA_VERSION
    judge_implementation_version: str = JUDGE_IMPLEMENTATION_VERSION
    status: JudgeStatus
    cache_hit: bool = False
    input_abstained: bool
    supplied_chunk_ids: list[str] = Field(default_factory=list)
    supplied_context_hash: str = ""
    generated_answer_hash: str = ""
    cited_chunk_ids: list[str] = Field(default_factory=list)
    structured_judgment: JudgeStructuredResponse | None = None
    validation: JudgeValidation | None = None
    provider_usage: JudgeUsage = Field(default_factory=JudgeUsage)
    attempts_used: int = 0
    historical_attempts_used: int = 0
    live_attempts_in_run: int = 0
    api_latency_ms: float | None = None
    original_api_latency_ms: float | None = None
    cache_lookup_latency_ms: float | None = None
    raw_response_text: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    created_at: str
