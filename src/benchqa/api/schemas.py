"""Strict Pydantic request and response schemas for the BenchQA FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    message: str
    details: dict[str, object] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    error: ErrorBody


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["ok", "degraded"]
    api_version: str
    artifacts_available: bool
    database_available: bool
    benchmark_id: str
    benchmark_integrity_valid: bool
    frozen_indexes_valid: bool
    phase7c_status: Literal["pending", "completed"]
    live_generation_enabled: bool
    db_counts: dict[str, int] = Field(default_factory=dict)


class BenchmarkSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark_id: str
    benchmark_version: str
    dataset_source: str
    dataset_revision: str | None = None
    manifest_sha256: str
    total_papers: int
    total_questions: int
    dev_papers: int
    eval_papers: int
    dev_questions: int
    eval_questions: int
    primary_eval_eligible_count: int
    undefined_retrieval_count: int
    metric_definitions: dict[str, str]
    answer_type_breakdowns_k8: dict[str, object]


class PaperSummaryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str
    title: str
    split: Literal["dev", "eval"]
    section_count: int
    paragraph_count: int
    demo_retrieval_allowed: bool


class PaperListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    total: int
    offset: int
    limit: int
    items: list[PaperSummaryItem]


class PaperSectionPreview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section_name: str
    paragraph_count: int


class PaperDetailResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str
    title: str
    abstract: str
    split: Literal["dev", "eval"]
    section_count: int
    paragraph_count: int
    sections: list[PaperSectionPreview]
    demo_retrieval_allowed: bool
    note: str | None = None


class RetrievalDataResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    split: Literal["eval"] = "eval"
    status: Literal["completed"] = "completed"
    count: int
    authoritative_source: str
    note: str | None = None
    rows: list[dict[str, object]]


class MatchedBudgetResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    split: Literal["eval"] = "eval"
    authoritative_phase: str = "phase7a1_post_execution_methodological_amendment"
    amendment_note: str
    authoritative_rows: list[dict[str, object]]
    historical_top10_rows: list[dict[str, object]]
    bootstrap_confidence_intervals: dict[str, object]


class BreakdownsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    split: Literal["eval"] = "eval"
    answer_type_breakdowns_k8: dict[str, object]
    note: str


class EfficiencyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    split: Literal["eval"] = "eval"
    topk_efficiency: list[dict[str, object]]
    embedding_efficiency: list[dict[str, object]]
    note: str


class BootstrapResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    split: Literal["eval"] = "eval"
    resamples: int = 2000
    seed: int = 42
    multiple_comparisons_note: str
    primary_k8: dict[str, object]
    matched_budget_phase7a1: dict[str, object]


class ValidationSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    split: Literal["dev"] = "dev"
    final_judge_status: Literal["INCONCLUSIVE"] = "INCONCLUSIVE"
    judge_model: str
    judge_prompt: str
    validated_independently: bool = False
    faculty_mentor_review_status: Literal["pending"] = "pending"
    cohorts: list[dict[str, object]]
    union_macro_f1_sensitivity: dict[str, object]
    provenance_limitations: list[str]


class Phase7CStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["pending", "completed"]
    selected_option: str = "Option_C"
    planned_configurations: int = 3
    planned_questions: int = 96
    planned_generations: int = 288
    planned_judgments: int = 0
    completed_generations: int = 0
    completed_judgments: int = 0
    failed_jobs: int = 0
    missing_jobs: int = 0
    cumulative_stage2_attempts: int = 0
    transient_retries: int = 0
    faculty_approval_method: str | None = None
    returned_model_versions: dict[str, int] = Field(default_factory=dict)
    judge_validation_status: Literal["INCONCLUSIVE_PROVISIONAL"] = "INCONCLUSIVE_PROVISIONAL"
    faithfulness_status: Literal["NOT_EVALUATED"] = "NOT_EVALUATED"
    exact_match: float | None = None
    token_f1: float | None = None
    automated_faithfulness: float | None = None
    supported_answer_coverage: float | None = None
    faithfulness_substantive_valid: float | None = None
    judge_based_abstention_appropriateness: float | None = None
    answerable_abstention_rate: float | None = None
    unanswerable_abstention_rate: float | None = None
    citation_completeness_rate: float | None = None
    final_configuration_ranking: list[dict[str, object]] | None = None
    objective_metrics: list[dict[str, object]] = Field(default_factory=list)
    answer_type_breakdown: dict[str, object] = Field(default_factory=dict)
    abstention_analysis: dict[str, object] = Field(default_factory=dict)
    citation_integrity_audit: dict[str, object] = Field(default_factory=dict)
    retrieval_answer_gap_audit: dict[str, object] = Field(default_factory=dict)
    paired_statistical_results: dict[str, object] = Field(default_factory=dict)
    latency_summary: dict[str, object] = Field(default_factory=dict)
    expenditure: dict[str, object] = Field(default_factory=dict)
    recommendations: dict[str, object] = Field(default_factory=dict)
    limitations: list[str]


class ChartItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chart_id: str
    title: str
    filename: str
    group: Literal["final_phase8b", "historical_phase8a"] = "historical_phase8a"
    content_type: str = "image/svg+xml"


class ChartListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int
    items: list[ChartItem]


class FindingsReportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report_id: str
    content_type: str = "text/markdown"
    sha256: str
    markdown: str


class DemoRetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str = Field(..., min_length=1, max_length=64)
    query: str = Field(..., min_length=1, max_length=500)
    strategy: Literal["fixed_size", "section_aware", "semantic"] = "fixed_size"
    method: Literal["bm25", "dense", "hybrid"] = "dense"
    embedding_model: Literal["minilm_l6_v2", "bge_small_en_v1_5", "gte_small"] = "minilm_l6_v2"
    top_k: int = Field(default=5, ge=1, le=10)


class RetrievedChunkDTO(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rank: int
    chunk_id: str
    section_path: str
    source_paragraph_ids: list[str]
    text: str
    score: float
    score_type: Literal["bm25", "cosine_similarity", "rrf_rank_fusion"]
    token_count: int


class DemoRetrieveResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str
    split: Literal["dev"] = "dev"
    strategy: str
    method: str
    embedding_model: str | None
    top_k: int
    score_note: str
    context_tokens_total: int
    queue_wait_latency_ms: float
    model_load_latency_ms: float
    query_embedding_latency_ms: float
    index_load_latency_ms: float
    search_latency_ms: float
    end_to_end_latency_ms: float
    chunks: list[RetrievedChunkDTO]


class DemoQaRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    paper_id: str = Field(..., min_length=1, max_length=64)
    query: str = Field(..., min_length=1, max_length=500)
    strategy: Literal["fixed_size", "section_aware", "semantic"] = "fixed_size"
    method: Literal["bm25", "dense", "hybrid"] = "dense"
    embedding_model: Literal["minilm_l6_v2", "bge_small_en_v1_5", "gte_small"] = "minilm_l6_v2"
    top_k: int = Field(default=8, ge=1, le=10)
    cache_only: bool = True


class DemoQaResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["disabled", "cache_hit", "cache_miss"]
    live_generation_enabled: bool
    message: str
    answer: str | None = None
    abstained: bool | None = None
    cited_chunk_ids: list[str] | None = None
