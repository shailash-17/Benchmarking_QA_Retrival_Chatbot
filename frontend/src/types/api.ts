/** Strict TypeScript types matching BenchQA FastAPI v0.9.0 OpenAPI response contracts. */

export interface ApiErrorBody {
  code: string;
  message: string;
  details?: Record<string, unknown>;
}

export interface ApiErrorEnvelope {
  error: ApiErrorBody;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  api_version: string;
  artifacts_available: boolean;
  database_available: boolean;
  benchmark_id: string;
  benchmark_integrity_valid: boolean;
  frozen_indexes_valid: boolean;
  phase7c_status: 'pending' | 'completed';
  live_generation_enabled: boolean;
  db_counts: {
    generation_cache_count?: number;
    judge_cache_count?: number;
    gemini_api_attempts?: number;
    groq_api_attempts?: number;
    [key: string]: number | undefined;
  };
}

export interface AnswerTypeMetric {
  count: number;
  recall_at_8: number;
  mrr_at_8: number;
  coverage_weighted_recall_at_8: number;
}

export type AnswerTypeBreakdownMap = Record<string, Record<string, AnswerTypeMetric>>;

export interface BenchmarkSummaryResponse {
  benchmark_id: string;
  benchmark_version: string;
  dataset_source: string;
  dataset_revision: string | null;
  manifest_sha256: string;
  total_papers: number;
  total_questions: number;
  dev_papers: number;
  eval_papers: number;
  dev_questions: number;
  eval_questions: number;
  primary_eval_eligible_count: number;
  undefined_retrieval_count: number;
  metric_definitions: Record<string, string>;
  answer_type_breakdowns_k8: AnswerTypeBreakdownMap;
}

export interface PaperSummaryItem {
  paper_id: string;
  title: string;
  split: 'dev' | 'eval';
  section_count: number;
  paragraph_count: number;
  demo_retrieval_allowed: boolean;
}

export interface PaperListResponse {
  total: number;
  offset: number;
  limit: number;
  items: PaperSummaryItem[];
}

export interface PaperSectionPreview {
  section_name: string;
  paragraph_count: number;
}

export interface PaperDetailResponse {
  paper_id: string;
  title: string;
  abstract: string;
  split: 'dev' | 'eval';
  section_count: number;
  paragraph_count: number;
  sections: PaperSectionPreview[];
  demo_retrieval_allowed: boolean;
  note: string | null;
}

export interface RetrievalRow {
  study?: string;
  config_id: string;
  strategy: 'fixed_size' | 'section_aware' | 'semantic' | string;
  embedding: string;
  method: 'bm25' | 'dense' | 'hybrid' | string;
  top_k: number;
  retrieval_cache_hit: boolean;
  defined_denominator: number;
  undefined_count: number;
  recall_at_k: number;
  mrr_at_k: number;
  coverage_weighted_recall_at_k: number;
  coverage_hit_at_50_recall_at_k: number;
  mean_context_tokens_ref: number;
  mean_retrieved_chunks: number;
  search_latency_ms_mean: number;
}

export interface RetrievalDataResponse {
  schema_version: string;
  split: 'eval';
  status: 'completed';
  count: number;
  authoritative_source: string;
  note: string | null;
  rows: RetrievalRow[];
}

export interface MatchedBudgetAuthRow {
  strategy: string;
  nominal_token_budget: number;
  defined_denominator: number;
  orig_recall_top10_cap: number;
  corrected_recall_full_depth: number;
  orig_cov_weighted_top10_cap: number;
  corrected_cov_weighted_full_depth: number;
  orig_mean_tokens: number;
  corrected_mean_tokens: number;
  orig_utilization: number;
  corrected_utilization: number;
  corrected_mean_supplied_chunks: number;
  corrected_mean_excluded_chunks: number;
  candidate_exhaustion_count: number;
  budget_stopped_count: number;
  papers_insufficient_total_tokens: number;
}

export interface MatchedBudgetHistRow {
  strategy: string;
  config_id: string;
  nominal_token_budget: number;
  defined_denominator: number;
  supplied_context_recall: number;
  coverage_weighted_recall: number;
  mean_supplied_tokens: number;
  mean_budget_utilization: number;
  mean_supplied_chunks: number;
  mean_excluded_chunks: number;
}

export interface BootstrapCI {
  defined: boolean;
  n_questions: number;
  n_papers: number;
  resamples: number;
  confidence_level: number;
  seed: number;
  mean_diff_g1_minus_g0: number;
  ci_low: number;
  ci_high: number;
}

export type BootstrapMetricMap = Record<string, BootstrapCI>;
export type BootstrapPrimaryMap = Record<string, BootstrapMetricMap>;
export type BootstrapBudgetMap = Record<string, Record<string, BootstrapMetricMap>>;

export interface MatchedBudgetResponse {
  schema_version: string;
  split: 'eval';
  authoritative_phase: string;
  amendment_note: string;
  authoritative_rows: MatchedBudgetAuthRow[];
  historical_top10_rows: MatchedBudgetHistRow[];
  bootstrap_confidence_intervals: BootstrapBudgetMap;
}

export interface BreakdownsResponse {
  schema_version: string;
  split: 'eval';
  answer_type_breakdowns_k8: AnswerTypeBreakdownMap;
  note: string;
}

export interface TopKEfficiencyRow {
  config_id: string;
  top_k: number;
  defined_denominator: number;
  recall_at_k: number;
  mrr_at_k: number;
  coverage_weighted_recall_at_k: number;
  mean_context_tokens_ref: number;
  marginal_recall_per_1k_tokens: number | null;
}

export interface EmbeddingEfficiencyRow {
  model_label: string;
  config_id: string;
  recall_at_8: number;
  mrr_at_8: number;
  coverage_weighted_recall_at_8: number;
  doc_embed_seconds: number;
  query_embed_seconds: number;
  doc_windowed_count: number;
  doc_total_count: number;
  search_latency_ms_mean: number;
  faiss_build_seconds: number;
}

export interface EfficiencyResponse {
  schema_version: string;
  split: 'eval';
  topk_efficiency: TopKEfficiencyRow[];
  embedding_efficiency: EmbeddingEfficiencyRow[];
  note: string;
}

export interface BootstrapResponse {
  schema_version: string;
  split: 'eval';
  resamples: number;
  seed: number;
  multiple_comparisons_note: string;
  primary_k8: BootstrapPrimaryMap;
  matched_budget_phase7a1: BootstrapBudgetMap;
}

export interface ValidationCohortRow {
  cohort: string;
  substantive_n: number;
  substantive_exact_agreement: number;
  substantive_ci_low: number;
  substantive_ci_high: number;
  cohens_kappa: number | null;
  quadratic_weighted_kappa: number | null;
  binary_exact: number;
  binary_kappa: number | null;
  macro_f1_ref_supported: number | null;
  macro_f1_classes_included: string;
  abstention_n: number;
  abstention_exact_agreement: number;
  abstention_kappa: number | null;
  judge_status: string;
  macro_f1_union_sensitivity: number | null;
}

export interface UnionSensitivityEntry {
  reference_supported_classes: string[];
  predicted_classes: string[];
  union_observed_classes: string[];
  per_class_f1_under_union?: Record<string, number>;
  historical_reference_supported_macro_f1: number | null;
  sensitivity_union_macro_f1: number | null;
  delta: number | null;
}

export interface ValidationSummaryResponse {
  schema_version: string;
  split: 'dev';
  final_judge_status: 'INCONCLUSIVE';
  judge_model: string;
  judge_prompt: string;
  validated_independently: boolean;
  faculty_mentor_review_status: 'pending';
  cohorts: ValidationCohortRow[];
  union_macro_f1_sensitivity: {
    analysis_type?: string;
    note?: string;
    datasets?: Record<string, UnionSensitivityEntry>;
  };
  provenance_limitations: string[];
}

export interface ObjectiveMetricRow {
  config_id: string;
  label: string;
  total_records: number;
  success_count: number;
  failed_count: number;
  missing_count: number;
  recall_at_8_mean: number | null;
  mrr_at_8_mean: number | null;
  coverage_weighted_recall_at_8: number | null;
  mean_context_tokens_ref: number | null;
  exact_match_mean: number | null;
  token_f1_mean: number | null;
  yes_no_accuracy: number | null;
  answerable_abstention_rate: number | null;
  unanswerable_abstention_rate: number | null;
  overall_abstention_rate: number | null;
  substantive_answer_coverage: number | null;
  substantive_citation_validity: number | null;
  substantive_citation_completeness: number | null;
  faithfulness_status: 'NOT_EVALUATED';
  automated_faithfulness: null;
  supported_answer_coverage: null;
}

export interface AnswerTypeBreakdownEntry {
  total: number;
  success: number;
  failed: number;
  abstained: number;
  exact_match_mean: number | null;
  token_f1_mean: number | null;
}

export interface CitationBlock {
  answer_level_all_valid: number;
  answer_level_any_invalid: number;
  missing_citations: number;
  answer_level_validity_rate: number | null;
  citation_id_total: number;
  citation_id_invalid: number;
  citation_id_level_validity_rate: number | null;
  answers_with_citations?: number;
  citation_id_valid?: number;
}

export interface CitationAuditEntry {
  original_scope_note: string;
  total_substantive_answers: number;
  substantive_answerable_items: number;
  substantive_unanswerable_items: number;
  substantive_answerable: CitationBlock;
  all_substantive_supplementary: CitationBlock;
  entailment_disclaimer: string;
}

export interface GapTierEntry {
  count: number;
  abstained: number;
  exact_match_mean: number | null;
  token_f1_mean: number | null;
}

export interface GapAuditEntry {
  original_7_bucket_counts: Record<string, number>;
  supplementary_4_tier_counts: Record<string, GapTierEntry>;
  supplementary_detailed_gap_counts: Record<string, number>;
  descriptive_correlations_answerable: {
    n: number;
    recall_vs_token_f1_spearman: number | null;
    recall_vs_token_f1_pearson: number | null;
    recall_vs_exact_match_spearman: number | null;
    recall_vs_abstention_spearman: number | null;
    causality_note: string;
  };
}

export interface PairedOptionCCI {
  defined: boolean;
  n_pairs: number;
  n_papers: number;
  resamples: number;
  seed: number;
  mean_diff_b_minus_a: number;
  ci_low: number;
  ci_high: number;
}

export interface LatencyBlock {
  api_latency_ms: {
    n: number;
    mean: number | null;
    median: number | null;
    p95: number | null;
    max: number | null;
  };
  retrieval_latency_ms: {
    n: number;
    mean: number | null;
    median: number | null;
    p95: number | null;
  };
  tokens_from_saved_predictions: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
  };
}

export interface Phase7CStatusResponse {
  status: 'pending' | 'completed';
  selected_option?: string;
  planned_configurations: number;
  planned_questions: number;
  planned_generations: number;
  planned_judgments: number;
  completed_generations: number;
  completed_judgments: number;
  failed_jobs?: number;
  missing_jobs?: number;
  cumulative_stage2_attempts?: number;
  transient_retries?: number;
  faculty_approval_method?: string | null;
  returned_model_versions?: Record<string, number>;
  judge_validation_status: 'INCONCLUSIVE_PROVISIONAL';
  faithfulness_status?: 'NOT_EVALUATED';
  exact_match: number | null;
  token_f1: number | null;
  automated_faithfulness?: null;
  supported_answer_coverage: number | null;
  faithfulness_substantive_valid: number | null;
  judge_based_abstention_appropriateness?: null;
  answerable_abstention_rate: number | null;
  unanswerable_abstention_rate: number | null;
  citation_completeness_rate: number | null;
  final_configuration_ranking: Array<Record<string, unknown>> | null;
  objective_metrics?: ObjectiveMetricRow[];
  answer_type_breakdown?: Record<string, Record<string, AnswerTypeBreakdownEntry>>;
  abstention_analysis?: Record<string, Record<string, unknown>>;
  citation_integrity_audit?: Record<string, CitationAuditEntry>;
  retrieval_answer_gap_audit?: Record<string, GapAuditEntry>;
  paired_statistical_results?: Record<
    string,
    {
      primary_objective: Record<string, PairedOptionCCI>;
      exploratory_supplementary: Record<string, PairedOptionCCI>;
    }
  >;
  latency_summary?: Record<string, LatencyBlock>;
  expenditure?: {
    tier?: string;
    project_display_name?: string;
    project_id?: string;
    estimated_paid_expenditure_usd?: number;
    verified_provider_billing_telemetry_available?: boolean;
    note?: string;
    groq_calls_made?: number;
    judge_calls_made?: number;
  };
  recommendations?: Record<string, unknown>;
  limitations: string[];
}

export interface ChartItem {
  chart_id: string;
  title: string;
  filename: string;
  group?: 'final_phase8b' | 'historical_phase8a';
  content_type: string;
}

export interface ChartListResponse {
  count: number;
  items: ChartItem[];
}

export interface FindingsReportResponse {
  report_id: string;
  content_type: string;
  sha256: string;
  markdown: string;
}

export type ChunkingStrategy = 'fixed_size' | 'section_aware' | 'semantic';
export type RetrievalMethod = 'bm25' | 'dense' | 'hybrid';
export type EmbeddingModelAlias = 'minilm_l6_v2' | 'bge_small_en_v1_5' | 'gte_small';

export interface DemoRetrieveRequest {
  paper_id: string;
  query: string;
  strategy: ChunkingStrategy;
  method: RetrievalMethod;
  embedding_model: EmbeddingModelAlias;
  top_k: number;
}

export interface RetrievedChunkDTO {
  rank: number;
  chunk_id: string;
  section_path: string;
  source_paragraph_ids: string[];
  text: string;
  score: number;
  score_type: 'bm25' | 'cosine_similarity' | 'rrf_rank_fusion';
  token_count: number;
}

export interface DemoRetrieveResponse {
  paper_id: string;
  split: 'dev';
  strategy: string;
  method: string;
  embedding_model: string | null;
  top_k: number;
  score_note: string;
  context_tokens_total: number;
  queue_wait_latency_ms: number;
  model_load_latency_ms: number;
  query_embedding_latency_ms: number;
  index_load_latency_ms: number;
  search_latency_ms: number;
  end_to_end_latency_ms: number;
  chunks: RetrievedChunkDTO[];
}
