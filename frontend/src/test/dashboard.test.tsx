import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { benchqaApi, clearApiCache } from '../api/client';
import { EndToEndExperimentsPage } from '../pages/EndToEndExperimentsPage';
import { HumanValidationPage } from '../pages/HumanValidationPage';
import { SandboxPage } from '../pages/SandboxPage';
import {
  formatDecimal,
  formatMs,
  formatPct,
  interpretCI,
  isValidSandboxConfig,
} from '../utils/format';
import { SafeMarkdown } from '../utils/safeMarkdown';

function mockJsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

describe('formatting & statistical guards', () => {
  it('never renders null or undefined metrics as zero', () => {
    expect(formatPct(null)).toBe('Pending');
    expect(formatPct(undefined)).toBe('Pending');
    expect(formatPct(0.8379)).toBe('83.79%');
    expect(formatDecimal(null)).toBe('—');
    expect(formatDecimal(0.4667, 4)).toBe('0.4667');
    expect(formatMs(17608.33)).toBe('17.61 s');
    expect(formatMs(0.108, 3)).toBe('0.108 ms');
  });

  it('flags bootstrap CIs spanning zero as inconclusive', () => {
    const base = {
      defined: true,
      n_questions: 400,
      n_papers: 144,
      resamples: 2000,
      confidence_level: 0.95,
      seed: 42,
    };
    expect(interpretCI({ ...base, mean_diff_g1_minus_g0: 0.0133, ci_low: -0.0184, ci_high: 0.0446 })).toBe('inconclusive');
    expect(interpretCI({ ...base, mean_diff_g1_minus_g0: 0.0271, ci_low: 0.0078, ci_high: 0.0459 })).toBe('positive');
    expect(interpretCI({ ...base, mean_diff_g1_minus_g0: -0.0601, ci_low: -0.1062, ci_high: -0.0123 })).toBe('negative');
    expect(interpretCI({ ...base, defined: false, mean_diff_g1_minus_g0: 0, ci_low: 0, ci_high: 0 })).toBe('undefined');
  });

  it('validates supported local sandbox configurations', () => {
    expect(isValidSandboxConfig('fixed_size', 'dense', 'bge_small_en_v1_5')).toBe(true);
    expect(isValidSandboxConfig('section_aware', 'dense', 'bge_small_en_v1_5')).toBe(false);
    expect(isValidSandboxConfig('semantic', 'hybrid', 'gte_small')).toBe(false);
    expect(isValidSandboxConfig('semantic', 'bm25', 'gte_small')).toBe(true);
    expect(isValidSandboxConfig('semantic', 'dense', 'minilm_l6_v2')).toBe(true);
  });
});

describe('SafeMarkdown security', () => {
  it('renders markup text safely without injecting script elements', () => {
    const { container } = render(
      <SafeMarkdown
        markdown={
          '# Heading\n\n<script>window.__xss=1</script> **bold**\n\n*`Macro F1 (Union*)`: sensitivity metric.*'
        }
      />,
    );
    expect(container.querySelector('script')).toBeNull();
    expect(screen.getByText('Heading')).toBeInTheDocument();
    expect(screen.getByText('bold')).toBeInTheDocument();
    expect(screen.getByText('Macro F1 (Union*)').tagName).toBe('CODE');
    expect(container.textContent).not.toContain('`');
  });

  it('renders numbered markdown items as an ordered list', () => {
    const { container } = render(
      <SafeMarkdown markdown={'1. First limitation.\n2. Second limitation.'} />,
    );
    const ol = container.querySelector('ol');
    expect(ol).not.toBeNull();
    expect(ol?.querySelectorAll('li').length).toBe(2);
  });
});

describe('API client & isolated page states (mocked exclusively in tests)', () => {
  beforeEach(() => {
    clearApiCache();
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('reports network failure cleanly when backend is offline', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(benchqaApi.getHealth()).rejects.toMatchObject({
      code: 'network_error',
      status: 0,
    });
  });

  it('renders honest pending state on EndToEndExperimentsPage without launch button', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        mockJsonResponse({
          status: 'pending',
          planned_configurations: 3,
          planned_questions: 96,
          planned_generations: 288,
          planned_judgments: 288,
          completed_generations: 0,
          completed_judgments: 0,
          judge_validation_status: 'INCONCLUSIVE_PROVISIONAL',
          exact_match: null,
          token_f1: null,
          supported_answer_coverage: null,
          faithfulness_substantive_valid: null,
          answerable_abstention_rate: null,
          unanswerable_abstention_rate: null,
          citation_completeness_rate: null,
          final_configuration_ranking: null,
          limitations: ['Phase 7C has not yet been executed.'],
        }),
      ),
    );
    render(
      <MemoryRouter>
        <EndToEndExperimentsPage />
      </MemoryRouter>,
    );
    await waitFor(() =>
      expect(
        screen.getByText(/Phase 7C Frozen Generation & Judging Has Not Been Executed/i),
      ).toBeInTheDocument(),
    );
    expect(screen.getByText(/Status: Pending execution/i)).toBeInTheDocument();
    expect(screen.getByText(/genuinely null \(Pending\)/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /run|launch|execute/i })).toBeNull();
  });

  it('renders INCONCLUSIVE warning and Undefined kappa on HumanValidationPage', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        mockJsonResponse({
          schema_version: '1.0.0',
          split: 'dev',
          final_judge_status: 'INCONCLUSIVE',
          judge_model: 'openai/gpt-oss-120b',
          judge_prompt: 'faithfulness_judge_v1',
          validated_independently: false,
          faculty_mentor_review_status: 'pending',
          cohorts: [
            {
              cohort: 'K5_G0_pilot_v3',
              substantive_n: 11,
              substantive_exact_agreement: 0.9091,
              substantive_ci_low: 0.7273,
              substantive_ci_high: 1.0,
              cohens_kappa: 0.0,
              quadratic_weighted_kappa: 0.0,
              binary_exact: 0.9091,
              binary_kappa: 0.0,
              macro_f1_ref_supported: 0.4762,
              macro_f1_classes_included: 'partially_supported,supported',
              abstention_n: 13,
              abstention_exact_agreement: 0.7692,
              abstention_kappa: 0.0,
              judge_status: 'INCONCLUSIVE_PROVISIONAL',
              macro_f1_union_sensitivity: 0.4762,
            },
            {
              cohort: 'K8_dev_pilot_v1',
              substantive_n: 16,
              substantive_exact_agreement: 0.875,
              substantive_ci_low: 0.6875,
              substantive_ci_high: 1.0,
              cohens_kappa: null,
              quadratic_weighted_kappa: null,
              binary_exact: 0.875,
              binary_kappa: null,
              macro_f1_ref_supported: 0.9333,
              macro_f1_classes_included: 'supported',
              abstention_n: 8,
              abstention_exact_agreement: 0.75,
              abstention_kappa: null,
              judge_status: 'INCONCLUSIVE_PROVISIONAL',
              macro_f1_union_sensitivity: 0.4667,
            },
          ],
          union_macro_f1_sensitivity: {
            datasets: {
              // Regression guard: G0_K5_n11 omits per_class_f1_under_union
              G0_K5_n11: {
                reference_supported_classes: ['partially_supported', 'supported'],
                predicted_classes: ['supported'],
                union_observed_classes: ['partially_supported', 'supported'],
                historical_reference_supported_macro_f1: 0.4762,
                sensitivity_union_macro_f1: 0.4762,
                delta: 0.0,
              },
            },
          },
          provenance_limitations: ['Identical comments observed.'],
        }),
      ),
    );
    render(
      <MemoryRouter>
        <HumanValidationPage />
      </MemoryRouter>,
    );
    await waitFor(() =>
      expect(
        screen.getAllByText(/Judge Status: INCONCLUSIVE — Provisional Automated Judge/i).length,
      ).toBeGreaterThanOrEqual(2),
    );
    expect(screen.getAllByText('Undefined').length).toBeGreaterThanOrEqual(2);
  });

  it('keeps live AI Generate Answer button disabled in SandboxPage', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation((url: string) => {
        if (url.includes('/api/benchmark/papers?')) {
          return Promise.resolve(
            mockJsonResponse({
              total: 1,
              offset: 0,
              limit: 50,
              items: [
                {
                  paper_id: '1603.04513',
                  title: 'Test Dev Paper',
                  split: 'dev',
                  section_count: 4,
                  paragraph_count: 20,
                  demo_retrieval_allowed: true,
                },
              ],
            }),
          );
        }
        return Promise.resolve(
          mockJsonResponse({
            paper_id: '1603.04513',
            title: 'Test Dev Paper',
            abstract: 'Abstract text.',
            split: 'dev',
            section_count: 4,
            paragraph_count: 20,
            sections: [],
            demo_retrieval_allowed: true,
            note: null,
          }),
        );
      }),
    );
    render(
      <MemoryRouter>
        <SandboxPage />
      </MemoryRouter>,
    );
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Generate Answer/i })).toBeDisabled(),
    );
    expect(screen.getByRole('button', { name: /Retrieve Evidence/i })).toBeEnabled();
  });

  it('renders completed Option C results with explicit NOT EVALUATED faithfulness labels', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        mockJsonResponse({
          status: 'completed',
          selected_option: 'Option_C',
          planned_configurations: 3,
          planned_questions: 96,
          planned_generations: 288,
          planned_judgments: 0,
          completed_generations: 288,
          completed_judgments: 0,
          failed_jobs: 0,
          missing_jobs: 0,
          cumulative_stage2_attempts: 311,
          transient_retries: 23,
          faculty_approval_method: 'verbal (owner-reported)',
          returned_model_versions: { 'gemini-3.5-flash-lite': 288 },
          judge_validation_status: 'INCONCLUSIVE_PROVISIONAL',
          faithfulness_status: 'NOT_EVALUATED',
          exact_match: null,
          token_f1: null,
          automated_faithfulness: null,
          supported_answer_coverage: null,
          faithfulness_substantive_valid: null,
          judge_based_abstention_appropriateness: null,
          answerable_abstention_rate: null,
          unanswerable_abstention_rate: null,
          citation_completeness_rate: null,
          final_configuration_ranking: null,
          objective_metrics: [
            {
              config_id: 'C1_bm25_k8',
              label: 'BM25 (Sparse, K=8)',
              total_records: 96,
              success_count: 96,
              failed_count: 0,
              missing_count: 0,
              recall_at_8_mean: 0.7545,
              mrr_at_8_mean: 0.3942,
              coverage_weighted_recall_at_8: 0.6542,
              mean_context_tokens_ref: 2023.18,
              exact_match_mean: 0.025,
              token_f1_mean: 0.1738,
              yes_no_accuracy: 0.5,
              answerable_abstention_rate: 0.275,
              unanswerable_abstention_rate: 0.5625,
              overall_abstention_rate: 0.3229,
              substantive_answer_coverage: 0.6771,
              substantive_citation_validity: 0.9138,
              substantive_citation_completeness: 1.0,
              faithfulness_status: 'NOT_EVALUATED',
              automated_faithfulness: null,
              supported_answer_coverage: null,
            },
          ],
          answer_type_breakdown: {},
          abstention_analysis: {},
          citation_integrity_audit: {},
          retrieval_answer_gap_audit: {},
          paired_statistical_results: {},
          latency_summary: {
            C1_bm25_k8: {
              api_latency_ms: { n: 96, mean: 2503.65, median: 1798.88, p95: 5829.73, max: 16572.92 },
              retrieval_latency_ms: { n: 96, mean: 0.277, median: 0.242, p95: 0.47 },
              tokens_from_saved_predictions: {
                input_tokens: 256878,
                output_tokens: 9388,
                total_tokens: 266266,
              },
            },
          },
          expenditure: { estimated_paid_expenditure_usd: 0.0, groq_calls_made: 0, judge_calls_made: 0 },
          limitations: ['Automated faithfulness is NOT_EVALUATED under Option C.'],
        }),
      ),
    );
    render(
      <MemoryRouter>
        <EndToEndExperimentsPage />
      </MemoryRouter>,
    );
    await waitFor(() =>
      expect(screen.getByText(/Status: COMPLETED \(288\/288\)/i)).toBeInTheDocument(),
    );
    expect(screen.getAllByText(/NOT EVALUATED/i).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/288 \/ 288/)).toBeInTheDocument();
  });
});
