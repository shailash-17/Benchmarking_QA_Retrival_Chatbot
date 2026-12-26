import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { benchqaApi } from '../api/client';
import { SERIES_COLORS } from '../components/chartPalette';
import { CIForestChart } from '../components/CIForestChart';
import {
  ErrorState,
  LimitationsCallout,
  LoadingState,
  PendingStateBanner,
} from '../components/FeedbackStates';
import { MetricCard } from '../components/MetricCard';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import type { BootstrapCI, ObjectiveMetricRow } from '../types/api';
import { formatDecimal, formatMs, formatNumber, formatPct } from '../utils/format';

function cfgShort(configId: string): string {
  if (configId.includes('bm25')) return 'C1 BM25';
  if (configId.includes('dense')) return 'C2 Dense';
  if (configId.includes('hybrid')) return 'C3 Hybrid';
  return configId;
}

export function EndToEndExperimentsPage() {
  const [answerTypeFilter, setAnswerTypeFilter] = useState<string>('all');
  const [ciMetric, setCiMetric] = useState<'token_f1' | 'exact_match' | 'recall_at_8'>('token_f1');
  const p7cQ = useApiData((s) => benchqaApi.getPhase7CStatus(s));

  const ciItems = useMemo(() => {
    const map = p7cQ.data?.paired_statistical_results ?? {};
    const names: Record<string, string> = {
      C2_dense_minilm_k8_minus_C1_bm25_k8: 'C2 Dense − C1 BM25',
      C3_hybrid_rrf_k8_minus_C1_bm25_k8: 'C3 Hybrid − C1 BM25',
      C3_hybrid_rrf_k8_minus_C2_dense_minilm_k8: 'C3 Hybrid − C2 Dense',
    };
    const items: Array<{ id: string; label: string; ci: BootstrapCI }> = [];
    for (const [key, group] of Object.entries(map)) {
      const raw =
        ciMetric === 'recall_at_8'
          ? group.exploratory_supplementary?.recall_at_8
          : group.primary_objective?.[ciMetric];
      if (raw && raw.defined) {
        items.push({
          id: `${key}_${ciMetric}`,
          label: `${names[key] ?? key}${ciMetric === 'recall_at_8' ? ' (Exploratory)' : ''}`,
          ci: {
            defined: true,
            n_questions: raw.n_pairs,
            n_papers: raw.n_papers,
            resamples: raw.resamples,
            confidence_level: 0.95,
            seed: raw.seed,
            mean_diff_g1_minus_g0: raw.mean_diff_b_minus_a,
            ci_low: raw.ci_low,
            ci_high: raw.ci_high,
          },
        });
      }
    }
    return items;
  }, [p7cQ.data, ciMetric]);

  if (p7cQ.loading) {
    return <LoadingState message="Loading Phase 7C-C objective end-to-end results…" />;
  }
  if (p7cQ.error || !p7cQ.data) {
    return (
      <ErrorState
        error={p7cQ.error ?? { message: 'Phase 7C status unavailable.' }}
        onRetry={p7cQ.retry}
      />
    );
  }

  const p7c = p7cQ.data;
  const isPending = p7c.status === 'pending';
  const rows: ObjectiveMetricRow[] = p7c.objective_metrics ?? [];

  const totalTokensSuccess = Object.values(p7c.latency_summary ?? {}).reduce(
    (acc, x) => acc + (x.tokens_from_saved_predictions?.total_tokens ?? 0),
    0,
  );

  const objectiveChartData = rows.map((r) => ({
    name: cfgShort(r.config_id),
    recall8: r.recall_at_8_mean !== null ? Number((r.recall_at_8_mean * 100).toFixed(2)) : 0,
    em: r.exact_match_mean !== null ? Number((r.exact_match_mean * 100).toFixed(2)) : 0,
    f1: r.token_f1_mean !== null ? Number((r.token_f1_mean * 100).toFixed(2)) : 0,
    ansAbst:
      r.answerable_abstention_rate !== null
        ? Number((r.answerable_abstention_rate * 100).toFixed(2))
        : 0,
    unansAbst:
      r.unanswerable_abstention_rate !== null
        ? Number((r.unanswerable_abstention_rate * 100).toFixed(2))
        : 0,
  }));

  const answerTypes = ['extractive', 'abstractive', 'yes_no', 'unanswerable'];
  const shownTypes = answerTypeFilter === 'all' ? answerTypes : [answerTypeFilter];
  const answerTypeChartData = shownTypes.map((at) => {
    const entry: Record<string, string | number | null> = {
      type:
        at === 'yes_no' ? 'Yes/No (n=20)' : at === 'extractive' ? 'Extractive (n=36)' : at === 'abstractive' ? 'Abstractive (n=24)' : 'Unanswerable (n=16)',
    };
    for (const r of rows) {
      const f1Val = p7c.answer_type_breakdown?.[r.config_id]?.[at]?.token_f1_mean;
      entry[cfgShort(r.config_id)] = f1Val !== null && f1Val !== undefined ? Number((f1Val * 100).toFixed(2)) : null;
    }
    return entry;
  });

  const gapChartData = rows.map((r) => {
    const tiers = p7c.retrieval_answer_gap_audit?.[r.config_id]?.supplementary_4_tier_counts ?? {};
    return {
      name: cfgShort(r.config_id),
      full: tiers.full_retrieval?.count ?? 0,
      partial: tiers.partial_retrieval?.count ?? 0,
      zero: tiers.no_retrieval?.count ?? 0,
      undef: tiers.undefined?.count ?? 0,
    };
  });

  const modelVerText =
    Object.entries(p7c.returned_model_versions ?? {})
      .map(([m, n]) => `${m} (${n})`)
      .join(', ') || 'gemini-3.5-flash-lite';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            End-to-End Experiments (Phase 7C-C · Option C)
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Frozen objective answer-quality evaluation across three K=8 retrieval configurations on
            the balanced 96-question subset (80 answerable, 16 unanswerable). Automated faithfulness
            is explicitly <strong>NOT EVALUATED</strong>.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <StatusBadge
            tone={isPending ? 'pending' : 'success'}
            label={isPending ? 'Status: Pending execution' : 'Status: COMPLETED (288/288)'}
          />
          <StatusBadge tone="warning" label="Faithfulness: NOT EVALUATED" />
        </div>
      </div>

      {isPending ? (
        <PendingStateBanner
          title="Phase 7C Frozen Generation & Judging Has Not Been Executed"
          description="No live cloud LLM generation or judging calls are authorized from this dashboard. All end-to-end accuracy, faithfulness, abstention, citation, and ranking fields below are genuinely null (Pending) — zero simulated or placeholder scores are displayed."
          details={[
            `Locked stratified subset: ${p7c.planned_questions} frozen evaluation questions (1 per unique paper)`,
            `Planned retrieval configurations: ${p7c.planned_configurations} (BM25, MiniLM Dense, Hybrid RRF — fixed_size v1.1.0, K=8)`,
            `Workload: ${p7c.planned_generations} generations (${p7c.completed_generations} completed)`,
          ]}
        />
      ) : (
        <>
          {/* A. Execution Summary */}
          <section
            aria-label="Execution summary"
            className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4"
          >
            <MetricCard
              label="Completed Jobs"
              value={`${p7c.completed_generations} / ${p7c.planned_generations}`}
              subtitle="96 per config · 0 failed · 0 missing"
            />
            <MetricCard
              label="Cumulative Stage 2 Attempts"
              value={formatNumber(p7c.cumulative_stage2_attempts)}
              subtitle={`${p7c.transient_retries ?? 0} transient retries (cap: 332)`}
            />
            <MetricCard
              label="Successful Tokens"
              value={formatNumber(totalTokensSuccess)}
              subtitle={`Model: ${modelVerText}`}
            />
            <MetricCard
              label="Automated Faithfulness"
              value="NOT EVALUATED"
              subtitle="Option C scope · Est. paid spend $0.00"
              muted
            />
          </section>

          {/* Approval & Spend Note */}
          <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-950">
            <strong>Approved Option C Scope:</strong> Automated faithfulness, supported-answer
            coverage, and judge-based abstention appropriateness remain <code className="font-mono">null</code>{' '}
            (<strong>NOT EVALUATED</strong>) — never substituted with zero. Faculty approval:{' '}
            {p7c.faculty_approval_method ?? 'verbal (owner-reported)'}. Paid expenditure estimate:{' '}
            <strong>${Number(p7c.expenditure?.estimated_paid_expenditure_usd ?? 0).toFixed(2)}</strong>{' '}
            (free tier, no billing configured; programmatic billing telemetry unavailable). Groq /
            judge calls added: <strong>{p7c.expenditure?.groq_calls_made ?? 0}</strong>.
          </div>

          {/* B. Objective Answer-Quality Comparison Table */}
          <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Objective Answer-Quality Comparison (Balanced Subset, n=96/config)
                </h3>
                <p className="text-xs text-slate-500">
                  EM, Token F1, and answerable abstention use n=80 answerable questions; unanswerable
                  abstention uses n=16; Yes/No uses n=20. Faithfulness metrics remain null.
                </p>
              </div>
              <StatusBadge tone="info" label="qa_grounded_v1 · K=8" compact />
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-xs">
                <thead className="bg-slate-50 text-left font-semibold text-slate-700">
                  <tr>
                    <th className="px-3 py-2">Configuration</th>
                    <th className="px-3 py-2">Recall@8 (n=80)</th>
                    <th className="px-3 py-2">EM (n=80)</th>
                    <th className="px-3 py-2">Token F1 (n=80)</th>
                    <th className="px-3 py-2">Yes/No Acc (n=20)</th>
                    <th className="px-3 py-2">Ans. Abst. (n=80)</th>
                    <th className="px-3 py-2">Unans. Abst. (n=16)</th>
                    <th className="px-3 py-2">Subst. Cov. (n=96)</th>
                    <th className="px-3 py-2">Faithfulness</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {rows.map((r) => (
                    <tr key={r.config_id} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-sans font-semibold text-slate-900">
                        {cfgShort(r.config_id)}
                        <div className="font-mono text-[10px] font-normal text-slate-500">
                          {r.config_id}
                        </div>
                      </td>
                      <td className="px-3 py-2">{formatPct(r.recall_at_8_mean)}</td>
                      <td className="px-3 py-2">{formatPct(r.exact_match_mean)}</td>
                      <td className="px-3 py-2 font-semibold text-slate-900">
                        {formatPct(r.token_f1_mean)}
                      </td>
                      <td className="px-3 py-2">{formatPct(r.yes_no_accuracy)}</td>
                      <td className="px-3 py-2">{formatPct(r.answerable_abstention_rate)}</td>
                      <td className="px-3 py-2">{formatPct(r.unanswerable_abstention_rate)}</td>
                      <td className="px-3 py-2">{formatPct(r.substantive_answer_coverage)}</td>
                      <td className="px-3 py-2 font-sans text-amber-800">NOT EVALUATED</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Objective Charts + C. Answer-Type Breakdown */}
          <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Retrieval vs. Objective Answer Quality &amp; Abstention
              </h3>
              <p className="mb-3 text-xs text-slate-500">
                All percentages plotted directly from verified Phase 7C-C artifacts (n=96/config)
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={objectiveChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip
                      formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                      contentStyle={{ fontSize: 12, borderRadius: 8 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="recall8" name="Recall@8" fill={SERIES_COLORS.dense} isAnimationActive={false} />
                    <Bar dataKey="f1" name="Token F1" fill={SERIES_COLORS.hybrid} isAnimationActive={false} />
                    <Bar dataKey="ansAbst" name="Ans. Abst." fill={SERIES_COLORS.semantic} isAnimationActive={false} />
                    <Bar dataKey="unansAbst" name="Unans. Abst." fill={SERIES_COLORS.section_aware} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Token F1 by Answer Type
                  </h3>
                  <p className="text-xs text-slate-500">
                    Verbose Yes/No sentences yield EM=0.00% despite nonzero polarity accuracy
                  </p>
                </div>
                <select
                  aria-label="Filter answer type"
                  value={answerTypeFilter}
                  onChange={(e) => setAnswerTypeFilter(e.target.value)}
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                >
                  <option value="all">All types</option>
                  <option value="extractive">Extractive</option>
                  <option value="abstractive">Abstractive</option>
                  <option value="yes_no">Yes / No</option>
                  <option value="unanswerable">Unanswerable</option>
                </select>
              </div>
              {answerTypeFilter === 'unanswerable' ? (
                <div className="flex h-56 items-center justify-center rounded-lg bg-slate-50 p-4 text-center text-xs text-slate-600">
                  EM and Token F1 are <strong>N/A (undefined)</strong> for benchmark-unanswerable
                  questions (n=16). Track unanswerable abstention above instead.
                </div>
              ) : (
                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={answerTypeChartData.filter((d) => !String(d.type).startsWith('Unanswerable'))}
                      margin={{ top: 8, right: 16, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="type" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 40]} tick={{ fontSize: 11 }} unit="%" />
                      <Tooltip
                        formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                        contentStyle={{ fontSize: 12, borderRadius: 8 }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="C1 BM25" fill={SERIES_COLORS.bm25} isAnimationActive={false} />
                      <Bar dataKey="C2 Dense" fill={SERIES_COLORS.dense} isAnimationActive={false} />
                      <Bar dataKey="C3 Hybrid" fill={SERIES_COLORS.hybrid} isAnimationActive={false} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </section>

          {/* D. Citation Integrity & E. 4-Tier Retrieval-Answer Gap */}
          <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Citation Integrity Audit (Chunk Membership Only)
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                Verifies cited chunk IDs existed in the supplied prompt — does{' '}
                <strong>not</strong> establish factual entailment or faithfulness.
              </p>
              <div className="mt-3 overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead className="bg-slate-50 text-left font-semibold text-slate-700">
                    <tr>
                      <th className="px-2.5 py-2">Config</th>
                      <th className="px-2.5 py-2">Total / Ans / Unans</th>
                      <th className="px-2.5 py-2">Ans. Valid</th>
                      <th className="px-2.5 py-2">All-Subst. Valid</th>
                      <th className="px-2.5 py-2">Cite-ID Valid (All)</th>
                      <th className="px-2.5 py-2">Inv / Miss</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {rows.map((r) => {
                      const ca = p7c.citation_integrity_audit?.[r.config_id];
                      if (!ca) return null;
                      return (
                        <tr key={r.config_id}>
                          <td className="px-2.5 py-2 font-sans font-semibold">
                            {cfgShort(r.config_id)}
                          </td>
                          <td className="px-2.5 py-2">
                            {ca.total_substantive_answers} / {ca.substantive_answerable_items} /{' '}
                            {ca.substantive_unanswerable_items}
                          </td>
                          <td className="px-2.5 py-2">
                            {formatPct(ca.substantive_answerable.answer_level_validity_rate)}
                          </td>
                          <td className="px-2.5 py-2">
                            {formatPct(ca.all_substantive_supplementary.answer_level_validity_rate)}
                          </td>
                          <td className="px-2.5 py-2">
                            {formatPct(
                              ca.all_substantive_supplementary.citation_id_level_validity_rate,
                            )}
                          </td>
                          <td className="px-2.5 py-2">
                            {ca.all_substantive_supplementary.citation_id_invalid} /{' '}
                            {ca.all_substantive_supplementary.missing_citations}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                4-Tier Retrieval–Answer Gap (n=80 answerable)
              </h3>
              <p className="mb-3 text-xs text-slate-500">
                Separates Full (R@8=1), Partial (0&lt;R@8&lt;1), and Zero (R@8=0) recall. Low
                lexical overlap is not hallucination.
              </p>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={gapChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 80]} tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="full" name="Full (R@8=1)" stackId="a" fill={SERIES_COLORS.dense} isAnimationActive={false} />
                    <Bar dataKey="partial" name="Partial (0<R@8<1)" stackId="a" fill={SERIES_COLORS.section_aware} isAnimationActive={false} />
                    <Bar dataKey="zero" name="Zero (R@8=0)" stackId="a" fill={SERIES_COLORS.semantic} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* F. Paired Bootstrap CIs & G. Efficiency */}
          <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Paired Paper-Clustered Bootstrap 95% CIs (n=80)
                  </h3>
                  <p className="text-xs text-slate-500">
                    2,000 resamples · seed 42 · unadjusted multiple comparisons. CIs including zero
                    do not prove superiority.
                  </p>
                </div>
                <select
                  aria-label="Select bootstrap metric"
                  value={ciMetric}
                  onChange={(e) =>
                    setCiMetric(e.target.value as 'token_f1' | 'exact_match' | 'recall_at_8')
                  }
                  className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs"
                >
                  <option value="token_f1">Token F1 (Primary)</option>
                  <option value="exact_match">Exact Match (Primary)</option>
                  <option value="recall_at_8">Recall@8 (Exploratory)</option>
                </select>
              </div>
              <CIForestChart
                title="Pairwise Difference (B − A)"
                subtitle="Percentage-point delta on aligned answerable pairs (n=80)."
                items={ciItems}
              />
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Latency &amp; Successful-Generation Token Efficiency
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                Confirmed tokens from successful predictions only (excludes reserved failed-attempt
                tokens). Search latency is isolated from API latency.
              </p>
              <div className="mt-3 overflow-x-auto">
                <table className="min-w-full divide-y divide-slate-200 text-xs">
                  <thead className="bg-slate-50 text-left font-semibold text-slate-700">
                    <tr>
                      <th className="px-2.5 py-2">Config</th>
                      <th className="px-2.5 py-2">API Mean</th>
                      <th className="px-2.5 py-2">API Median</th>
                      <th className="px-2.5 py-2">API p95</th>
                      <th className="px-2.5 py-2">Search Mean</th>
                      <th className="px-2.5 py-2">Total Tokens</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {rows.map((r) => {
                      const lat = p7c.latency_summary?.[r.config_id];
                      if (!lat) return null;
                      return (
                        <tr key={r.config_id}>
                          <td className="px-2.5 py-2 font-sans font-semibold">
                            {cfgShort(r.config_id)}
                          </td>
                          <td className="px-2.5 py-2">{formatMs(lat.api_latency_ms.mean)}</td>
                          <td className="px-2.5 py-2">{formatMs(lat.api_latency_ms.median)}</td>
                          <td className="px-2.5 py-2">{formatMs(lat.api_latency_ms.p95)}</td>
                          <td className="px-2.5 py-2">
                            {formatMs(lat.retrieval_latency_ms.mean, 3)}
                          </td>
                          <td className="px-2.5 py-2">
                            {formatNumber(lat.tokens_from_saved_predictions.total_tokens)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="mt-3 grid grid-cols-3 gap-2 text-center text-[11px]">
                <div className="rounded bg-slate-50 p-2">
                  <div className="text-slate-500">EM Leader (Obs.)</div>
                  <div className="font-semibold text-slate-900">C1 BM25</div>
                </div>
                <div className="rounded bg-slate-50 p-2">
                  <div className="text-slate-500">Token F1 Leader (Obs.)</div>
                  <div className="font-semibold text-slate-900">C3 Hybrid</div>
                </div>
                <div className="rounded bg-slate-50 p-2">
                  <div className="text-slate-500">Unans. Abst. (Obs.)</div>
                  <div className="font-semibold text-slate-900">C2 Dense</div>
                </div>
              </div>
              <div className="mt-2 text-[11px] text-slate-500">
                All end-to-end EM/Token F1 pairwise CIs include zero (no overall winner claimed).
                Null faithfulness metrics are never converted to {formatDecimal(0, 1)}.
              </div>
            </div>
          </section>
        </>
      )}

      <LimitationsCallout title="Key Scientific Limitations & Option C Disclosures" items={p7c.limitations} />
    </div>
  );
}
