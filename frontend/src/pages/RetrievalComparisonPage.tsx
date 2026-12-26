import { Download } from 'lucide-react';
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
import { getMethodColor, SERIES_COLORS } from '../components/chartPalette';
import { CIForestChart } from '../components/CIForestChart';
import { DataTable, type ColumnDef } from '../components/DataTable';
import {
  EmptyState,
  ErrorState,
  LimitationsCallout,
  LoadingState,
} from '../components/FeedbackStates';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import type { RetrievalRow } from '../types/api';
import {
  downloadCsv,
  formatMs,
  formatNumber,
  formatPct,
  labelEmbedding,
  labelMethod,
  labelStrategy,
} from '../utils/format';

export function RetrievalComparisonPage() {
  const [selectedK, setSelectedK] = useState<number>(8);
  const [strategyFilter, setStrategyFilter] = useState<string>('fixed_size');
  const [methodFilter, setMethodFilter] = useState<string>('all');
  const [ciMetric, setCiMetric] = useState<'recall_at_8' | 'mrr_at_8' | 'coverage_weighted_recall_at_8'>(
    'recall_at_8',
  );

  const extQ = useApiData((s) => benchqaApi.getRetrievalExtended(undefined, s));
  const bootQ = useApiData((s) => benchqaApi.getBootstrap(s));
  const brkQ = useApiData((s) => benchqaApi.getBreakdowns(s));
  const p7cQ = useApiData((s) => benchqaApi.getPhase7CStatus(s));

  const filteredRows = useMemo(() => {
    const all = extQ.data?.rows ?? [];
    return all.filter((r) => {
      if (selectedK !== 0 && r.top_k !== selectedK) return false;
      if (strategyFilter !== 'all' && r.strategy !== strategyFilter) return false;
      if (methodFilter !== 'all' && r.method !== methodFilter) return false;
      return true;
    });
  }, [extQ.data, selectedK, strategyFilter, methodFilter]);

  // Controlled Study B chart (always fixed_size + minilm/none across K=selectedK or K=8)
  const studyBChartData = useMemo(() => {
    const k = selectedK === 0 ? 8 : selectedK;
    const all = extQ.data?.rows ?? [];
    return ['bm25', 'dense', 'hybrid']
      .map((method) =>
        all.find(
          (r) =>
            r.strategy === 'fixed_size' &&
            r.method === method &&
            r.top_k === k &&
            (method === 'bm25' || r.embedding === 'minilm_l6_v2'),
        ),
      )
      .filter((r): r is RetrievalRow => Boolean(r))
      .map((r) => ({
        name: labelMethod(r.method),
        method: r.method,
        recall: Number((r.recall_at_k * 100).toFixed(2)),
        mrr: Number((r.mrr_at_k * 100).toFixed(2)),
        coverage: Number((r.coverage_weighted_recall_at_k * 100).toFixed(2)),
      }));
  }, [extQ.data, selectedK]);

  const breakdownChartData = useMemo(() => {
    const bd = brkQ.data?.answer_type_breakdowns_k8 ?? {};
    const cfgKeys = [
      { key: 'fixed_size__minilm_l6_v2__bm25', name: 'BM25' },
      { key: 'fixed_size__minilm_l6_v2__dense', name: 'Dense' },
      { key: 'fixed_size__minilm_l6_v2__hybrid_rrf', name: 'Hybrid RRF' },
    ];
    return ['extractive', 'abstractive', 'yes_no'].map((atype) => {
      const entry: Record<string, string | number> = {
        answerType:
          atype === 'yes_no' ? 'Yes / No (n=57)' : atype === 'extractive' ? 'Extractive (n=266)' : 'Abstractive (n=77)',
      };
      for (const c of cfgKeys) {
        const val = bd[c.key]?.[atype]?.recall_at_8;
        if (val !== undefined) entry[c.name] = Number((val * 100).toFixed(2));
      }
      return entry;
    });
  }, [brkQ.data]);

  const ciItems = useMemo(() => {
    const map = bootQ.data?.primary_k8 ?? {};
    const labelMap: Record<string, string> = {
      fixed_size__minilm_l6_v2__bm25_minus_baseline_K8: 'BM25 − MiniLM Dense (K=8)',
      fixed_size__minilm_l6_v2__hybrid_rrf_minus_baseline_K8: 'Hybrid RRF − MiniLM Dense (K=8)',
      section_aware__minilm_l6_v2__dense_minus_baseline_K8: 'Section-aware − Fixed-size (K=8)',
      semantic__minilm_l6_v2__dense_minus_baseline_K8: 'Semantic − Fixed-size (K=8)',
      fixed_size__bge_small_en_v1_5__dense_minus_baseline_K8: 'BGE-small − MiniLM (K=8)',
      fixed_size__gte_small__dense_minus_baseline_K8: 'GTE-small − MiniLM (K=8)',
    };
    return Object.entries(map)
      .filter(([id, metrics]) => metrics[ciMetric]?.defined && id in labelMap)
      .map(([id, metrics]) => ({
        id,
        label: labelMap[id],
        ci: metrics[ciMetric],
      }));
  }, [bootQ.data, ciMetric]);

  if (extQ.loading || bootQ.loading || brkQ.loading) {
    return <LoadingState message="Loading frozen retrieval comparison matrix…" />;
  }
  const err = extQ.error || bootQ.error || brkQ.error;
  if (err) {
    return (
      <ErrorState
        error={err}
        onRetry={() => {
          extQ.retry();
          bootQ.retry();
          brkQ.retry();
        }}
      />
    );
  }

  const columns: ColumnDef<RetrievalRow>[] = [
    {
      key: 'strategy',
      label: 'Chunking',
      sortValue: (r) => r.strategy,
      render: (r) => <span className="font-medium text-slate-800">{labelStrategy(r.strategy)}</span>,
    },
    {
      key: 'method',
      label: 'Method',
      sortValue: (r) => r.method,
      render: (r) => labelMethod(r.method),
    },
    {
      key: 'embedding',
      label: 'Embedding',
      sortValue: (r) => r.embedding,
      render: (r) => (
        <span className="font-mono text-[11px]">{labelEmbedding(r.embedding)}</span>
      ),
    },
    {
      key: 'top_k',
      label: 'K',
      align: 'right',
      sortValue: (r) => r.top_k,
      render: (r) => r.top_k,
    },
    {
      key: 'recall_at_k',
      label: 'Recall@K',
      align: 'right',
      sortValue: (r) => r.recall_at_k,
      render: (r) => <span className="font-semibold text-slate-900">{formatPct(r.recall_at_k)}</span>,
    },
    {
      key: 'mrr_at_k',
      label: 'MRR@K',
      align: 'right',
      sortValue: (r) => r.mrr_at_k,
      render: (r) => formatPct(r.mrr_at_k),
    },
    {
      key: 'coverage_weighted_recall_at_k',
      label: 'Char Coverage',
      align: 'right',
      sortValue: (r) => r.coverage_weighted_recall_at_k,
      render: (r) => formatPct(r.coverage_weighted_recall_at_k),
    },
    {
      key: 'mean_context_tokens_ref',
      label: 'Mean Tokens',
      align: 'right',
      sortValue: (r) => r.mean_context_tokens_ref,
      render: (r) => formatNumber(r.mean_context_tokens_ref, 1),
    },
    {
      key: 'search_latency_ms_mean',
      label: 'Search Latency',
      align: 'right',
      sortValue: (r) => r.search_latency_ms_mean,
      render: (r) => formatMs(r.search_latency_ms_mean, 3),
    },
    {
      key: 'defined_denominator',
      label: 'n',
      align: 'right',
      sortValue: (r) => r.defined_denominator,
      render: (r) => r.defined_denominator,
    },
  ];

  const handleExport = () => {
    downloadCsv(
      'benchqa_retrieval_filtered.csv',
      [
        'config_id',
        'strategy',
        'method',
        'embedding',
        'top_k',
        'defined_denominator',
        'recall_at_k',
        'mrr_at_k',
        'coverage_weighted_recall_at_k',
        'mean_context_tokens_ref',
        'search_latency_ms_mean',
      ],
      filteredRows.map((r) => [
        r.config_id,
        r.strategy,
        r.method,
        r.embedding,
        r.top_k,
        r.defined_denominator,
        r.recall_at_k,
        r.mrr_at_k,
        r.coverage_weighted_recall_at_k,
        r.mean_context_tokens_ref,
        r.search_latency_ms_mean,
      ]),
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Retrieval Comparison</h2>
          <p className="mt-1 text-sm text-slate-600">
            Controlled comparison of sparse BM25, dense FAISS, and hybrid RRF retrieval on the
            frozen evaluation split (n=400 eligible questions across 144 papers).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge tone="info" label="Phase 7A · Frozen Eval" />
          <button
            type="button"
            onClick={handleExport}
            disabled={filteredRows.length === 0}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Export CSV
          </button>
        </div>
      </div>

      {/* Filters */}
      <section className="flex flex-wrap items-end gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div>
          <label htmlFor="ret-k" className="block text-[11px] font-semibold uppercase text-slate-600">
            Top-K
          </label>
          <select
            id="ret-k"
            value={selectedK}
            onChange={(e) => setSelectedK(Number(e.target.value))}
            className="mt-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-800"
          >
            <option value={3}>K = 3</option>
            <option value={5}>K = 5</option>
            <option value={8}>K = 8 (baseline)</option>
            <option value={10}>K = 10</option>
            <option value={0}>All K values</option>
          </select>
        </div>
        <div>
          <label
            htmlFor="ret-strat"
            className="block text-[11px] font-semibold uppercase text-slate-600"
          >
            Chunking Strategy
          </label>
          <select
            id="ret-strat"
            value={strategyFilter}
            onChange={(e) => setStrategyFilter(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-800"
          >
            <option value="fixed_size">Fixed-size (baseline)</option>
            <option value="section_aware">Section-aware</option>
            <option value="semantic">Semantic</option>
            <option value="all">All strategies</option>
          </select>
        </div>
        <div>
          <label
            htmlFor="ret-method"
            className="block text-[11px] font-semibold uppercase text-slate-600"
          >
            Retrieval Method
          </label>
          <select
            id="ret-method"
            value={methodFilter}
            onChange={(e) => setMethodFilter(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-800"
          >
            <option value="all">All methods</option>
            <option value="bm25">BM25</option>
            <option value="dense">Dense (FAISS)</option>
            <option value="hybrid">Hybrid (RRF)</option>
          </select>
        </div>
        <div className="ml-auto text-xs text-slate-500">
          Showing <strong className="text-slate-800">{filteredRows.length}</strong> of{' '}
          {extQ.data?.count ?? 0} rows
        </div>
      </section>

      {/* Study B & Answer-Type charts */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Controlled Study B: BM25 vs Dense vs Hybrid RRF (K={selectedK === 0 ? 8 : selectedK})
          </h3>
          <p className="mb-3 text-xs text-slate-500">
            Fixed-size chunking · MiniLM where applicable (BM25 uses no embedding) · n=400
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={studyBChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="recall" name="Recall@K" fill={SERIES_COLORS.dense} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="mrr" name="MRR@K" fill={SERIES_COLORS.section_aware} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar
                  dataKey="coverage"
                  name="Char Coverage"
                  fill={SERIES_COLORS.semantic}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Recall@8 by Answer Type (Fixed-size, n=400)
          </h3>
          <p className="mb-3 text-xs text-slate-500">
            Extractive (n=266), Abstractive (n=77), Yes/No (n=57) · 70 questions undefined
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={breakdownChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="answerType" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="BM25" fill={getMethodColor('bm25')} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Dense" fill={getMethodColor('dense')} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Hybrid RRF" fill={getMethodColor('hybrid')} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Sortable table */}
      {filteredRows.length === 0 ? (
        <EmptyState
          title="No matching configurations"
          description="Adjust the Top-K, chunking strategy, or retrieval method filters above."
        />
      ) : (
        <DataTable
          caption="Extended frozen retrieval evaluation results"
          rows={filteredRows}
          columns={columns}
          rowKey={(r) => `${r.config_id}__k${r.top_k}`}
          defaultSortKey="recall_at_k"
        />
      )}

      {/* Separate Balanced Generation Subset Comparison (n=96 / 80 answerable) */}
      {(p7cQ.data?.objective_metrics?.length ?? 0) > 0 && (
        <section className="rounded-xl border border-indigo-200 bg-indigo-50/40 p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Balanced Generation Subset Retrieval (Strictly Separate Population: n=96 / 80 answerable)
              </h3>
              <p className="text-xs text-slate-600">
                Do not combine these denominators with the full frozen retrieval benchmark (470
                total / 400 primary retrieval-eligible). Fixed-size v1.1.0, K=8.
              </p>
            </div>
            <StatusBadge tone="info" label="Subset n=96 (80 ans.)" compact />
          </div>
          <div className="overflow-x-auto rounded-lg border border-indigo-100 bg-white">
            <table className="min-w-full divide-y divide-slate-200 text-xs">
              <thead className="bg-slate-50 text-left font-semibold text-slate-700">
                <tr>
                  <th className="px-3 py-2">Config</th>
                  <th className="px-3 py-2">Denominator</th>
                  <th className="px-3 py-2">Recall@8</th>
                  <th className="px-3 py-2">MRR@8</th>
                  <th className="px-3 py-2">Char Coverage@8</th>
                  <th className="px-3 py-2">Mean Context Tokens</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {(p7cQ.data?.objective_metrics ?? []).map((r) => (
                  <tr key={r.config_id}>
                    <td className="px-3 py-2 font-sans font-semibold text-slate-900">{r.label}</td>
                    <td className="px-3 py-2">n=80 ans. ({r.total_records} total)</td>
                    <td className="px-3 py-2">{formatPct(r.recall_at_8_mean)}</td>
                    <td className="px-3 py-2">{formatPct(r.mrr_at_8_mean)}</td>
                    <td className="px-3 py-2">{formatPct(r.coverage_weighted_recall_at_8)}</td>
                    <td className="px-3 py-2">{formatNumber(r.mean_context_tokens_ref, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Paired bootstrap CI forest plot */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900">
            Paired Paper-Clustered Bootstrap 95% CIs (K=8, 2,000 resamples, seed=42)
          </h3>
          <div className="flex items-center gap-2">
            <label htmlFor="ci-metric" className="text-xs font-medium text-slate-600">
              Metric:
            </label>
            <select
              id="ci-metric"
              value={ciMetric}
              onChange={(e) =>
                setCiMetric(
                  e.target.value as 'recall_at_8' | 'mrr_at_8' | 'coverage_weighted_recall_at_8',
                )
              }
              className="w-auto shrink-0 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-800"
            >
              <option value="recall_at_8">Recall@8</option>
              <option value="mrr_at_8">MRR@8</option>
              <option value="coverage_weighted_recall_at_8">Char-Weighted Coverage@8</option>
            </select>
          </div>
        </div>
        <CIForestChart
          title="Difference vs. Fixed-size + all-MiniLM-L6-v2 Dense Baseline"
          subtitle="Percentage-point differences (pp). Intervals spanning zero indicate insufficient evidence of superiority."
          items={ciItems}
        />
      </div>

      <LimitationsCallout
        title="Statistical Interpretation Notes"
        items={[
          bootQ.data?.multiple_comparisons_note ??
            'Bootstrap confidence intervals are unadjusted for multiple comparisons.',
          'Hybrid RRF vs MiniLM Dense 95% CI spans zero for Recall@8, MRR@8, and coverage — do NOT claim Hybrid RRF is statistically superior on this corpus.',
          'Search latency reflects exact search-only time on cached frozen indexes; it excludes offline embedding computation and cold model initialization.',
        ]}
      />
    </div>
  );
}
