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
import { getStrategyColor, SERIES_COLORS } from '../components/chartPalette';
import { CIForestChart } from '../components/CIForestChart';
import { DataTable, type ColumnDef } from '../components/DataTable';
import { ErrorState, LimitationsCallout, LoadingState } from '../components/FeedbackStates';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import type { MatchedBudgetAuthRow, RetrievalRow } from '../types/api';
import { downloadCsv, formatNumber, formatPct, labelStrategy } from '../utils/format';

export function ChunkingAnalysisPage() {
  const [mode, setMode] = useState<'fixed_k' | 'matched_budget'>('matched_budget');
  const [selectedK, setSelectedK] = useState<number>(8);
  const [selectedBudget, setSelectedBudget] = useState<number>(2048);
  const [showHistorical, setShowHistorical] = useState<boolean>(false);

  const extQ = useApiData((s) => benchqaApi.getRetrievalExtended(undefined, s));
  const mbQ = useApiData((s) => benchqaApi.getMatchedBudget(s));

  const fixedKRows = useMemo(() => {
    const all = extQ.data?.rows ?? [];
    return all.filter(
      (r) =>
        r.method === 'dense' && r.embedding === 'minilm_l6_v2' && r.top_k === selectedK,
    );
  }, [extQ.data, selectedK]);

  const budgetRows = useMemo(() => {
    return (mbQ.data?.authoritative_rows ?? []).filter(
      (r) => r.nominal_token_budget === selectedBudget,
    );
  }, [mbQ.data, selectedBudget]);

  const budgetChartData = useMemo(() => {
    return budgetRows.map((r) => {
      const entry: Record<string, string | number> = {
        strategy: labelStrategy(r.strategy),
        recallAuth: Number((r.corrected_recall_full_depth * 100).toFixed(2)),
        covAuth: Number((r.corrected_cov_weighted_full_depth * 100).toFixed(2)),
        utilAuth: Number((r.corrected_utilization * 100).toFixed(2)),
      };
      if (showHistorical) {
        entry.recallHist = Number((r.orig_recall_top10_cap * 100).toFixed(2));
        entry.utilHist = Number((r.orig_utilization * 100).toFixed(2));
      }
      return entry;
    });
  }, [budgetRows, showHistorical]);

  const fixedKChartData = useMemo(() => {
    return fixedKRows.map((r) => ({
      strategy: labelStrategy(r.strategy),
      recall: Number((r.recall_at_k * 100).toFixed(2)),
      mrr: Number((r.mrr_at_k * 100).toFixed(2)),
      coverage: Number((r.coverage_weighted_recall_at_k * 100).toFixed(2)),
      tokens: Number(r.mean_context_tokens_ref.toFixed(0)),
      rawStrategy: r.strategy,
    }));
  }, [fixedKRows]);

  const ciItems = useMemo(() => {
    const bMap = mbQ.data?.bootstrap_confidence_intervals[String(selectedBudget)] ?? {};
    const names: Record<string, string> = {
      section_aware_minus_fixed_size: 'Section-aware − Fixed-size',
      semantic_minus_fixed_size: 'Semantic − Fixed-size',
      semantic_minus_section_aware: 'Semantic − Section-aware',
    };
    const items: Array<{ id: string; label: string; ci: typeof bMap[string][string] }> = [];
    for (const [comp, metrics] of Object.entries(bMap)) {
      if (metrics.supplied_context_recall?.defined) {
        items.push({
          id: `${comp}_rec`,
          label: `${names[comp] ?? comp} (Paragraph Recall)`,
          ci: metrics.supplied_context_recall,
        });
      }
      if (metrics.coverage_weighted_recall?.defined) {
        items.push({
          id: `${comp}_cov`,
          label: `${names[comp] ?? comp} (Char Coverage)`,
          ci: metrics.coverage_weighted_recall,
        });
      }
    }
    return items;
  }, [mbQ.data, selectedBudget]);

  if (extQ.loading || mbQ.loading) {
    return <LoadingState message="Loading chunking and matched token-budget analyses…" />;
  }
  const err = extQ.error || mbQ.error;
  if (err) {
    return (
      <ErrorState
        error={err}
        onRetry={() => {
          extQ.retry();
          mbQ.retry();
        }}
      />
    );
  }

  const fixedCols: ColumnDef<RetrievalRow>[] = [
    {
      key: 'strategy',
      label: 'Chunking Strategy',
      sortValue: (r) => r.strategy,
      render: (r) => (
        <span className="inline-flex items-center gap-2 font-medium text-slate-900">
          <span
            className="h-2.5 w-2.5 rounded-full"
            style={{ backgroundColor: getStrategyColor(r.strategy) }}
          />
          {labelStrategy(r.strategy)}
        </span>
      ),
    },
    {
      key: 'recall',
      label: `Recall@${selectedK}`,
      align: 'right',
      sortValue: (r) => r.recall_at_k,
      render: (r) => <span className="font-semibold">{formatPct(r.recall_at_k)}</span>,
    },
    {
      key: 'mrr',
      label: `MRR@${selectedK}`,
      align: 'right',
      sortValue: (r) => r.mrr_at_k,
      render: (r) => formatPct(r.mrr_at_k),
    },
    {
      key: 'cov',
      label: 'Char Coverage',
      align: 'right',
      sortValue: (r) => r.coverage_weighted_recall_at_k,
      render: (r) => formatPct(r.coverage_weighted_recall_at_k),
    },
    {
      key: 'tokens',
      label: 'Mean Context Tokens',
      align: 'right',
      sortValue: (r) => r.mean_context_tokens_ref,
      render: (r) => formatNumber(r.mean_context_tokens_ref, 1),
    },
  ];

  const authCols: ColumnDef<MatchedBudgetAuthRow>[] = [
    {
      key: 'strategy',
      label: 'Chunking Strategy',
      sortValue: (r) => r.strategy,
      render: (r) => (
        <span className="inline-flex items-center gap-2 font-medium text-slate-900">
          <span
            className="h-2.5 w-2.5 rounded-full"
            style={{ backgroundColor: getStrategyColor(r.strategy) }}
          />
          {labelStrategy(r.strategy)}
        </span>
      ),
    },
    {
      key: 'corrected_recall_full_depth',
      label: 'Recall (Full Depth)',
      align: 'right',
      sortValue: (r) => r.corrected_recall_full_depth,
      render: (r) => (
        <span className="font-semibold text-slate-900">
          {formatPct(r.corrected_recall_full_depth)}
        </span>
      ),
    },
    {
      key: 'corrected_cov_weighted_full_depth',
      label: 'Char Coverage',
      align: 'right',
      sortValue: (r) => r.corrected_cov_weighted_full_depth,
      render: (r) => formatPct(r.corrected_cov_weighted_full_depth),
    },
    {
      key: 'corrected_mean_tokens',
      label: 'Mean Tokens',
      align: 'right',
      sortValue: (r) => r.corrected_mean_tokens,
      render: (r) => formatNumber(r.corrected_mean_tokens, 1),
    },
    {
      key: 'corrected_utilization',
      label: 'Utilization',
      align: 'right',
      sortValue: (r) => r.corrected_utilization,
      render: (r) => formatPct(r.corrected_utilization),
    },
    {
      key: 'corrected_mean_supplied_chunks',
      label: 'Mean Chunks',
      align: 'right',
      sortValue: (r) => r.corrected_mean_supplied_chunks,
      render: (r) => formatNumber(r.corrected_mean_supplied_chunks, 2),
    },
    {
      key: 'candidate_exhaustion_count',
      label: 'Exhausted (n)',
      align: 'right',
      sortValue: (r) => r.candidate_exhaustion_count,
      render: (r) => r.candidate_exhaustion_count,
    },
  ];

  const handleExport = () => {
    if (mode === 'fixed_k') {
      downloadCsv(
        `benchqa_chunking_fixed_k${selectedK}.csv`,
        ['strategy', 'top_k', 'recall_at_k', 'mrr_at_k', 'coverage_weighted_recall_at_k', 'mean_context_tokens_ref'],
        fixedKRows.map((r) => [
          r.strategy,
          r.top_k,
          r.recall_at_k,
          r.mrr_at_k,
          r.coverage_weighted_recall_at_k,
          r.mean_context_tokens_ref,
        ]),
      );
    } else {
      downloadCsv(
        `benchqa_matched_budget_${selectedBudget}_phase7a1.csv`,
        [
          'strategy',
          'nominal_token_budget',
          'corrected_recall_full_depth',
          'corrected_cov_weighted_full_depth',
          'corrected_mean_tokens',
          'corrected_utilization',
          'orig_recall_top10_cap_historical',
        ],
        budgetRows.map((r) => [
          r.strategy,
          r.nominal_token_budget,
          r.corrected_recall_full_depth,
          r.corrected_cov_weighted_full_depth,
          r.corrected_mean_tokens,
          r.corrected_utilization,
          r.orig_recall_top10_cap,
        ]),
      );
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Chunking Strategy Analysis</h2>
          <p className="mt-1 text-sm text-slate-600">
            Comparing fixed-size, section-aware, and semantic chunking under fixed-K versus
            token-budget-matched evaluation (MiniLM dense, n=400 frozen eval questions).
          </p>
        </div>
        <button
          type="button"
          onClick={handleExport}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          Export CSV
        </button>
      </div>

      {/* Mode toggle */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-1" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'matched_budget'}
            onClick={() => setMode('matched_budget')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              mode === 'matched_budget'
                ? 'bg-accent-600 text-white shadow-sm'
                : 'text-slate-700 hover:text-slate-900'
            }`}
          >
            Matched Token Budget (Authoritative Phase 7A.1)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'fixed_k'}
            onClick={() => setMode('fixed_k')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
              mode === 'fixed_k'
                ? 'bg-accent-600 text-white shadow-sm'
                : 'text-slate-700 hover:text-slate-900'
            }`}
          >
            Fixed-K Comparison (Phase 7A)
          </button>
        </div>

        {mode === 'matched_budget' ? (
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-2">
              <label htmlFor="mb-budget" className="text-xs font-medium text-slate-600">
                Token budget:
              </label>
              <select
                id="mb-budget"
                value={selectedBudget}
                onChange={(e) => setSelectedBudget(Number(e.target.value))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-800"
              >
                <option value={1024}>1,024 tokens</option>
                <option value={2048}>2,048 tokens</option>
                <option value={3072}>3,072 tokens</option>
              </select>
            </div>
            <label className="inline-flex items-center gap-2 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={showHistorical}
                onChange={(e) => setShowHistorical(e.target.checked)}
                className="rounded border-slate-300 text-accent-600"
              />
              Overlay historical top-10-capped (superseded)
            </label>
          </div>
        ) : (
          <div className="flex items-center gap-2">
            <label htmlFor="fk-val" className="text-xs font-medium text-slate-600">
              Fixed K:
            </label>
            <select
              id="fk-val"
              value={selectedK}
              onChange={(e) => setSelectedK(Number(e.target.value))}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-800"
            >
              <option value={3}>K = 3</option>
              <option value={5}>K = 5</option>
              <option value={8}>K = 8</option>
              <option value={10}>K = 10</option>
            </select>
          </div>
        )}
      </div>

      {/* Strategy definitions */}
      <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <span className="h-2.5 w-2.5 rounded-full bg-[#2563eb]" />
            Fixed-size (v1.1.0)
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Uniform ~256-token windows with overlap. Delivers ~2,002 tokens at K=8 — substantially
            more context per chunk than shorter semantic or section-aware chunks.
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <span className="h-2.5 w-2.5 rounded-full bg-[#0d9488]" />
            Section-aware (v1.1.0)
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Respects paper section boundaries (~176 avg tokens/chunk at K=8). Leads observed
            character-weighted coverage at matched budgets.
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
            <span className="h-2.5 w-2.5 rounded-full bg-[#d97706]" />
            Semantic (v1.1.0)
          </div>
          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
            Splits on embedding similarity shifts (~163 avg tokens/chunk at K=8). Leads observed
            paragraph-ID Recall once candidate-depth truncation is removed.
          </p>
        </div>
      </section>

      {mode === 'matched_budget' ? (
        <>
          <div className="rounded-xl border border-blue-200 bg-blue-50/70 px-4 py-3 text-xs text-blue-950">
            <div className="flex flex-wrap items-center gap-2 font-semibold">
              <StatusBadge tone="info" label="Post-Execution Amendment (Phase 7A.1)" compact />
              <span>Why rankings differ from fixed-K</span>
            </div>
            <p className="mt-1.5 leading-relaxed">
              Equal chunk counts (K=8) give fixed-size ~42–53% more tokens than section-aware or
              semantic chunks. The original Phase 7A matched-budget run capped candidates at top-10,
              artificially starving shorter chunks at 2,048 and 3,072 tokens. Removing that cap in
              Phase 7A.1 restored ~96–99% budget utilization and flipped the ordering: semantic leads
              paragraph Recall while section-aware leads character-weighted coverage.
            </p>
          </div>

          <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Recall &amp; Coverage at {selectedBudget.toLocaleString()} Nominal Tokens (n=400)
              </h3>
              <div className="mt-3 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={budgetChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="strategy" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip
                      formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                      contentStyle={{ fontSize: 12, borderRadius: 8 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar
                      dataKey="recallAuth"
                      name="Recall (Full Depth)"
                      fill={SERIES_COLORS.dense}
                      radius={[4, 4, 0, 0]}
                      isAnimationActive={false}
                    />
                    <Bar
                      dataKey="covAuth"
                      name="Char Coverage"
                      fill={SERIES_COLORS.section_aware}
                      radius={[4, 4, 0, 0]}
                      isAnimationActive={false}
                    />
                    {showHistorical && (
                      <Bar
                        dataKey="recallHist"
                        name="Historical top-10 Recall (superseded)"
                        fill={SERIES_COLORS.historical}
                        radius={[4, 4, 0, 0]}
                        isAnimationActive={false}
                      />
                    )}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Token-Budget Utilization ({selectedBudget.toLocaleString()} Token Cap)
              </h3>
              <div className="mt-3 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={budgetChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="strategy" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip
                      formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                      contentStyle={{ fontSize: 12, borderRadius: 8 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar
                      dataKey="utilAuth"
                      name="Utilization (Full Depth)"
                      fill={SERIES_COLORS.hybrid}
                      radius={[4, 4, 0, 0]}
                      isAnimationActive={false}
                    />
                    {showHistorical && (
                      <Bar
                        dataKey="utilHist"
                        name="Historical top-10 Util. (superseded)"
                        fill={SERIES_COLORS.historical}
                        radius={[4, 4, 0, 0]}
                        isAnimationActive={false}
                      />
                    )}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          <DataTable
            caption={`Authoritative Phase 7A.1 matched-budget results at ${selectedBudget} tokens`}
            rows={budgetRows}
            columns={authCols}
            rowKey={(r) => `${r.strategy}_${r.nominal_token_budget}`}
            defaultSortKey="corrected_recall_full_depth"
          />

          <CIForestChart
            title={`Matched-Budget Paired Bootstrap 95% CIs (${selectedBudget.toLocaleString()} tokens)`}
            subtitle="Authoritative Phase 7A.1 full-depth rankings · 2,000 paper-clustered resamples, seed=42."
            items={ciItems}
          />
        </>
      ) : (
        <>
          <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Fixed-K={selectedK} Metrics (MiniLM Dense, n=400)
              </h3>
              <div className="mt-3 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fixedKChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="strategy" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip
                      formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                      contentStyle={{ fontSize: 12, borderRadius: 8 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="recall" name={`Recall@${selectedK}`} fill={SERIES_COLORS.dense} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="mrr" name={`MRR@${selectedK}`} fill={SERIES_COLORS.section_aware} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                    <Bar dataKey="coverage" name="Char Coverage" fill={SERIES_COLORS.semantic} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-900">
                Mean Context Tokens Consumed at Fixed K={selectedK}
              </h3>
              <div className="mt-3 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={fixedKChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="strategy" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                    <Bar dataKey="tokens" name="Mean Context Tokens" fill="#0f1c36" radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          <DataTable
            caption={`Fixed-K=${selectedK} chunking comparison`}
            rows={fixedKRows}
            columns={fixedCols}
            rowKey={(r) => r.config_id}
            defaultSortKey="recall"
          />
        </>
      )}

      <LimitationsCallout
        title="Amendment & Provenance Disclosure"
        items={[
          mbQ.data?.amendment_note ??
            'Phase 7A.1 is a post-execution methodological amendment removing top-10 candidate-depth truncation.',
          'The original top-10-capped matched-budget table is preserved in the backend as historical/superseded and is never used as the default view.',
          'MRR is reported for fixed-K rankings only (not applicable to unordered packed token-budget sets).',
        ]}
      />
    </div>
  );
}
