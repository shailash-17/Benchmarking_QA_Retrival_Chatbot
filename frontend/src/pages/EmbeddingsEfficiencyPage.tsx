import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import { benchqaApi } from '../api/client';
import { SERIES_COLORS } from '../components/chartPalette';
import { DataTable, type ColumnDef } from '../components/DataTable';
import { ErrorState, LimitationsCallout, LoadingState } from '../components/FeedbackStates';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import type { EmbeddingEfficiencyRow, TopKEfficiencyRow } from '../types/api';
import { formatMs, formatNumber, formatPct } from '../utils/format';

export function EmbeddingsEfficiencyPage() {
  const effQ = useApiData((s) => benchqaApi.getEfficiency(s));

  if (effQ.loading) {
    return <LoadingState message="Loading embedding model & Top-K efficiency metrics…" />;
  }
  if (effQ.error || !effQ.data) {
    return (
      <ErrorState
        error={effQ.error ?? { message: 'Efficiency data unavailable.' }}
        onRetry={effQ.retry}
      />
    );
  }

  const { embedding_efficiency: embRows, topk_efficiency: topkRows, note } = effQ.data;

  const embBarData = embRows.map((r) => ({
    model: r.model_label,
    recall: Number((r.recall_at_8 * 100).toFixed(2)),
    mrr: Number((r.mrr_at_8 * 100).toFixed(2)),
    coverage: Number((r.coverage_weighted_recall_at_8 * 100).toFixed(2)),
  }));

  const paretoData = embRows.map((r) => ({
    model: r.model_label,
    docEmbedMin: Number((r.doc_embed_seconds / 60).toFixed(2)),
    recallPct: Number((r.recall_at_8 * 100).toFixed(2)),
    queryEmbedS: r.query_embed_seconds,
  }));

  const topkChartData = topkRows.map((r) => ({
    k: `K=${r.top_k}`,
    recall: Number((r.recall_at_k * 100).toFixed(2)),
    mrr: Number((r.mrr_at_k * 100).toFixed(2)),
    tokens: Number(r.mean_context_tokens_ref.toFixed(0)),
    marginal:
      r.marginal_recall_per_1k_tokens !== null
        ? Number((r.marginal_recall_per_1k_tokens * 100).toFixed(2))
        : null,
  }));

  const embCols: ColumnDef<EmbeddingEfficiencyRow>[] = [
    {
      key: 'model',
      label: 'Embedding Model',
      sortValue: (r) => r.model_label,
      render: (r) => <span className="font-mono font-semibold text-slate-900">{r.model_label}</span>,
    },
    {
      key: 'recall',
      label: 'Recall@8',
      align: 'right',
      sortValue: (r) => r.recall_at_8,
      render: (r) => <span className="font-semibold">{formatPct(r.recall_at_8)}</span>,
    },
    {
      key: 'mrr',
      label: 'MRR@8',
      align: 'right',
      sortValue: (r) => r.mrr_at_8,
      render: (r) => formatPct(r.mrr_at_8),
    },
    {
      key: 'cov',
      label: 'Char Coverage',
      align: 'right',
      sortValue: (r) => r.coverage_weighted_recall_at_8,
      render: (r) => formatPct(r.coverage_weighted_recall_at_8),
    },
    {
      key: 'doc_embed_seconds',
      label: 'Doc Embed (s)',
      align: 'right',
      sortValue: (r) => r.doc_embed_seconds,
      render: (r) => formatNumber(r.doc_embed_seconds, 1),
    },
    {
      key: 'query_embed_seconds',
      label: 'Query Embed (s)',
      align: 'right',
      sortValue: (r) => r.query_embed_seconds,
      render: (r) => formatNumber(r.query_embed_seconds, 2),
    },
    {
      key: 'faiss_build_seconds',
      label: 'FAISS Build (s)',
      align: 'right',
      sortValue: (r) => r.faiss_build_seconds,
      render: (r) => formatNumber(r.faiss_build_seconds, 3),
    },
    {
      key: 'search_latency_ms_mean',
      label: 'Search Only',
      align: 'right',
      sortValue: (r) => r.search_latency_ms_mean,
      render: (r) => formatMs(r.search_latency_ms_mean, 3),
    },
    {
      key: 'windowed',
      label: 'Windowed Chunks',
      align: 'right',
      sortValue: (r) => r.doc_windowed_count,
      render: (r) => `${formatNumber(r.doc_windowed_count)} / ${formatNumber(r.doc_total_count)}`,
    },
  ];

  const topkCols: ColumnDef<TopKEfficiencyRow>[] = [
    {
      key: 'k',
      label: 'Top-K',
      align: 'right',
      sortValue: (r) => r.top_k,
      render: (r) => <span className="font-semibold">K = {r.top_k}</span>,
    },
    {
      key: 'recall',
      label: 'Recall@K',
      align: 'right',
      sortValue: (r) => r.recall_at_k,
      render: (r) => formatPct(r.recall_at_k),
    },
    {
      key: 'mrr',
      label: 'MRR@K',
      align: 'right',
      sortValue: (r) => r.mrr_at_k,
      render: (r) => formatPct(r.mrr_at_k),
    },
    {
      key: 'tokens',
      label: 'Mean Context Tokens',
      align: 'right',
      sortValue: (r) => r.mean_context_tokens_ref,
      render: (r) => formatNumber(r.mean_context_tokens_ref, 1),
    },
    {
      key: 'marginal',
      label: 'Marginal Recall / 1k tok',
      align: 'right',
      sortValue: (r) => r.marginal_recall_per_1k_tokens ?? -1,
      render: (r) =>
        r.marginal_recall_per_1k_tokens === null
          ? '— (baseline)'
          : `+${(r.marginal_recall_per_1k_tokens * 100).toFixed(2)} pp`,
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Embedding Models &amp; Efficiency</h2>
          <p className="mt-1 text-sm text-slate-600">
            CPU-only comparison of three lightweight embedding models (Study C, K=8) and Top-K
            scaling trade-offs (Study D, K=3, 5, 8, 10) on fixed-size chunks (n=400 frozen eval).
          </p>
        </div>
        <StatusBadge tone="info" label="CPU-Only · Frozen Eval" />
      </div>

      {/* Embedding comparison & Pareto */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Study C: Embedding Model Retrieval Quality (K=8, n=400)
          </h3>
          <p className="mb-3 text-xs text-slate-500">
            Fixed-size chunking · Exact FAISS IndexFlatIP cosine search
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={embBarData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="recall" name="Recall@8" fill={SERIES_COLORS.dense} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="mrr" name="MRR@8" fill={SERIES_COLORS.bge_small_en_v1_5} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="coverage" name="Char Coverage" fill={SERIES_COLORS.gte_small} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Offline Embedding Time vs. Recall@8 (Pareto Trade-off)
          </h3>
          <p className="mb-3 text-xs text-slate-500">
            Upper-left is better (higher Recall@8, lower CPU document embedding minutes)
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 24, left: 0, bottom: 12 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="docEmbedMin"
                  name="Doc Embed Time"
                  unit=" min"
                  tick={{ fontSize: 11 }}
                  domain={[0, 45]}
                />
                <YAxis
                  type="number"
                  dataKey="recallPct"
                  name="Recall@8"
                  unit="%"
                  tick={{ fontSize: 11 }}
                  domain={[76, 88]}
                  ticks={[76, 80, 84, 88]}
                />
                <ZAxis range={[120, 120]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null;
                    const d = payload[0].payload as (typeof paretoData)[number];
                    return (
                      <div className="rounded-lg border border-slate-200 bg-white p-2.5 text-xs shadow">
                        <div className="font-mono font-semibold text-slate-900">{d.model}</div>
                        <div className="text-slate-600">Recall@8: {d.recallPct.toFixed(2)}%</div>
                        <div className="text-slate-600">Doc embed: {d.docEmbedMin.toFixed(2)} min</div>
                        <div className="text-slate-600">Query embed: {d.queryEmbedS.toFixed(2)} s</div>
                      </div>
                    );
                  }}
                />
                <Scatter name="Models" data={paretoData} fill={SERIES_COLORS.dense} isAnimationActive={false} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <DataTable
        caption="Embedding model efficiency and windowing table"
        rows={embRows}
        columns={embCols}
        rowKey={(r) => r.config_id}
        defaultSortKey="recall"
      />

      {/* Top-K scaling */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Study D: Recall &amp; MRR vs. Top-K (MiniLM Dense, n=400)
          </h3>
          <div className="mt-3 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={topkChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="k" tick={{ fontSize: 11 }} padding={{ left: 16, right: 16 }} />
                <YAxis domain={[35, 95]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="recall"
                  name="Recall@K"
                  stroke={SERIES_COLORS.dense}
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="mrr"
                  name="MRR@K"
                  stroke={SERIES_COLORS.section_aware}
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Context Tokens vs. Top-K (MiniLM Dense, n=400)
          </h3>
          <div className="mt-3 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={topkChartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="k" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="tokens" name="Mean Context Tokens" fill="#0f1c36" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <DataTable
        caption="Top-K marginal recall efficiency"
        rows={topkRows}
        columns={topkCols}
        rowKey={(r) => `k_${r.top_k}`}
        defaultSortKey="k"
        defaultSortDir="asc"
      />

      <LimitationsCallout
        title="Latency & Windowing Notes"
        items={[
          note,
          'Search-only latency (~0.15–0.20 ms/query) measures FAISS IndexFlatIP scoring on cached indexes; it excludes offline CPU document embedding time, query encoding, and cold model initialization.',
          'all-MiniLM-L6-v2 has a 256-token max sequence length, so 3,204/3,352 chunks used token-safe sliding windows + token-weighted mean pooling. BGE-small and GTE-small support 512 tokens (0 windowed chunks).',
          'Objective end-to-end answer quality is evaluated in Phase 7C-C (Option C) for MiniLM Dense vs BM25 vs Hybrid RRF only; BGE-small and GTE-small were not run through LLM generation, and faithfulness remains NOT EVALUATED.',
        ]}
      />
    </div>
  );
}
