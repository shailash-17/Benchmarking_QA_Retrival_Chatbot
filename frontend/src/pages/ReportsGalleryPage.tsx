import { Download, ExternalLink } from 'lucide-react';
import { useState } from 'react';
import { benchqaApi } from '../api/client';
import { ErrorState, LoadingState } from '../components/FeedbackStates';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import { formatShortHash } from '../utils/format';
import { SafeMarkdown } from '../utils/safeMarkdown';

export function ReportsGalleryPage() {
  const [tab, setTab] = useState<'charts' | 'findings' | 'limitations' | 'phase8a'>('charts');
  const chartsQ = useApiData((s) => benchqaApi.getCharts(s));
  const findingsQ = useApiData((s) => benchqaApi.getFindingsReport(s, 'v2'));
  const limQ = useApiData((s) => benchqaApi.getLimitationsReport(s));
  const histQ = useApiData((s) => benchqaApi.getFindingsReport(s, 'v1'));

  if (chartsQ.loading || findingsQ.loading || limQ.loading) {
    return <LoadingState message="Loading final SVG chart gallery and research reports…" />;
  }
  const err = chartsQ.error || findingsQ.error || limQ.error;
  if (err) {
    return (
      <ErrorState
        error={err}
        onRetry={() => {
          chartsQ.retry();
          findingsQ.retry();
          limQ.retry();
          histQ.retry();
        }}
      />
    );
  }

  const allCharts = chartsQ.data?.items ?? [];
  const finalCharts = allCharts.filter((c) => c.group === 'final_phase8b');
  const histCharts = allCharts.filter((c) => c.group !== 'final_phase8b');

  const renderChartGrid = (items: typeof allCharts) => (
    <section className="grid grid-cols-1 gap-5 xl:grid-cols-2">
      {items.map((chart) => {
        const url = benchqaApi.getChartUrl(chart.chart_id);
        return (
          <figure
            key={chart.chart_id}
            className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm"
          >
            <div className="flex items-center justify-between gap-2 border-b border-slate-100 px-4 py-2.5">
              <figcaption className="text-xs font-semibold text-slate-900">
                {chart.title}
              </figcaption>
              <div className="flex items-center gap-2">
                <a
                  href={url}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={`Open ${chart.title} in new tab`}
                  className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                >
                  <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                </a>
                <a
                  href={url}
                  download={chart.filename}
                  aria-label={`Download ${chart.filename}`}
                  className="inline-flex items-center gap-1 rounded border border-slate-200 px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                >
                  <Download className="h-3 w-3" aria-hidden="true" />
                  SVG
                </a>
              </div>
            </div>
            <div className="bg-white p-3">
              <img
                src={url}
                alt={chart.title}
                width={760}
                height={440}
                loading="lazy"
                className="h-auto w-full rounded"
              />
            </div>
          </figure>
        );
      })}
    </section>
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Charts &amp; Research Findings</h2>
          <p className="mt-1 text-sm text-slate-600">
            Allowlisted vector SVGs (15 final Phase 8B + 12 historical Phase 8A, rendered safely via{' '}
            <code className="font-mono text-xs">&lt;img&gt;</code>) and SHA-256-verified Markdown
            reports.
          </p>
        </div>
        {findingsQ.data && (
          <StatusBadge
            tone="info"
            label={`Report SHA ${formatShortHash(findingsQ.data.sha256, 10)}`}
          />
        )}
      </div>

      <div
        className="inline-flex flex-wrap rounded-lg border border-slate-200 bg-white p-1 shadow-sm"
        role="tablist"
      >
        {(
          [
            ['charts', `All Charts (${allCharts.length})`],
            ['findings', 'Final Findings (Phase 8B)'],
            ['limitations', 'Limitations'],
            ['phase8a', 'Historical Findings (Phase 8A)'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={tab === id}
            onClick={() => setTab(id)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium ${
              tab === id ? 'bg-accent-600 text-white' : 'text-slate-700 hover:text-slate-900'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === 'charts' && (
        <div className="space-y-8">
          <div className="space-y-3">
            <h3 className="text-sm font-bold text-slate-900">
              Final Phase 8B Research Figures ({finalCharts.length})
            </h3>
            {renderChartGrid(finalCharts)}
          </div>
          <div className="space-y-3">
            <h3 className="text-sm font-bold text-slate-700">
              Historical Phase 8A Figures ({histCharts.length})
            </h3>
            {renderChartGrid(histCharts)}
          </div>
        </div>
      )}
      {tab === 'findings' && (
        <article className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          {findingsQ.data && <SafeMarkdown markdown={findingsQ.data.markdown} />}
        </article>
      )}
      {tab === 'limitations' && (
        <article className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          {limQ.data && <SafeMarkdown markdown={limQ.data.markdown} />}
        </article>
      )}
      {tab === 'phase8a' && (
        <article className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          {histQ.data && <SafeMarkdown markdown={histQ.data.markdown} />}
        </article>
      )}
    </div>
  );
}
