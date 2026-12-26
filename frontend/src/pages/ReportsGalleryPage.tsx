import { Download, ExternalLink } from 'lucide-react';
import { useState } from 'react';
import { benchqaApi } from '../api/client';
import { ErrorState, LoadingState } from '../components/FeedbackStates';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import { formatShortHash } from '../utils/format';
import { SafeMarkdown } from '../utils/safeMarkdown';

export function ReportsGalleryPage() {
  const [tab, setTab] = useState<'charts' | 'findings'>('charts');
  const chartsQ = useApiData((s) => benchqaApi.getCharts(s));
  const reportQ = useApiData((s) => benchqaApi.getFindingsReport(s));

  if (chartsQ.loading || reportQ.loading) {
    return <LoadingState message="Loading Phase 8A SVG chart gallery and research findings…" />;
  }
  const err = chartsQ.error || reportQ.error;
  if (err) {
    return (
      <ErrorState
        error={err}
        onRetry={() => {
          chartsQ.retry();
          reportQ.retry();
        }}
      />
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Charts &amp; Research Findings</h2>
          <p className="mt-1 text-sm text-slate-600">
            Allowlisted native SVG figures generated in Phase 8A (rendered safely via{' '}
            <code className="font-mono text-xs">&lt;img&gt;</code> — zero DOM SVG injection) and the
            SHA-256-verified Markdown research report.
          </p>
        </div>
        {reportQ.data && (
          <StatusBadge
            tone="info"
            label={`Report SHA ${formatShortHash(reportQ.data.sha256, 10)}`}
          />
        )}
      </div>

      <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 shadow-sm" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'charts'}
          onClick={() => setTab('charts')}
          className={`rounded-md px-3 py-1.5 text-xs font-medium ${
            tab === 'charts' ? 'bg-accent-600 text-white' : 'text-slate-700 hover:text-slate-900'
          }`}
        >
          SVG Chart Gallery ({chartsQ.data?.count ?? 0})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'findings'}
          onClick={() => setTab('findings')}
          className={`rounded-md px-3 py-1.5 text-xs font-medium ${
            tab === 'findings' ? 'bg-accent-600 text-white' : 'text-slate-700 hover:text-slate-900'
          }`}
        >
          Phase 8A Findings Report
        </button>
      </div>

      {tab === 'charts' ? (
        <section className="grid grid-cols-1 gap-5 xl:grid-cols-2">
          {(chartsQ.data?.items ?? []).map((chart) => {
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
                    loading="lazy"
                    className="h-auto w-full rounded"
                  />
                </div>
              </figure>
            );
          })}
        </section>
      ) : (
        <article className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          {reportQ.data && <SafeMarkdown markdown={reportQ.data.markdown} />}
        </article>
      )}
    </div>
  );
}
