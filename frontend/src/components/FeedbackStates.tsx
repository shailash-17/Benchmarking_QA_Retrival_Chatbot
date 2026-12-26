import { AlertCircle, Clock, Inbox, Loader2, RefreshCw, ShieldAlert } from 'lucide-react';
import type { ApiClientError } from '../api/client';

export function LoadingState({ message = 'Loading verified research artifacts…' }: { message?: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white px-6 py-12 text-center"
    >
      <Loader2 className="h-6 w-6 animate-spin text-accent-600" aria-hidden="true" />
      <p className="mt-3 text-sm font-medium text-slate-700">{message}</p>
    </div>
  );
}

export function ErrorState({
  error,
  onRetry,
  title = 'Unable to load backend data',
}: {
  error: ApiClientError | { message: string; code?: string };
  onRetry?: () => void;
  title?: string;
}) {
  return (
    <div
      role="alert"
      className="rounded-xl border border-rose-200 bg-rose-50 px-5 py-4 text-rose-900"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <h3 className="text-sm font-semibold">{title}</h3>
          <p className="mt-1 text-xs leading-relaxed text-rose-800">{error.message}</p>
          {error.code && (
            <p className="mt-1 font-mono text-[11px] text-rose-700">Error code: {error.code}</p>
          )}
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center gap-1.5 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              Retry request
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export function EmptyState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white px-6 py-10 text-center">
      <Inbox className="h-6 w-6 text-slate-400" aria-hidden="true" />
      <h3 className="mt-2 text-sm font-semibold text-slate-800">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-slate-500">{description}</p>
    </div>
  );
}

export function PendingStateBanner({
  title,
  description,
  details,
}: {
  title: string;
  description: string;
  details?: string[];
}) {
  return (
    <div className="rounded-xl border border-slate-300 bg-slate-50 p-5">
      <div className="flex items-start gap-3">
        <Clock className="mt-0.5 h-5 w-5 shrink-0 text-slate-600" aria-hidden="true" />
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          <p className="mt-1 text-xs leading-relaxed text-slate-600">{description}</p>
          {details && details.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-600">
              {details.map((d, i) => (
                <li key={i}>{d}</li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}

export function LimitationsCallout({
  title = 'Research Limitations & Methodological Notes',
  items,
  tone = 'amber',
}: {
  title?: string;
  items: string[];
  tone?: 'amber' | 'slate';
}) {
  const cls =
    tone === 'amber'
      ? 'border-amber-200 bg-amber-50/80 text-amber-950'
      : 'border-slate-200 bg-slate-50 text-slate-800';
  const iconCls = tone === 'amber' ? 'text-amber-600' : 'text-slate-500';
  return (
    <div className={`rounded-xl border px-4 py-3.5 ${cls}`}>
      <div className="flex items-start gap-2.5">
        <ShieldAlert className={`mt-0.5 h-4 w-4 shrink-0 ${iconCls}`} aria-hidden="true" />
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wide">{title}</h3>
          <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs leading-relaxed">
            {items.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
