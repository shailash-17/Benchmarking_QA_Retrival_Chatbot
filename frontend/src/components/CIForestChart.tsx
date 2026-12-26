import type { BootstrapCI } from '../types/api';
import { formatSignedPct, interpretCI } from '../utils/format';
import { StatusBadge } from './StatusBadge';

export interface CIPlotItem {
  id: string;
  label: string;
  ci: BootstrapCI;
}

interface CIForestChartProps {
  title: string;
  subtitle?: string;
  items: CIPlotItem[];
}

/** Accessible SVG forest plot for paired paper-clustered bootstrap 95% CIs. */
export function CIForestChart({ title, subtitle, items }: CIForestChartProps) {
  if (items.length === 0) {
    return null;
  }
  const maxAbs = Math.max(
    0.05,
    ...items.flatMap((it) => [Math.abs(it.ci.ci_low), Math.abs(it.ci.ci_high)]),
  );
  const bound = Math.ceil(maxAbs * 20) / 20;
  const toPct = (v: number) => ((v + bound) / (2 * bound)) * 100;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
      </div>
      <div className="space-y-3">
        {items.map((item) => {
          const verdict = interpretCI(item.ci);
          const color =
            verdict === 'positive'
              ? 'bg-emerald-600'
              : verdict === 'negative'
                ? 'bg-rose-600'
                : 'bg-slate-500';
          const badgeTone =
            verdict === 'positive' ? 'success' : verdict === 'negative' ? 'danger' : 'neutral';
          const badgeLabel =
            verdict === 'positive'
              ? 'CI > 0'
              : verdict === 'negative'
                ? 'CI < 0'
                : 'Spans zero';
          const left = toPct(item.ci.ci_low);
          const right = toPct(item.ci.ci_high);
          const mid = toPct(item.ci.mean_diff_g1_minus_g0);

          return (
            <div
              key={item.id}
              className="grid grid-cols-1 items-center gap-2 border-t border-slate-100 pt-2.5 first:border-t-0 first:pt-0 sm:grid-cols-12"
            >
              <div className="sm:col-span-4">
                <div className="text-xs font-medium text-slate-800">{item.label}</div>
                <div className="font-mono text-[11px] text-slate-500">
                  {formatSignedPct(item.ci.mean_diff_g1_minus_g0)} [{(item.ci.ci_low * 100).toFixed(2)},{' '}
                  {(item.ci.ci_high * 100).toFixed(2)}] pp
                </div>
              </div>
              <div className="sm:col-span-6">
                <div
                  className="relative h-6 w-full rounded bg-slate-50"
                  role="img"
                  aria-label={`${item.label}: mean difference ${formatSignedPct(item.ci.mean_diff_g1_minus_g0)}, 95% CI ${formatSignedPct(item.ci.ci_low)} to ${formatSignedPct(item.ci.ci_high)}`}
                >
                  {/* Zero reference line */}
                  <div
                    className="absolute inset-y-0 w-px bg-slate-400"
                    style={{ left: '50%' }}
                    aria-hidden="true"
                  />
                  {/* CI whisker */}
                  <div
                    className={`absolute top-1/2 h-1 -translate-y-1/2 rounded-full ${color}`}
                    style={{ left: `${left}%`, width: `${Math.max(0.8, right - left)}%` }}
                    aria-hidden="true"
                  />
                  {/* Point estimate */}
                  <div
                    className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow ${color}`}
                    style={{ left: `${mid}%` }}
                    aria-hidden="true"
                  />
                </div>
              </div>
              <div className="flex sm:col-span-2 sm:justify-end">
                <StatusBadge tone={badgeTone} label={badgeLabel} compact />
              </div>
            </div>
          );
        })}
        <div className="flex justify-between pt-1 font-mono text-[10px] text-slate-400">
          <span>{(-bound * 100).toFixed(0)} pp</span>
          <span>0 pp (no difference)</span>
          <span>+{(bound * 100).toFixed(0)} pp</span>
        </div>
      </div>
    </div>
  );
}
