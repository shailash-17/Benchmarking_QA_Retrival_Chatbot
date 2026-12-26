import type { ReactNode } from 'react';
import { MetricDefinitionTooltip } from './TooltipInfo';

interface MetricCardProps {
  label: string;
  value: string;
  subtitle?: string;
  badge?: ReactNode;
  tooltip?: string;
  muted?: boolean;
}

export function MetricCard({
  label,
  value,
  subtitle,
  badge,
  tooltip,
  muted = false,
}: MetricCardProps) {
  return (
    <div
      className={`rounded-xl border p-4 shadow-sm transition-colors ${
        muted ? 'border-slate-200 bg-slate-50/80' : 'border-slate-200 bg-white'
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-1 text-xs font-medium text-slate-600">
          <span>{label}</span>
          {tooltip && <MetricDefinitionTooltip title={label} definition={tooltip} />}
        </div>
        {badge}
      </div>
      <div
        className={`mt-2 text-2xl font-bold tracking-tight ${
          muted ? 'text-slate-500' : 'text-slate-900'
        }`}
      >
        {value}
      </div>
      {subtitle && <p className="mt-1 break-words text-xs text-slate-500">{subtitle}</p>}
    </div>
  );
}
