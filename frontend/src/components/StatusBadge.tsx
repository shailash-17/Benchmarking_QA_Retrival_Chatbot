import { AlertTriangle, CheckCircle2, Clock, Info, Lock, XCircle } from 'lucide-react';

export type BadgeTone = 'success' | 'warning' | 'danger' | 'neutral' | 'info' | 'pending';

interface StatusBadgeProps {
  tone: BadgeTone;
  label: string;
  compact?: boolean;
}

const TONE_MAP: Record<BadgeTone, { cls: string; Icon: typeof CheckCircle2 }> = {
  success: {
    cls: 'border-emerald-200 bg-emerald-50 text-emerald-800',
    Icon: CheckCircle2,
  },
  warning: {
    cls: 'border-amber-200 bg-amber-50 text-amber-900',
    Icon: AlertTriangle,
  },
  danger: {
    cls: 'border-rose-200 bg-rose-50 text-rose-800',
    Icon: XCircle,
  },
  pending: {
    cls: 'border-slate-300 bg-slate-100 text-slate-700',
    Icon: Clock,
  },
  info: {
    cls: 'border-blue-200 bg-blue-50 text-blue-800',
    Icon: Info,
  },
  neutral: {
    cls: 'border-slate-200 bg-white text-slate-700',
    Icon: Lock,
  },
};

export function StatusBadge({ tone, label, compact = false }: StatusBadgeProps) {
  const { cls, Icon } = TONE_MAP[tone];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium whitespace-nowrap ${
        compact ? 'px-2 py-0.5 text-[11px]' : 'px-2.5 py-1 text-xs'
      } ${cls}`}
    >
      <Icon className={compact ? 'h-3 w-3 shrink-0' : 'h-3.5 w-3.5 shrink-0'} aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}
