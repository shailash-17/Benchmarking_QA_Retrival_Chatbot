import { HelpCircle } from 'lucide-react';
import { useState } from 'react';

interface MetricDefinitionTooltipProps {
  title: string;
  definition: string;
}

export function MetricDefinitionTooltip({ title, definition }: MetricDefinitionTooltipProps) {
  const [open, setOpen] = useState(false);
  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        aria-label={`Definition of ${title}`}
        onClick={() => setOpen((o) => !o)}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onBlur={() => setOpen(false)}
        className="rounded p-0.5 text-slate-400 hover:text-slate-700 focus-visible:text-accent-600"
      >
        <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-30 mb-2 w-60 -translate-x-1/2 rounded-lg border border-slate-200 bg-slate-900 px-3 py-2 text-left text-xs font-normal leading-relaxed text-slate-100 shadow-lg"
        >
          <span className="block font-semibold text-white">{title}</span>
          <span className="mt-0.5 block text-slate-200">{definition}</span>
        </span>
      )}
    </span>
  );
}
