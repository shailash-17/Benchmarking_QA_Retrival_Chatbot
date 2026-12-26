import {
  BarChart3,
  Cpu,
  FileSearch,
  FlaskConical,
  Home,
  Layers,
  Menu,
  ShieldCheck,
  X,
  Image as ImageIcon,
} from 'lucide-react';
import { useState, type ReactNode } from 'react';
import { NavLink } from 'react-router-dom';
import type { HealthResponse } from '../types/api';
import { StatusBadge } from '../components/StatusBadge';

interface NavItem {
  to: string;
  label: string;
  Icon: typeof Home;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: 'Research Overview', Icon: Home },
  { to: '/retrieval', label: 'Retrieval Comparison', Icon: BarChart3 },
  { to: '/chunking', label: 'Chunking Analysis', Icon: Layers },
  { to: '/embeddings', label: 'Embeddings & Efficiency', Icon: Cpu },
  { to: '/validation', label: 'Human Validation', Icon: ShieldCheck },
  { to: '/experiments', label: 'End-to-End (Phase 7C)', Icon: FlaskConical },
  { to: '/sandbox', label: 'QA Retrieval Sandbox', Icon: FileSearch },
  { to: '/reports', label: 'Charts & Findings', Icon: ImageIcon },
];

interface DashboardLayoutProps {
  health: HealthResponse | null;
  healthError: boolean;
  children: ReactNode;
}

export function DashboardLayout({ health, healthError, children }: DashboardLayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b border-navy-700/80 px-5 py-4">
        <div>
          <span className="text-base font-bold tracking-tight text-white">BenchQA</span>
          <p className="text-[11px] text-slate-300">Scientific-Paper QA Research</p>
        </div>
        <button
          type="button"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close navigation menu"
          className="rounded-md p-1 text-slate-300 hover:bg-navy-800 hover:text-white lg:hidden"
        >
          <X className="h-5 w-5" aria-hidden="true" />
        </button>
      </div>

      <nav aria-label="Primary dashboard navigation" className="flex-1 space-y-1 overflow-y-auto p-3">
        {NAV_ITEMS.map(({ to, label, Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            onClick={() => setSidebarOpen(false)}
            className={({ isActive }) =>
              `flex items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                isActive
                  ? 'bg-accent-600 text-white shadow-sm'
                  : 'text-slate-200 hover:bg-navy-800 hover:text-white'
              }`
            }
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="border-t border-navy-700/80 p-4 text-[11px] text-slate-300">
        <div className="font-medium text-slate-100">Research Safeguards</div>
        <ul className="mt-1.5 space-y-1 text-slate-300">
          <li>• Localhost read-only artifacts</li>
          <li>• Live AI calls disabled ($0.00)</li>
          <li>• Judge v1: INCONCLUSIVE</li>
        </ul>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-slate-50">
      {/* Desktop sidebar */}
      <aside className="hidden w-60 shrink-0 bg-navy-900 lg:fixed lg:inset-y-0 lg:flex lg:flex-col">
        {navContent}
      </aside>

      {/* Mobile slide-over sidebar */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/50"
            aria-hidden="true"
            onClick={() => setSidebarOpen(false)}
          />
          <aside className="relative z-50 flex w-64 max-w-[80vw] flex-col bg-navy-900 shadow-xl">
            {navContent}
          </aside>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col lg:pl-60">
        <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" aria-hidden="true" />
            </button>
            <div>
              <h1 className="text-sm font-bold text-slate-900 sm:text-base">
                Benchmarking Retrieval for Scientific-Paper QA
              </h1>
              <p className="text-[11px] text-slate-500">
                BenchQA Evaluation Platform · QASPER ({health?.benchmark_id ?? 'qasper_en_180_v1'})
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {healthError ? (
              <StatusBadge tone="danger" label="Backend offline" compact />
            ) : health?.status === 'ok' ? (
              <StatusBadge tone="success" label={`API v${health.api_version} connected`} compact />
            ) : (
              <StatusBadge tone="pending" label="Checking API…" compact />
            )}
            <StatusBadge tone="warning" label="Judge: INCONCLUSIVE" compact />
            <StatusBadge
              tone={health?.phase7c_status === 'completed' ? 'success' : 'pending'}
              label={
                health?.phase7c_status === 'completed'
                  ? 'Phase 7C-C: Completed'
                  : 'Phase 7C: Pending'
              }
              compact
            />
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">{children}</main>

        <footer className="border-t border-slate-200 bg-white px-4 py-3 text-[11px] text-slate-500 sm:px-6">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
            <span>
              BenchQA Local Research Dashboard · Connected to FastAPI (127.0.0.1:8000) · Zero
              hardcoded results
            </span>
            <span>Frozen evaluation &amp; development splits strictly separated</span>
          </div>
        </footer>
      </div>
    </div>
  );
}
