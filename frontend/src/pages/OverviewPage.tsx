import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Link } from 'react-router-dom';
import { benchqaApi } from '../api/client';
import { getMethodColor } from '../components/chartPalette';
import { ErrorState, LimitationsCallout, LoadingState } from '../components/FeedbackStates';
import { MetricCard } from '../components/MetricCard';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import {
  formatNumber,
  formatPct,
  formatShortHash,
  labelMethod,
} from '../utils/format';

export function OverviewPage() {
  const healthQ = useApiData((s) => benchqaApi.getHealth(s));
  const benchQ = useApiData((s) => benchqaApi.getBenchmarkSummary(s));
  const primaryQ = useApiData((s) => benchqaApi.getRetrievalPrimary(undefined, s));
  const phase7cQ = useApiData((s) => benchqaApi.getPhase7CStatus(s));
  const valQ = useApiData((s) => benchqaApi.getValidationSummary(s));

  const loading =
    healthQ.loading || benchQ.loading || primaryQ.loading || phase7cQ.loading || valQ.loading;
  const firstError = healthQ.error || benchQ.error || primaryQ.error || phase7cQ.error || valQ.error;

  if (loading) {
    return <LoadingState message="Loading benchmark metadata and experiment status…" />;
  }
  if (firstError) {
    return (
      <ErrorState
        error={firstError}
        onRetry={() => {
          healthQ.retry();
          benchQ.retry();
          primaryQ.retry();
          phase7cQ.retry();
          valQ.retry();
        }}
      />
    );
  }

  const health = healthQ.data;
  const bench = benchQ.data;
  const primary = primaryQ.data;
  const p7c = phase7cQ.data;
  const val = valQ.data;

  if (!health || !bench || !primary || !p7c || !val) {
    return null;
  }

  const baselineBreakdowns =
    bench.answer_type_breakdowns_k8['fixed_size__minilm_l6_v2__dense'] ?? {};
  const answerTypeData = Object.entries(baselineBreakdowns).map(([type, m]) => ({
    type: type === 'yes_no' ? 'Yes / No' : type.charAt(0).toUpperCase() + type.slice(1),
    count: m.count,
    recallPct: Number((m.recall_at_8 * 100).toFixed(2)),
  }));

  const studyBRows = primary.rows
    .filter(
      (r) =>
        r.top_k === 8 &&
        r.strategy === 'fixed_size' &&
        (r.method === 'bm25' || r.embedding === 'minilm_l6_v2'),
    )
    .sort((a, b) => b.recall_at_k - a.recall_at_k);

  const highlightData = studyBRows.map((r) => ({
    name: labelMethod(r.method),
    method: r.method,
    recallPct: Number((r.recall_at_k * 100).toFixed(2)),
    mrrPct: Number((r.mrr_at_k * 100).toFixed(2)),
    covPct: Number((r.coverage_weighted_recall_at_k * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Research Overview</h2>
          <p className="mt-1 max-w-3xl text-sm text-slate-600">
            Reproducible evaluation platform comparing chunking strategies, sparse/dense/hybrid
            retrieval, embedding models, and Top-K context budgets on English NLP papers from{' '}
            <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">
              {bench.dataset_source}
            </code>
            .
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <StatusBadge
            tone={health.benchmark_integrity_valid ? 'success' : 'danger'}
            label={`Benchmark SHA ${formatShortHash(bench.manifest_sha256, 8)}`}
          />
          <StatusBadge
            tone={health.frozen_indexes_valid ? 'success' : 'danger'}
            label={health.frozen_indexes_valid ? '864 Frozen Indexes Valid' : 'Indexes Invalid'}
          />
        </div>
      </div>

      {/* Primary KPI row */}
      <section aria-label="Benchmark corpus summary" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="Total Scientific Papers"
          value={formatNumber(bench.total_papers)}
          subtitle={`${bench.dev_papers} dev · ${bench.eval_papers} frozen eval`}
          tooltip="Paper-level split strictly isolates development papers from frozen evaluation papers."
        />
        <MetricCard
          label="Total Benchmark Questions"
          value={formatNumber(bench.total_questions)}
          subtitle={`${bench.dev_questions} dev · ${bench.eval_questions} frozen eval`}
          tooltip="Human-authored QASPER questions spanning extractive, abstractive, yes/no, and unanswerable types."
        />
        <MetricCard
          label="Primary Retrieval-Eligible"
          value={formatNumber(bench.primary_eval_eligible_count)}
          subtitle={`${bench.undefined_retrieval_count} retained as undefined`}
          tooltip="Frozen evaluation questions with valid paragraph-level gold evidence IDs used as the primary denominator (n=400)."
        />
        <MetricCard
          label="Judge Validation Status"
          value={val.final_judge_status}
          subtitle={`${val.judge_model} · Provisional`}
          badge={<StatusBadge tone="warning" label="Dev only" compact />}
          tooltip="Automated faithfulness judge status across K=5 and K=8 dev cohorts. Faculty mentor review remains pending."
        />
      </section>

      {/* Experiment pipeline status */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Frozen Retrieval (Phase 7A / 7A.1)</h3>
            <StatusBadge tone="success" label="Completed" compact />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-600">
            10 primary controlled study configs, 28 config×K combinations, and authoritative
            full-depth matched token-budget amendment evaluated on n=400 frozen eval questions.
          </p>
          <div className="mt-3 flex flex-wrap gap-2">
            <Link
              to="/retrieval"
              className="text-xs font-medium text-accent-600 hover:text-accent-700 hover:underline"
            >
              View retrieval comparison →
            </Link>
            <Link
              to="/chunking"
              className="text-xs font-medium text-accent-600 hover:text-accent-700 hover:underline"
            >
              Chunking analysis →
            </Link>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Human Judge Validation (Dev)</h3>
            <StatusBadge tone="warning" label="INCONCLUSIVE" compact />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-600">
            Evaluated on separate development cohorts (K=5 G0, K=5 G1 challenge, fresh K=8 pilot).
            Independent provenance remains unresolved; faculty mentor review is pending.
          </p>
          <div className="mt-3">
            <Link
              to="/validation"
              className="text-xs font-medium text-accent-600 hover:text-accent-700 hover:underline"
            >
              Inspect validation audits →
            </Link>
          </div>
        </div>

        <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">End-to-End QA (Phase 7C-C · Option C)</h3>
            <StatusBadge
              tone={p7c.status === 'completed' ? 'success' : 'pending'}
              label={p7c.status === 'completed' ? 'COMPLETED' : 'Pending'}
              compact
            />
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-600">
            {p7c.status === 'completed'
              ? `${p7c.completed_generations} / ${p7c.planned_generations} frozen jobs succeeded (${p7c.cumulative_stage2_attempts ?? 311} attempts, ${p7c.transient_retries ?? 23} retries, 0 failed). Est. paid spend $${Number(p7c.expenditure?.estimated_paid_expenditure_usd ?? 0).toFixed(2)}. Automated faithfulness: NOT EVALUATED.`
              : `Locked protocol: ${p7c.planned_questions} frozen questions × ${p7c.planned_configurations} retrieval configs.`}
          </p>
          <div className="mt-3">
            <Link
              to="/experiments"
              className="text-xs font-medium text-accent-600 hover:text-accent-700 hover:underline"
            >
              View final objective results →
            </Link>
          </div>
        </div>
      </section>

      {/* Two side-by-side overview charts */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Retrieval Performance Highlights (Frozen Eval, K=8)
              </h3>
              <p className="text-xs text-slate-500">
                Fixed-size chunking · n=400 primary eligible questions · Source: Phase 7A
              </p>
            </div>
            <StatusBadge tone="info" label="Frozen Eval" compact />
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={highlightData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="recallPct" name="Recall@8" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  {highlightData.map((entry, i) => (
                    <Cell key={i} fill={getMethodColor(entry.method)} />
                  ))}
                </Bar>
                <Bar
                  dataKey="mrrPct"
                  name="MRR@8"
                  fill="#94a3b8"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Eligible Answer-Type Distribution &amp; Baseline Recall@8
              </h3>
              <p className="text-xs text-slate-500">
                Fixed-size + MiniLM Dense · K=8 · Total n={bench.primary_eval_eligible_count}
              </p>
            </div>
            <StatusBadge tone="info" label="Frozen Eval" compact />
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={answerTypeData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="type" tick={{ fontSize: 11 }} />
                <YAxis yAxisId="left" tick={{ fontSize: 11 }} />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  domain={[0, 100]}
                  tick={{ fontSize: 11 }}
                  unit="%"
                />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar
                  yAxisId="left"
                  dataKey="count"
                  name="Questions (n)"
                  fill="#0f1c36"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
                <Bar
                  yAxisId="right"
                  dataKey="recallPct"
                  name="Recall@8 (%)"
                  fill="#2563eb"
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Methodology & SQLite Cache Snapshot */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <h3 className="text-sm font-semibold text-slate-900">Research Objectives &amp; Methodology</h3>
          <ul className="mt-2.5 space-y-2 text-xs leading-relaxed text-slate-600">
            <li>
              <strong className="text-slate-800">Single-factor discipline:</strong> Studies A–D
              vary one factor at a time (chunking, retrieval method, embedding model, or Top-K)
              while holding the frozen QASPER corpus, question set, and scope (
              <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-[11px]">
                within_paper
              </code>
              ) fixed.
            </li>
            <li>
              <strong className="text-slate-800">Strict anti-leakage boundary:</strong> Gold
              supporting paragraph IDs and reference answers are never supplied to retrievers,
              generators, or the faithfulness judge. Development and frozen evaluation papers are
              strictly disjoint.
            </li>
            <li>
              <strong className="text-slate-800">Option C Objective Evaluation (Completed):</strong>{' '}
              288/288 frozen generations succeeded on <code className="font-mono text-[11px]">gemini-3.5-flash-lite</code>{' '}
              (801,500 confirmed successful-generation tokens, est. $0.00 paid spend; billing
              telemetry unavailable). Automated faithfulness remains <strong>NOT EVALUATED</strong>{' '}
              (<code className="font-mono">null</code> — never zero).
            </li>
            <li>
              <strong className="text-slate-800">Key Findings:</strong> On full eval (n=400, K=8),
              Hybrid RRF observes highest Recall@8 (85.12%) and MiniLM Dense observes highest MRR@8
              (53.24%), with CIs between them crossing zero. Under Phase 7A.1 matched budgets,
              semantic leads paragraph recall while section-aware leads char coverage. End-to-end
              EM/Token F1 pairwise CIs all include zero (no overall winner claimed).
            </li>
          </ul>
          <div className="mt-4 grid grid-cols-2 gap-2 border-t border-slate-100 pt-3 text-xs sm:grid-cols-3">
            {Object.entries(bench.metric_definitions).map(([k, def]) => (
              <div key={k} className="rounded-lg bg-slate-50 p-2.5">
                <div className="break-all font-mono text-[11px] font-semibold text-slate-800">{k}</div>
                <div className="mt-0.5 text-[11px] text-slate-600">{def}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">Read-Only Cache &amp; Ledger</h3>
          <p className="mt-1 text-[11px] text-slate-500">
            Verified aggregate counts from SQLite (
            <code className="font-mono text-[10px]">data/benchqa.db?mode=ro</code>)
          </p>
          <dl className="mt-3 divide-y divide-slate-100 text-xs">
            <div className="flex justify-between py-2">
              <dt className="text-slate-600">Generation cache entries</dt>
              <dd className="font-mono font-semibold text-slate-900">
                {formatNumber(health.db_counts.generation_cache_count)}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-600">Judge cache entries</dt>
              <dd className="font-mono font-semibold text-slate-900">
                {formatNumber(health.db_counts.judge_cache_count)}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-600">Historical Gemini attempts</dt>
              <dd className="font-mono font-semibold text-slate-900">
                {formatNumber(health.db_counts.gemini_api_attempts)}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-600">Historical Groq attempts</dt>
              <dd className="font-mono font-semibold text-slate-900">
                {formatNumber(health.db_counts.groq_api_attempts)}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-600">Live AI generation</dt>
              <dd className="font-semibold text-slate-700">
                {health.live_generation_enabled ? 'Enabled' : 'Disabled ($0.00)'}
              </dd>
            </div>
            <div className="flex justify-between py-2">
              <dt className="text-slate-600">Phase 7A baseline Recall@8</dt>
              <dd className="font-mono font-semibold text-accent-700">
                {formatPct(
                  primary.rows.find((r) => r.config_id === 'fixed_size__minilm_l6_v2__dense' && r.top_k === 8)
                    ?.recall_at_k,
                )}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      <LimitationsCallout
        title="Scope Separation & Key Disclosures"
        items={[
          'Frozen retrieval findings (Phase 7A / 7A.1, n=400 eval questions), the balanced generation subset (n=96 / 80 answerable), and dev human validation audits (K=5 / K=8) are strictly separated.',
          'Under approved Option C, automated faithfulness, supported-answer coverage, and judge-based abstention appropriateness are NOT EVALUATED (null).',
          'Estimated paid expenditure ($0.00) reflects Free-tier configuration without billing enabled; it is distinct from independently verified billing telemetry.',
        ]}
      />
    </div>
  );
}
