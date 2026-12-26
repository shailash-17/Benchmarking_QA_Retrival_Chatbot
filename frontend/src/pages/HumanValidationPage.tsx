import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { benchqaApi } from '../api/client';
import { SERIES_COLORS } from '../components/chartPalette';
import { ErrorState, LimitationsCallout, LoadingState } from '../components/FeedbackStates';
import { MetricCard } from '../components/MetricCard';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import type { ValidationCohortRow } from '../types/api';
import { formatDecimal, formatPct } from '../utils/format';

function cohortLabel(c: string): string {
  switch (c) {
    case 'K5_G0_pilot_v3':
      return 'G0 K=5 Validation (v3)';
    case 'K5_G1_challenge_v3':
      return 'G1 K=5 Challenge Set (v3)';
    case 'K8_dev_pilot_v1':
      return 'Fresh K=8 Dev Pilot (v1)';
    default:
      return c;
  }
}

function sensitivityKey(cohort: string): string {
  switch (cohort) {
    case 'K5_G0_pilot_v3':
      return 'G0_K5_n11';
    case 'K5_G1_challenge_v3':
      return 'G1_K5_n14';
    case 'K8_dev_pilot_v1':
      return 'K8_dev_pilot_n16';
    default:
      return cohort;
  }
}

export function HumanValidationPage() {
  const valQ = useApiData((s) => benchqaApi.getValidationSummary(s));

  if (valQ.loading) {
    return <LoadingState message="Loading human–judge validation audits…" />;
  }
  if (valQ.error || !valQ.data) {
    return (
      <ErrorState
        error={valQ.error ?? { message: 'Validation summary unavailable.' }}
        onRetry={valQ.retry}
      />
    );
  }

  const data = valQ.data;
  const datasets = data.union_macro_f1_sensitivity.datasets ?? {};

  const chartData = data.cohorts.map((c) => ({
    cohort: cohortLabel(c.cohort).replace(' Validation', '').replace(' Dev Pilot', ''),
    substantiveExact: Number((c.substantive_exact_agreement * 100).toFixed(2)),
    abstentionExact: Number((c.abstention_exact_agreement * 100).toFixed(2)),
    refMacroF1:
      c.macro_f1_ref_supported !== null ? Number((c.macro_f1_ref_supported * 100).toFixed(2)) : null,
    unionMacroF1:
      c.macro_f1_union_sensitivity !== null
        ? Number((c.macro_f1_union_sensitivity * 100).toFixed(2))
        : null,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Human Validation &amp; Judge Audit</h2>
          <p className="mt-1 text-sm text-slate-600">
            Development-split evaluation of{' '}
            <code className="rounded bg-slate-100 px-1 py-0.5 font-mono text-xs">
              {data.judge_model}
            </code>{' '}
            (<code className="font-mono text-xs">{data.judge_prompt}</code>). Strictly aggregate
            metrics — no private evaluator comments or submissions are exposed.
          </p>
        </div>
        <StatusBadge tone="warning" label="Judge status: INCONCLUSIVE — provisional automated judge" />
      </div>

      {/* Option C Final Decision Banner */}
      <div className="rounded-xl border border-slate-200 bg-slate-50 px-5 py-4 text-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-slate-900">
            Final Frozen Experiment Scope (Approved Option C)
          </h3>
          <StatusBadge tone="warning" label="Faithfulness: NOT EVALUATED" compact />
        </div>
        <p className="mt-1.5 text-xs leading-relaxed">
          Because development-stage judge validation remained <strong>INCONCLUSIVE</strong>, the
          frozen Phase 7C-C evaluation ran <strong>without</strong> automated faithfulness judging.
          <strong> Automated faithfulness:</strong> NOT EVALUATED ·{' '}
          <strong>Supported-answer coverage:</strong> NOT EVALUATED ·{' '}
          <strong>Judge-based abstention appropriateness:</strong> NOT EVALUATED. Citation ID
          validity measures supplied chunk membership only (not factual entailment), and
          substantive answer coverage is not supported-answer coverage.
        </p>
      </div>

      {/* Mandatory prominent warning */}
      <div className="rounded-xl border-2 border-amber-300 bg-amber-50 px-5 py-4 text-amber-950">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold">
            Judge Status: INCONCLUSIVE — Provisional Automated Judge
          </h3>
          <StatusBadge tone="pending" label="Faculty mentor review: pending" compact />
        </div>
        <p className="mt-1.5 text-xs leading-relaxed">
          <strong>Do NOT represent faithfulness_judge_v1 as independently validated.</strong> Both
          the K=5 and K=8 rounds exhibited 24/24 identical free-text comments across annotator
          pairs (unresolved provenance/independence) and severe class imbalance (single-class
          substantive labels in K=8: supported = 16/16). Zero-value Kappa metrics reflect degenerate
          distributions rather than calibrated reliability.
        </p>
      </div>

      {/* Comparison chart */}
      <section className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Human–Judge Exact Agreement Across Dev Cohorts
          </h3>
          <p className="mb-3 text-xs text-slate-500">
            Separate development cohorts (G1 is a challenge set, not representative of full corpus)
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="cohort" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar
                  dataKey="substantiveExact"
                  name="Substantive Exact %"
                  fill={SERIES_COLORS.dense}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
                <Bar
                  dataKey="abstentionExact"
                  name="Abstention Exact %"
                  fill={SERIES_COLORS.section_aware}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Macro F1: Reference-Supported vs. Union-Class Sensitivity
          </h3>
          <p className="mb-3 text-xs text-slate-500">
            Sensitivity analysis exposes the K=8 single-class artifact (0.9333 → 0.4667)
          </p>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="cohort" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                <Tooltip
                  formatter={(v: number) => [`${v.toFixed(2)}%`, '']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar
                  dataKey="refMacroF1"
                  name="Ref-Supported Macro F1"
                  fill={SERIES_COLORS.hybrid}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
                <Bar
                  dataKey="unionMacroF1"
                  name="Union-Class Sensitivity F1"
                  fill={SERIES_COLORS.semantic}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Three separate cohort cards */}
      <section className="space-y-4">
        {data.cohorts.map((cohort: ValidationCohortRow) => {
          const sens = datasets[sensitivityKey(cohort.cohort)];
          return (
            <div
              key={cohort.cohort}
              className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
                <div>
                  <h3 className="text-base font-bold text-slate-900">
                    {cohortLabel(cohort.cohort)}
                  </h3>
                  <p className="text-xs text-slate-500">
                    Substantive n={cohort.substantive_n} · Abstention n={cohort.abstention_n} ·
                    Reference classes included:{' '}
                    <code className="font-mono">{cohort.macro_f1_classes_included}</code>
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {cohort.cohort === 'K5_G1_challenge_v3' && (
                    <StatusBadge tone="danger" label="Challenge-set bias" compact />
                  )}
                  <StatusBadge tone="warning" label="INCONCLUSIVE (provisional)" compact />
                </div>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                <MetricCard
                  label="Subst. Exact"
                  value={formatPct(cohort.substantive_exact_agreement)}
                  subtitle={`95% CI [${(cohort.substantive_ci_low * 100).toFixed(1)}, ${(cohort.substantive_ci_high * 100).toFixed(1)}]%`}
                />
                <MetricCard
                  label="Cohen's κ"
                  value={
                    cohort.cohens_kappa === null ? 'Undefined' : formatDecimal(cohort.cohens_kappa, 4)
                  }
                  subtitle={cohort.cohens_kappa === 0 ? 'Degenerate / chance' : 'Substantive'}
                  muted={cohort.cohens_kappa === null}
                />
                <MetricCard
                  label="Quad. Weighted κ"
                  value={
                    cohort.quadratic_weighted_kappa === null
                      ? 'Undefined'
                      : formatDecimal(cohort.quadratic_weighted_kappa, 4)
                  }
                  subtitle="Ordinal faithfulness"
                  muted={cohort.quadratic_weighted_kappa === null}
                />
                <MetricCard
                  label="Abstention Exact"
                  value={formatPct(cohort.abstention_exact_agreement)}
                  subtitle={`n=${cohort.abstention_n} · κ=${cohort.abstention_kappa === null ? 'Undef.' : cohort.abstention_kappa.toFixed(2)}`}
                />
                <MetricCard
                  label="Ref Macro F1"
                  value={formatDecimal(cohort.macro_f1_ref_supported, 4)}
                  subtitle={cohort.macro_f1_classes_included}
                  muted={cohort.macro_f1_ref_supported === null}
                />
                <MetricCard
                  label="Union Macro F1"
                  value={formatDecimal(cohort.macro_f1_union_sensitivity, 4)}
                  subtitle="Sensitivity only"
                  muted={cohort.macro_f1_union_sensitivity === null}
                />
              </div>

              {sens && (
                <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                  <div className="font-semibold text-slate-800">
                    Per-class F1 under Union of Observed Classes (Sensitivity Analysis)
                  </div>
                  {sens.per_class_f1_under_union &&
                    Object.keys(sens.per_class_f1_under_union).length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-3">
                        {Object.entries(sens.per_class_f1_under_union).map(([cls, f1]) => (
                          <div
                            key={cls}
                            className="rounded border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-[11px]"
                          >
                            <span className="text-slate-600">{cls}: </span>
                            <span className="font-bold text-slate-900">{f1.toFixed(4)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  <p className="mt-2 text-[11px] text-slate-600">
                    Reference classes: [{sens.reference_supported_classes.join(', ')}] · Judge
                    predicted classes: [{sens.predicted_classes.join(', ')}] · Delta vs historical
                    ref-supported Macro F1:{' '}
                    <span className="font-mono font-semibold">
                      {sens.delta !== null ? sens.delta.toFixed(4) : '—'}
                    </span>
                  </p>
                </div>
              )}
            </div>
          );
        })}
      </section>

      <LimitationsCallout
        title="Provenance & Validation Limitations"
        items={[
          ...data.provenance_limitations,
          'Human-human exact agreement appeared perfect because both annotator submissions contained identical free-text comments — automated checks cannot prove or disprove independence.',
          'G1 K=5 is an intentionally enriched challenge set and must not be generalized as corpus-wide error frequency.',
          'Undefined agreement metrics are displayed explicitly as Undefined — never coerced to zero.',
        ]}
      />
    </div>
  );
}
