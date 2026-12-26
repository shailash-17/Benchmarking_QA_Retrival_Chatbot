import { benchqaApi } from '../api/client';
import {
  ErrorState,
  LimitationsCallout,
  LoadingState,
  PendingStateBanner,
} from '../components/FeedbackStates';
import { MetricCard } from '../components/MetricCard';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import { formatPct } from '../utils/format';

export function EndToEndExperimentsPage() {
  const p7cQ = useApiData((s) => benchqaApi.getPhase7CStatus(s));

  if (p7cQ.loading) {
    return <LoadingState message="Checking Phase 7C end-to-end experiment status…" />;
  }
  if (p7cQ.error || !p7cQ.data) {
    return (
      <ErrorState
        error={p7cQ.error ?? { message: 'Phase 7C status unavailable.' }}
        onRetry={p7cQ.retry}
      />
    );
  }

  const p7c = p7cQ.data;
  const isPending = p7c.status === 'pending';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">End-to-End Experiments (Phase 7C)</h2>
          <p className="mt-1 text-sm text-slate-600">
            Pre-registered frozen generation and faithfulness evaluation across three retrieval
            configurations. Populates automatically once verified Phase 7C artifacts are produced.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <StatusBadge
            tone={isPending ? 'pending' : 'success'}
            label={isPending ? 'Status: Pending execution' : 'Status: Completed'}
          />
          <StatusBadge tone="warning" label="Judge: INCONCLUSIVE (provisional)" />
        </div>
      </div>

      {isPending && (
        <PendingStateBanner
          title="Phase 7C Frozen Generation & Judging Has Not Been Executed"
          description="No live cloud LLM generation or judging calls are authorized from this dashboard. All end-to-end accuracy, faithfulness, abstention, citation, and ranking fields below are genuinely null (Pending) — zero simulated or placeholder scores are displayed."
          details={[
            `Locked stratified subset: ${p7c.planned_questions} frozen evaluation questions (1 per unique paper)`,
            `Planned retrieval configurations: ${p7c.planned_configurations} (BM25, MiniLM Dense, Hybrid RRF — fixed_size v1.1.0, K=8)`,
            `Workload: ${p7c.planned_generations} generations + ${p7c.planned_judgments} judge calls (${p7c.completed_generations} completed)`,
            'There is intentionally no button to trigger Phase 7C from the browser.',
          ]}
        />
      )}

      {/* Locked Protocol Summary */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-900">Pre-Registered Experimental Protocol</h3>
        <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg bg-slate-50 p-3">
            <div className="text-slate-500">Configurations</div>
            <div className="mt-1 font-semibold text-slate-900">
              BM25 · MiniLM Dense · Hybrid RRF
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">fixed_size v1.1.0 · K=8</div>
          </div>
          <div className="rounded-lg bg-slate-50 p-3">
            <div className="text-slate-500">Frozen Subset</div>
            <div className="mt-1 font-semibold text-slate-900">
              {p7c.planned_questions} Questions (96 Papers)
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">Manifest SHA 2f70800f…</div>
          </div>
          <div className="rounded-lg bg-slate-50 p-3">
            <div className="text-slate-500">Generator &amp; Judge</div>
            <div className="mt-1 font-semibold text-slate-900">
              Gemini 3.5 Flash Lite / GPT-OSS 120B
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">qa_grounded_v1 · judge v1</div>
          </div>
          <div className="rounded-lg bg-slate-50 p-3">
            <div className="text-slate-500">Execution Progress</div>
            <div className="mt-1 font-semibold text-slate-900">
              {p7c.completed_generations} / {p7c.planned_generations} generated
            </div>
            <div className="mt-0.5 text-[11px] text-slate-500">
              {p7c.completed_judgments} / {p7c.planned_judgments} judged
            </div>
          </div>
        </div>
      </section>

      {/* Null-aware metric grid ready for future real Phase 7C artifacts */}
      <section aria-label="End-to-end Phase 7C metrics">
        <h3 className="mb-3 text-sm font-semibold text-slate-900">
          End-to-End Evaluation Metrics {isPending && '(Pending Phase 7C)'}
        </h3>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Exact Match"
            value={formatPct(p7c.exact_match)}
            subtitle="Normalized exact match vs reference"
            muted={p7c.exact_match === null}
          />
          <MetricCard
            label="Token F1"
            value={formatPct(p7c.token_f1)}
            subtitle="Token-level overlap vs reference"
            muted={p7c.token_f1 === null}
          />
          <MetricCard
            label="Supported Answer Coverage"
            value={formatPct(p7c.supported_answer_coverage)}
            subtitle="End-to-end supported fraction"
            muted={p7c.supported_answer_coverage === null}
          />
          <MetricCard
            label="Substantive Faithfulness"
            value={formatPct(p7c.faithfulness_substantive_valid)}
            subtitle="Provisional judge v1 (non-abstained)"
            muted={p7c.faithfulness_substantive_valid === null}
          />
          <MetricCard
            label="Answerable Abstention"
            value={formatPct(p7c.answerable_abstention_rate)}
            subtitle="Lower is better on answerable Qs"
            muted={p7c.answerable_abstention_rate === null}
          />
          <MetricCard
            label="Unanswerable Abstention"
            value={formatPct(p7c.unanswerable_abstention_rate)}
            subtitle="Higher is better on unanswerable Qs"
            muted={p7c.unanswerable_abstention_rate === null}
          />
          <MetricCard
            label="Citation Completeness"
            value={formatPct(p7c.citation_completeness_rate)}
            subtitle="Valid cited chunk IDs per answer"
            muted={p7c.citation_completeness_rate === null}
          />
          <MetricCard
            label="Final Configuration Ranking"
            value={p7c.final_configuration_ranking ? `${p7c.final_configuration_ranking.length} ranked` : 'Pending'}
            subtitle="Awaits retrieval-to-answer gap analysis"
            muted={p7c.final_configuration_ranking === null}
          />
        </div>
      </section>

      <section className="rounded-xl border border-dashed border-slate-300 bg-white p-6 text-center">
        <h3 className="text-sm font-semibold text-slate-800">
          Retrieval-to-Answer Gap Analysis &amp; Final Ranking
        </h3>
        <p className="mx-auto mt-1 max-w-xl text-xs text-slate-500">
          When Phase 7C artifacts are persisted and served by{' '}
          <code className="font-mono">GET /api/experiments/phase7c</code>, this section will
          automatically render the 4-way quadrant breakdown (evidence retrieved/missed × answer
          correct/incorrect) and configuration ranking without fabricating interim charts.
        </p>
      </section>

      <LimitationsCallout title="Phase 7C Readiness Disclosures" items={p7c.limitations} />
    </div>
  );
}
