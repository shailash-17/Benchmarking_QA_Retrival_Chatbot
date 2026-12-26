import { AlertCircle, Loader2, Lock, Search, Sparkles } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import { ApiClientError, benchqaApi } from '../api/client';
import { ErrorState, LoadingState } from '../components/FeedbackStates';
import { StatusBadge } from '../components/StatusBadge';
import { useApiData } from '../hooks/useApiData';
import type {
  ChunkingStrategy,
  DemoRetrieveResponse,
  EmbeddingModelAlias,
  PaperDetailResponse,
  RetrievalMethod,
} from '../types/api';
import {
  formatMs,
  isValidSandboxConfig,
  labelEmbedding,
  labelMethod,
  labelScoreType,
  labelStrategy,
} from '../utils/format';

export function SandboxPage() {
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedPaperId, setSelectedPaperId] = useState('');
  const [paperDetail, setPaperDetail] = useState<PaperDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const [query, setQuery] = useState('What dataset and evaluation metric are used in this paper?');
  const [strategy, setStrategy] = useState<ChunkingStrategy>('fixed_size');
  const [method, setMethod] = useState<RetrievalMethod>('bm25');
  const [embeddingModel, setEmbeddingModel] = useState<EmbeddingModelAlias>('minilm_l6_v2');
  const [topK, setTopK] = useState<number>(5);

  const [retrieving, setRetrieving] = useState(false);
  const [retrieveError, setRetrieveError] = useState<ApiClientError | null>(null);
  const [result, setResult] = useState<DemoRetrieveResponse | null>(null);
  const inflightRef = useRef(false);

  const papersQ = useApiData(
    (s) => benchqaApi.getPapers({ split: 'dev', limit: 50 }, s),
    [],
  );

  const devPapers = useMemo(() => {
    const items = papersQ.data?.items ?? [];
    const q = searchTerm.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (p) => p.paper_id.toLowerCase().includes(q) || p.title.toLowerCase().includes(q),
    );
  }, [papersQ.data, searchTerm]);

  useEffect(() => {
    if (devPapers.length === 0) return;
    if (!selectedPaperId || !devPapers.some((p) => p.paper_id === selectedPaperId)) {
      setSelectedPaperId(devPapers[0].paper_id);
      setResult(null);
    }
  }, [devPapers, selectedPaperId]);

  useEffect(() => {
    if (!selectedPaperId) return;
    const ctrl = new AbortController();
    setDetailLoading(true);
    benchqaApi
      .getPaperDetail(selectedPaperId, ctrl.signal)
      .then((d) => {
        if (!ctrl.signal.aborted) {
          setPaperDetail(d);
          setDetailLoading(false);
        }
      })
      .catch(() => {
        if (!ctrl.signal.aborted) {
          setPaperDetail(null);
          setDetailLoading(false);
        }
      });
    return () => ctrl.abort();
  }, [selectedPaperId]);

  // Auto-coerce incompatible embedding model when switching chunking strategy
  useEffect(() => {
    if (method !== 'bm25' && strategy !== 'fixed_size' && embeddingModel !== 'minilm_l6_v2') {
      setEmbeddingModel('minilm_l6_v2');
    }
  }, [strategy, method, embeddingModel]);

  const configValid = isValidSandboxConfig(strategy, method, embeddingModel);

  const handleRetrieve = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedPaperId || !query.trim() || !configValid || inflightRef.current) return;
    inflightRef.current = true;
    setRetrieving(true);
    setRetrieveError(null);
    try {
      const resp = await benchqaApi.demoRetrieve({
        paper_id: selectedPaperId,
        query: query.trim(),
        strategy,
        method,
        embedding_model: embeddingModel,
        top_k: topK,
      });
      setResult(resp);
    } catch (err) {
      if (err instanceof ApiClientError) {
        setRetrieveError(err);
      } else {
        setRetrieveError(
          new ApiClientError(0, 'retrieval_error', 'Unexpected error executing local retrieval.'),
        );
      }
    } finally {
      inflightRef.current = false;
      setRetrieving(false);
    }
  };

  if (papersQ.loading) {
    return <LoadingState message="Loading development papers for the retrieval sandbox…" />;
  }
  if (papersQ.error) {
    return <ErrorState error={papersQ.error} onRetry={papersQ.retry} />;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Scientific Paper QA Retrieval Sandbox</h2>
          <p className="mt-1 text-sm text-slate-600">
            Interactive local CPU-only evidence retrieval strictly restricted to the 36{' '}
            <code className="font-mono text-xs">dev</code> split papers. Frozen evaluation papers
            and gold references are never exposed.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <StatusBadge tone="info" label="Dev Split Only (36 papers)" />
          <StatusBadge tone="neutral" label="Live AI Generation Disabled" />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controls panel */}
        <form
          onSubmit={handleRetrieve}
          className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-5"
        >
          <div>
            <label htmlFor="sb-search" className="block text-xs font-semibold text-slate-700">
              Search Development Papers
            </label>
            <input
              id="sb-search"
              type="text"
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              placeholder="Filter by title or arXiv ID…"
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
            />
          </div>

          <div>
            <label htmlFor="sb-paper" className="block text-xs font-semibold text-slate-700">
              Paper ({devPapers.length} matching dev papers)
            </label>
            <select
              id="sb-paper"
              value={selectedPaperId}
              onChange={(e) => {
                setSelectedPaperId(e.target.value);
                setResult(null);
              }}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              {devPapers.map((p) => (
                <option key={p.paper_id} value={p.paper_id}>
                  {p.paper_id} — {p.title.slice(0, 72)}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="sb-query" className="block text-xs font-semibold text-slate-700">
              Question / Query
            </label>
            <textarea
              id="sb-query"
              rows={3}
              maxLength={500}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="sb-strategy" className="block text-xs font-semibold text-slate-700">
                Chunking Strategy
              </label>
              <select
                id="sb-strategy"
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
              >
                <option value="fixed_size">Fixed-size</option>
                <option value="section_aware">Section-aware</option>
                <option value="semantic">Semantic</option>
              </select>
            </div>

            <div>
              <label htmlFor="sb-method" className="block text-xs font-semibold text-slate-700">
                Retrieval Method
              </label>
              <select
                id="sb-method"
                value={method}
                onChange={(e) => setMethod(e.target.value as RetrievalMethod)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
              >
                <option value="bm25">BM25 (Lexical)</option>
                <option value="dense">Dense (FAISS)</option>
                <option value="hybrid">Hybrid (RRF)</option>
              </select>
            </div>

            <div>
              <label htmlFor="sb-emb" className="block text-xs font-semibold text-slate-700">
                Embedding Model
              </label>
              <select
                id="sb-emb"
                value={embeddingModel}
                disabled={method === 'bm25'}
                onChange={(e) => setEmbeddingModel(e.target.value as EmbeddingModelAlias)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900 disabled:bg-slate-100 disabled:text-slate-400"
              >
                <option value="minilm_l6_v2">all-MiniLM-L6-v2</option>
                <option value="bge_small_en_v1_5" disabled={strategy !== 'fixed_size'}>
                  bge-small-en-v1.5 {strategy !== 'fixed_size' ? '(fixed_size only)' : ''}
                </option>
                <option value="gte_small" disabled={strategy !== 'fixed_size'}>
                  gte-small {strategy !== 'fixed_size' ? '(fixed_size only)' : ''}
                </option>
              </select>
            </div>

            <div>
              <label htmlFor="sb-k" className="block text-xs font-semibold text-slate-700">
                Top-K Chunks
              </label>
              <select
                id="sb-k"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
              >
                {[1, 3, 5, 8, 10].map((k) => (
                  <option key={k} value={k}>
                    K = {k}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex flex-col gap-2 pt-1">
            <button
              type="submit"
              disabled={retrieving || !selectedPaperId || !query.trim() || !configValid}
              className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-accent-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-accent-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {retrieving ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>
                    {method === 'bm25'
                      ? 'Retrieving evidence…'
                      : 'Retrieving (first dense call may take ~15–50s to load local CPU model)…'}
                  </span>
                </>
              ) : (
                <>
                  <Search className="h-4 w-4" aria-hidden="true" />
                  <span>Retrieve Evidence</span>
                </>
              )}
            </button>

            <button
              type="button"
              disabled
              title="Live AI answer generation is disabled until explicitly authorized."
              className="inline-flex w-full cursor-not-allowed items-center justify-center gap-2 rounded-lg border border-slate-200 bg-slate-100 px-4 py-2 text-xs font-medium text-slate-500"
            >
              <Lock className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Generate Answer (Disabled — live AI unauthorized)</span>
            </button>
          </div>

          <p className="rounded-lg bg-slate-50 p-2.5 text-[11px] leading-relaxed text-slate-600">
            <Sparkles className="mr-1 inline h-3 w-3 text-slate-500" aria-hidden="true" />
            Offline evidence retrieval runs locally on CPU with zero API spend. AI answer
            generation (Gemini) is intentionally disabled by default in Phase 10.
          </p>
        </form>

        {/* Paper metadata & results panel */}
        <div className="space-y-4 lg:col-span-7">
          {detailLoading ? (
            <LoadingState message="Loading paper metadata…" />
          ) : (
            paperDetail && (
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="font-mono text-[11px] text-slate-500">
                      arXiv:{paperDetail.paper_id} · dev split
                    </div>
                    <h3 className="mt-0.5 text-sm font-bold text-slate-900">{paperDetail.title}</h3>
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {paperDetail.section_count} sections · {paperDetail.paragraph_count} paragraphs
                  </div>
                </div>
                {paperDetail.abstract && (
                  <p className="mt-2 line-clamp-3 text-xs leading-relaxed text-slate-600">
                    {paperDetail.abstract}
                  </p>
                )}
              </div>
            )
          )}

          {retrieveError && (
            <div
              role="alert"
              className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-900"
            >
              <div className="flex items-start gap-2">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
                <div>
                  <div className="font-semibold">Retrieval error ({retrieveError.code})</div>
                  <p className="mt-0.5">{retrieveError.message}</p>
                </div>
              </div>
            </div>
          )}

          {result && (
            <div className="space-y-4">
              {/* Explicit monotonic latency breakdown */}
              <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-700">
                    Measured Latency Breakdown (Monotonic Timers)
                  </h3>
                  <span className="font-mono text-[11px] text-slate-500">
                    {labelStrategy(result.strategy)} · {labelMethod(result.method)} ·{' '}
                    {labelEmbedding(result.embedding_model)}
                  </span>
                </div>
                <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-3 lg:grid-cols-6">
                  {[
                    { label: 'Queue / Lock', v: result.queue_wait_latency_ms },
                    { label: 'Model Init', v: result.model_load_latency_ms },
                    { label: 'Query Embed', v: result.query_embedding_latency_ms },
                    { label: 'Index Load', v: result.index_load_latency_ms },
                    { label: 'Search Only', v: result.search_latency_ms },
                    { label: 'End-to-End', v: result.end_to_end_latency_ms },
                  ].map((item) => (
                    <div key={item.label} className="rounded-lg bg-slate-50 p-2">
                      <div className="text-[10px] text-slate-500">{item.label}</div>
                      <div className="mt-0.5 font-mono font-semibold text-slate-900">
                        {formatMs(item.v, 2)}
                      </div>
                    </div>
                  ))}
                </div>
                <p className="mt-2 text-[11px] text-slate-500">
                  {result.score_note} · Total context tokens:{' '}
                  <strong className="font-mono text-slate-800">{result.context_tokens_total}</strong>
                </p>
              </div>

              {/* Ranked evidence cards */}
              <div className="space-y-3">
                {result.chunks.map((chunk) => (
                  <article
                    key={chunk.chunk_id}
                    className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-flex h-6 w-6 items-center justify-center rounded-full bg-navy-900 text-xs font-bold text-white">
                          {chunk.rank}
                        </span>
                        <span className="text-xs font-semibold text-slate-900">
                          {chunk.section_path || 'Document Body'}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                        <span className="rounded bg-accent-50 px-2 py-0.5 font-semibold text-accent-800">
                          {chunk.score.toFixed(4)} ({labelScoreType(chunk.score_type)})
                        </span>
                        <span className="rounded bg-slate-100 px-2 py-0.5 text-slate-600">
                          {chunk.token_count} tok
                        </span>
                      </div>
                    </div>
                    <p className="mt-2.5 whitespace-pre-wrap text-xs leading-relaxed text-slate-700">
                      {chunk.text}
                    </p>
                    <div className="mt-2.5 flex flex-wrap gap-3 font-mono text-[10px] text-slate-500">
                      <span>Chunk ID: {chunk.chunk_id}</span>
                      <span>Paragraph provenance: {chunk.source_paragraph_ids.join(', ')}</span>
                    </div>
                  </article>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
