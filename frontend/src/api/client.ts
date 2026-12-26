/**
 * Typed HTTP API client for the local BenchQA FastAPI backend.
 *
 * Security & integrity rules:
 * - Zero API keys or direct calls to Gemini/Groq from the browser.
 * - Zero fabricated fallback responses when the backend is offline or errors.
 * - Supports request cancellation, configurable timeouts, and read-only caching.
 * - Never auto-retries retrieval or AI generation requests.
 */

import type {
  ApiErrorEnvelope,
  BenchmarkSummaryResponse,
  BootstrapResponse,
  BreakdownsResponse,
  ChartListResponse,
  DemoRetrieveRequest,
  DemoRetrieveResponse,
  EfficiencyResponse,
  FindingsReportResponse,
  HealthResponse,
  MatchedBudgetResponse,
  PaperDetailResponse,
  PaperListResponse,
  Phase7CStatusResponse,
  RetrievalDataResponse,
  ValidationSummaryResponse,
} from '../types/api';

const DEFAULT_BASE_URL = 'http://127.0.0.1:8000';
const DEFAULT_TIMEOUT_MS = Number(import.meta.env.VITE_API_TIMEOUT_MS ?? 15000);
const DEFAULT_RETRIEVAL_TIMEOUT_MS = Number(import.meta.env.VITE_RETRIEVAL_TIMEOUT_MS ?? 120000);

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  return (configured && configured.trim().length > 0 ? configured : DEFAULT_BASE_URL).replace(
    /\/+$/,
    '',
  );
}

export function getRetrievalTimeoutMs(): number {
  return Number.isFinite(DEFAULT_RETRIEVAL_TIMEOUT_MS) && DEFAULT_RETRIEVAL_TIMEOUT_MS > 0
    ? DEFAULT_RETRIEVAL_TIMEOUT_MS
    : 120000;
}

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details?: Record<string, unknown>;

  constructor(status: number, code: string, message: string, details?: Record<string, unknown>) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

interface CacheEntry {
  data: unknown;
  expiresAt: number;
}

const readCache = new Map<string, CacheEntry>();
const READ_CACHE_TTL_MS = 60_000;

export function clearApiCache(): void {
  readCache.clear();
}

interface RequestOptions {
  method?: 'GET' | 'POST';
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
  cacheable?: boolean;
}

function combineSignals(
  externalSignal: AbortSignal | undefined,
  timeoutMs: number,
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      window.clearTimeout(timer);
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
    },
  };
}

async function requestJson<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const method = opts.method ?? 'GET';
  const url = `${getApiBaseUrl()}${path}`;
  const cacheable = method === 'GET' && opts.cacheable !== false;

  if (cacheable) {
    const hit = readCache.get(url);
    if (hit && hit.expiresAt > Date.now()) {
      return hit.data as T;
    }
  }

  const { signal, cleanup, didTimeout } = combineSignals(
    opts.signal,
    opts.timeoutMs ?? DEFAULT_TIMEOUT_MS,
  );
  try {
    const res = await fetch(url, {
      method,
      headers: opts.body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal,
    });

    if (!res.ok) {
      let code = `http_${res.status}`;
      let message = `Request failed with HTTP ${res.status}.`;
      let details: Record<string, unknown> | undefined;
      try {
        const errJson = (await res.json()) as Partial<ApiErrorEnvelope>;
        if (errJson?.error) {
          code = errJson.error.code || code;
          message = errJson.error.message || message;
          details = errJson.error.details;
        }
      } catch {
        // Non-JSON error body
      }
      throw new ApiClientError(res.status, code, message, details);
    }

    const data = (await res.json()) as T;
    if (cacheable) {
      readCache.set(url, { data, expiresAt: Date.now() + READ_CACHE_TTL_MS });
    }
    return data;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === 'AbortError') {
      if (didTimeout()) {
        throw new ApiClientError(
          408,
          'request_timeout',
          'The request timed out before the local backend finished responding.',
        );
      }
      throw err;
    }
    throw new ApiClientError(
      0,
      'network_error',
      `Cannot connect to BenchQA FastAPI backend at ${getApiBaseUrl()}. Verify the server is running on 127.0.0.1:8000.`,
    );
  } finally {
    cleanup();
  }
}

export const benchqaApi = {
  getHealth: (signal?: AbortSignal) =>
    requestJson<HealthResponse>('/api/health', { signal, cacheable: false }),

  getBenchmarkSummary: (signal?: AbortSignal) =>
    requestJson<BenchmarkSummaryResponse>('/api/benchmark/summary', { signal }),

  getPapers: (
    params: { split?: 'dev' | 'eval'; search?: string; offset?: number; limit?: number },
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams();
    if (params.split) qs.set('split', params.split);
    if (params.search?.trim()) qs.set('search', params.search.trim());
    if (params.offset !== undefined) qs.set('offset', String(params.offset));
    if (params.limit !== undefined) qs.set('limit', String(params.limit));
    return requestJson<PaperListResponse>(`/api/benchmark/papers?${qs.toString()}`, { signal });
  },

  getPaperDetail: (paperId: string, signal?: AbortSignal) =>
    requestJson<PaperDetailResponse>(`/api/benchmark/papers/${encodeURIComponent(paperId)}`, {
      signal,
    }),

  getRetrievalPrimary: (study?: string, signal?: AbortSignal) => {
    const qs = study ? `?study=${encodeURIComponent(study)}` : '';
    return requestJson<RetrievalDataResponse>(`/api/retrieval/primary${qs}`, { signal });
  },

  getRetrievalExtended: (
    filters?: { strategy?: string; method?: string; embedding?: string; top_k?: number },
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams();
    if (filters?.strategy) qs.set('strategy', filters.strategy);
    if (filters?.method) qs.set('method', filters.method);
    if (filters?.embedding) qs.set('embedding', filters.embedding);
    if (filters?.top_k) qs.set('top_k', String(filters.top_k));
    const q = qs.toString();
    return requestJson<RetrievalDataResponse>(`/api/retrieval/extended${q ? `?${q}` : ''}`, {
      signal,
    });
  },

  getMatchedBudget: (signal?: AbortSignal) =>
    requestJson<MatchedBudgetResponse>('/api/retrieval/matched-budget', { signal }),

  getBreakdowns: (signal?: AbortSignal) =>
    requestJson<BreakdownsResponse>('/api/retrieval/breakdowns', { signal }),

  getEfficiency: (signal?: AbortSignal) =>
    requestJson<EfficiencyResponse>('/api/retrieval/efficiency', { signal }),

  getBootstrap: (signal?: AbortSignal) =>
    requestJson<BootstrapResponse>('/api/retrieval/bootstrap', { signal }),

  getValidationSummary: (signal?: AbortSignal) =>
    requestJson<ValidationSummaryResponse>('/api/validation/summary', { signal }),

  getPhase7CStatus: (signal?: AbortSignal) =>
    requestJson<Phase7CStatusResponse>('/api/experiments/phase7c', { signal, cacheable: false }),

  getCharts: (signal?: AbortSignal) => requestJson<ChartListResponse>('/api/charts', { signal }),

  getChartUrl: (chartId: string): string =>
    `${getApiBaseUrl()}/api/charts/${encodeURIComponent(chartId)}`,

  getFindingsReport: (signal?: AbortSignal, version: 'v1' | 'v2' = 'v2') =>
    requestJson<FindingsReportResponse>(`/api/reports/findings?version=${version}`, { signal }),

  getLimitationsReport: (signal?: AbortSignal) =>
    requestJson<FindingsReportResponse>('/api/reports/limitations', { signal }),

  /** Local CPU-only retrieval over `dev` papers. Never auto-retried on timeout. */
  demoRetrieve: (payload: DemoRetrieveRequest, signal?: AbortSignal) =>
    requestJson<DemoRetrieveResponse>('/api/demo/retrieve', {
      method: 'POST',
      body: payload,
      signal,
      timeoutMs: getRetrievalTimeoutMs(),
      cacheable: false,
    }),
};
