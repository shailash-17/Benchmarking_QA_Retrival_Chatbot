/** Pure formatting, statistical interpretation, and CSV export helpers. */

import type { BootstrapCI } from '../types/api';

export function formatPct(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return 'Pending';
  }
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatDecimal(val: number | null | undefined, digits = 4): string {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return '—';
  }
  return val.toFixed(digits);
}

export function formatSignedPct(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return '—';
  }
  const pct = val * 100;
  const sign = pct > 0 ? '+' : '';
  return `${sign}${pct.toFixed(digits)} pp`;
}

export function formatMs(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return '—';
  }
  if (val >= 1000) {
    return `${(val / 1000).toFixed(2)} s`;
  }
  return `${val.toFixed(digits)} ms`;
}

export function formatNumber(val: number | null | undefined, digits = 0): string {
  if (val === null || val === undefined || Number.isNaN(val)) {
    return '—';
  }
  return val.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatShortHash(hash: string | null | undefined, len = 10): string {
  if (!hash) return '—';
  return hash.length > len ? `${hash.slice(0, len)}…` : hash;
}

export function labelStrategy(s: string): string {
  switch (s) {
    case 'fixed_size':
      return 'Fixed-size';
    case 'section_aware':
      return 'Section-aware';
    case 'semantic':
      return 'Semantic';
    default:
      return s;
  }
}

export function labelMethod(m: string): string {
  switch (m) {
    case 'bm25':
      return 'BM25';
    case 'dense':
      return 'Dense (FAISS)';
    case 'hybrid':
      return 'Hybrid (RRF)';
    default:
      return m;
  }
}

export function labelEmbedding(e: string | null | undefined): string {
  if (!e || e === 'none') return 'None (lexical)';
  switch (e) {
    case 'minilm_l6_v2':
      return 'all-MiniLM-L6-v2';
    case 'bge_small_en_v1_5':
      return 'bge-small-en-v1.5';
    case 'gte_small':
      return 'gte-small';
    default:
      return e;
  }
}

export function labelScoreType(t: string): string {
  switch (t) {
    case 'bm25':
      return 'BM25 lexical score';
    case 'cosine_similarity':
      return 'Cosine similarity (IndexFlatIP)';
    case 'rrf_rank_fusion':
      return 'RRF score (k=60)';
    default:
      return t;
  }
}

/**
 * Determine whether a paired bootstrap CI excludes zero.
 * Never claim superiority when the CI spans zero.
 */
export function interpretCI(ci: BootstrapCI): 'positive' | 'negative' | 'inconclusive' | 'undefined' {
  if (!ci.defined) return 'undefined';
  if (ci.ci_low > 0) return 'positive';
  if (ci.ci_high < 0) return 'negative';
  return 'inconclusive';
}

export function downloadCsv(
  filename: string,
  headers: string[],
  rows: Array<Array<string | number | boolean | null | undefined>>,
): void {
  const escape = (cell: string | number | boolean | null | undefined): string => {
    if (cell === null || cell === undefined) return '';
    const str = String(cell);
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };
  const csv = [headers.map(escape).join(','), ...rows.map((r) => r.map(escape).join(','))].join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** Validate whether a sandbox combination has persisted dev indexes on disk. */
export function isValidSandboxConfig(
  strategy: string,
  method: string,
  embeddingModel: string,
): boolean {
  if (method === 'bm25') return true;
  if (strategy === 'fixed_size') {
    return ['minilm_l6_v2', 'bge_small_en_v1_5', 'gte_small'].includes(embeddingModel);
  }
  return embeddingModel === 'minilm_l6_v2';
}
