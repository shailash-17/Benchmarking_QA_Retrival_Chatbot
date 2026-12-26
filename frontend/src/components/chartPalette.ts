/** Consistent accessible color palette across all BenchQA Recharts visualizations. */

export const SERIES_COLORS = {
  fixed_size: '#2563eb',
  section_aware: '#0d9488',
  semantic: '#d97706',
  bm25: '#64748b',
  dense: '#2563eb',
  hybrid: '#4f46e5',
  minilm_l6_v2: '#2563eb',
  bge_small_en_v1_5: '#7c3aed',
  gte_small: '#0891b2',
  historical: '#94a3b8',
  positive: '#059669',
  negative: '#dc2626',
  neutral: '#64748b',
} as const;

export function getStrategyColor(strategy: string): string {
  switch (strategy) {
    case 'fixed_size':
      return SERIES_COLORS.fixed_size;
    case 'section_aware':
      return SERIES_COLORS.section_aware;
    case 'semantic':
      return SERIES_COLORS.semantic;
    default:
      return SERIES_COLORS.neutral;
  }
}

export function getMethodColor(method: string): string {
  switch (method) {
    case 'bm25':
      return SERIES_COLORS.bm25;
    case 'dense':
      return SERIES_COLORS.dense;
    case 'hybrid':
      return SERIES_COLORS.hybrid;
    default:
      return SERIES_COLORS.neutral;
  }
}

export function getEmbeddingColor(alias: string): string {
  switch (alias) {
    case 'minilm_l6_v2':
      return SERIES_COLORS.minilm_l6_v2;
    case 'bge_small_en_v1_5':
      return SERIES_COLORS.bge_small_en_v1_5;
    case 'gte_small':
      return SERIES_COLORS.gte_small;
    default:
      return SERIES_COLORS.neutral;
  }
}
