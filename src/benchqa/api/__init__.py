"""FastAPI backend serving verified BenchQA results.

Responsibilities (Phase 3):
- Expose read-only REST endpoints for benchmark metadata, experiment runs, traces, gap analysis,
  human-LLM judge validation metrics, and recommendations.
- Never expose `.env` values, API keys, or fabricated demo data.
"""
