# BenchQA Frontend Dashboard (Planned — Phase 3)

This directory will house the **React + Vite + Tailwind CSS + Recharts** interactive dashboard built in Module 3 / Phase 3.

## Planned Views

1. **Overview:** Benchmark manifest metadata, corpus size, split sizes, and answer-type distribution.
2. **Controlled Study Leaderboard:** Filterable ranking of real measured runs across chunking, retrieval, embedding, and Top-K axes with confidence intervals.
3. **Retrieval vs. Answer Gap Analysis:** 4-way quadrant breakdown (retrieved/missed × correct/wrong) with inspectable per-question traces.
4. **Judge Validation:** Human–LLM agreement scores (Cohen's κ, Spearman's ρ, percent agreement, F1), confusion matrix, and disagreements.
5. **Recommendations:** Evidence-based guidance derived strictly from measured experiment results.

## Rules

- No frontend scaffolding or `npm install` is executed in Phase 0.
- The frontend must never contain API keys or simulated/hardcoded experiment results.
- All views will read from the local FastAPI backend (`http://127.0.0.1:8000`) and render honest empty states when no data exists.
