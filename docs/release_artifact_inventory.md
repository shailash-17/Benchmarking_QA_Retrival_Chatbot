# BenchQA — Safe Release Artifact Inventory

> **Rule:** Never publish credentials, private faculty approval metadata, raw human evaluator worksheets/comments, SQLite caches containing raw provider outputs, QASPER full paper text, or third-party model weights.

## 1. Safe to Include in Public Source Release (Tracked in Git)
- **Source code:** `src/benchqa/` (ingestion, corpus, benchmark, chunking, embeddings, retrieval, generation, evaluation, validation, experiments, analysis, FastAPI `v0.10.3`).
- **Frontend:** `frontend/src/`, configs, `package.json`, `package-lock.json`, `frontend/.env.example` (no secrets).
- **Configs & templates:** `configs/*.yaml`, `.env.example` (empty placeholders only), `docs/faculty_approval_template.json` (blank `PENDING` template only).
- **Tests:** `tests/` (isolated unit/contract tests; note `tests/test_generation.py:101` contains a clearly fake redaction fixture `"AIzaSyFAKEKEYVALUE0123456789ABCDEFGH"`).
- **Documentation & protocol:** `README.md`, `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `AGENTS.md`, `docs/*.md`.
- **Helper scripts:** `scripts/start_benchqa.ps1`.

## 2. Optional Separate Public Research Bundle (Verify Before Sharing Externally)
- Aggregate research summaries & manifests (no raw paper text, no API keys, no evaluator identity/comments):
  - `artifacts/phase8b_final_research_analysis/reports/final_research_findings.md`
  - `artifacts/phase8b_final_research_analysis/reports/research_limitations.md`
  - `artifacts/phase8b_final_research_analysis/tables/final_comparison_tables.csv`
  - `artifacts/phase8b_final_research_analysis/statistical_analysis/paired_statistical_results.json`
  - `artifacts/phase8b_final_research_analysis/dashboard_data/benchqa_dashboard_v2.json`
  - `artifacts/phase8b_final_research_analysis/charts/*.svg` (`15` final vector SVGs)
  - `artifacts/phase8a_research_analysis/charts/*.svg` (`12` historical vector SVGs)
  - `artifacts/phase10_3_dashboard/openapi_v0_10_3.json`
  - `artifacts/phase10_3_dashboard/screenshots/*.png` + `screenshot_manifest.json` (`27` local UI PNGs)

## 3. Strictly Excluded from Public Release (Gitignored)
- `.env` (real API keys — **NEVER** share or commit).
- `artifacts/frozen_generation_phase7c_option_c/faculty_approval_option_c.json` (contains owner/faculty names & verbal approval record).
- `artifacts/human_validation*/`, `artifacts/supervised_human_audit*/` (private evaluator workbooks, raw comments, backups, independence audit files).
- `data/` (downloaded QASPER paper texts, processed corpus, `data/benchqa.db` SQLite database).
- `cache/` (embeddings, FAISS/BM25 indexes, retrieval JSONLs).
- `models/` (Hugging Face model weights).
- `.venv/`, `frontend/node_modules/`, `frontend/dist/`.
