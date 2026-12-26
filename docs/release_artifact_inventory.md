# BenchQA — Safe Release Artifact Inventory

> **Rule:** Never publish credentials, private faculty approval metadata, raw human evaluator worksheets/comments, SQLite caches containing raw provider outputs, QASPER full paper text, or third-party model weights.

## 1. Safe to Include in Public Source Release (Tracked in Git)
- **Source code:** `src/benchqa/` (ingestion, corpus, benchmark, chunking, embeddings, retrieval, generation, evaluation, validation, experiments, analysis, FastAPI `v0.10.3`).
- **Frontend:** `frontend/src/`, configs, `package.json`, `package-lock.json`, `frontend/.env.example` (no secrets).
- **Configs & templates:** `configs/*.yaml`, `.env.example` (empty placeholders only), `docs/faculty_approval_template.json` (blank `PENDING` template only).
- **Tests:** `tests/` (isolated unit/contract tests; note `tests/test_generation.py:101` contains a clearly fake redaction fixture `"AIzaSyFAKEKEYVALUE0123456789ABCDEFGH"`).
- **Documentation & protocol:** `README.md`, `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `AGENTS.md`, `docs/*.md`.
- **Helper scripts:** `scripts/start_benchqa.ps1`.

- **Optional Separate Public Research Bundle (`artifacts/release_bundle_v1.zip`, gitignored — BUILT & VERIFIED):**
  - `38` allowlisted aggregate files (`27` vector SVGs, `benchqa_dashboard_v1.json`, `benchqa_dashboard_v2.json`, manifests, findings, limitations, comparison CSV, paired bootstrap JSON, `openapi_v0_10_3.json`, `BUNDLE_README.md`), `73,448` bytes compressed.
  - SHA-256: `3570b7ca543139a9b6cd02e2bb54e0953a2531df8b499ca660a1f8621a528cde` (`artifacts/release_bundle_v1.zip.sha256`).
  - Sensitive-data scan: **`0` hits** (private GCP `project_id` and personal names redacted **only** inside bundle copies; original internal scientific artifacts remain byte-identical).
  - Isolated clean-clone test: `38/38` checksums verified; `/api/dashboard/v2`, `/api/experiments/phase7c`, `/api/charts` (`27` SVGs), `/api/reports/findings`, `/api/reports/limitations`, `/api/retrieval/primary`, and `/api/validation/summary` all returned HTTP `200`; `/api/health` honestly reports `status: degraded`, `database_available: false`, `artifacts_available: false` (because `benchmark_manifest.json` is absent); `/api/benchmark/papers` and `/api/demo/retrieve` return honest `503 papers_missing`. Interactive Sandbox requires offline corpus/index/model rebuild (`data/benchmark/qasper_en_180_v1/`, `artifacts/chunking_dev_v1_1/`, `cache/indexes/`, `models/hf_cache/`).

## 3. Strictly Excluded from Public Release (Gitignored)
- `.env` (real API keys — **NEVER** share or commit).
- `artifacts/frozen_generation_phase7c_option_c/faculty_approval_option_c.json` (contains owner/faculty names & verbal approval record).
- `artifacts/human_validation*/`, `artifacts/supervised_human_audit*/` (private evaluator workbooks, raw comments, backups, independence audit files).
- `data/` (downloaded QASPER paper texts, processed corpus, `data/benchqa.db` SQLite database).
- `cache/` (embeddings, FAISS/BM25 indexes, retrieval JSONLs).
- `models/` (Hugging Face model weights).
- `.venv/`, `frontend/node_modules/`, `frontend/dist/`.
