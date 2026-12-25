# BenchQA — Implementation Plan

This plan decomposes BenchQA into controlled phases with explicit exit criteria and **mandatory user approval gates** between phases.

---

## Phase 0 — Foundation & Architecture (Current Phase)

**Goal:** Verify environment, check dependency & free-tier API compatibility, design repository architecture, write foundational specs/configs, and initialize Git — without downloading datasets/models, installing packages, or calling APIs.

**Deliverables:**
- [x] Environment verification (`.venv` Python 3.11.9, pip 26.3.1, Node 24.19.0, npm 11.17.0, Git 2.53.0)
- [x] Official documentation checks for `allenai/qasper` Parquet compatibility, `faiss-cpu` Windows wheels, Gemini API (`google-genai`), and Groq API free tier
- [x] Root documentation (`README.md`, `PROJECT_SPEC.md`, `IMPLEMENTATION_PLAN.md`, `ARCHITECTURE.md`, `AGENTS.md`)
- [x] Dependency manifests (`pyproject.toml`, `requirements.txt`)
- [x] Initial YAML configs (`configs/base.yaml`, `configs/benchmark.yaml`, `configs/experiments.yaml`, `configs/providers.yaml`)
- [x] `.env.example` and `.gitignore`
- [x] Modular package directory structure (`src/benchqa/*`, `docs/`, `frontend/`, `tests/`)
- [x] Git initialization

**Gate 0 → 1:** User approves Phase 0 report, confirms target corpus size (150–200), retrieval scope (within-paper vs. cross-paper), and approves installing CPU dependencies into `.venv`.

---

## Phase 1 — Corpus, Frozen Benchmark & Core Evaluation (Module 1)

**Goal:** Build the reproducible QASPER corpus, freeze the dev/eval benchmark, implement non-LLM evaluation metrics and baseline retrieval, and verify everything with automated tests.

**Planned Tasks:**
1. **Install verified CPU dependencies** into existing `.venv` (confirming CPU-only PyTorch wheel so no CUDA bloat is downloaded).
2. **Database & config loader:** Implement `src/benchqa/config.py` (strict YAML + `.env` loader) and SQLite schema initialization.
3. **Ingestion (`ingestion/`):** Load `allenai/qasper` from Hugging Face Parquet, record exact Hub revision SHA, normalize papers/sections/paragraphs/QA/evidence.
4. **Corpus (`corpus/`):** Deterministically filter & sample 150–200 English NLP papers with seed pinning; export corpus stats (paper count, section count, paragraph count, answer-type distribution).
5. **Benchmark (`benchmark/`):** Create `dev` and `frozen_eval` splits (paper-level split to prevent same-paper leakage between dev and eval), emit `benchmark_manifest.json` with SHA-256 checksums.
6. **Evaluation metrics (`evaluation/`):** Implement QASPER normalization, `Recall@K`, `MRR`, `Exact Match`, `token F1`, and paragraph/offset evidence matching — thoroughly unit tested against hand-computed reference cases.
7. **Leakage guard tests (`tests/`):** Assert strict separation between `QuestionInput`, `GoldReference`, and `JudgeInput`.
8. **Baseline smoke check (no LLM yet):** Run a small end-to-end check on `dev` with a single chunker + BM25 to verify retrieval trace persistence and metric outputs.

**Exit Criteria:**
- Reproducible frozen benchmark manifest verified across two clean builds (identical hashes).
- Unit tests pass for ingestion normalization, splits, evidence mapping, Recall@K, MRR, EM, F1, and anti-leakage checks.
- No paid APIs used; zero fabricated data.

**Gate 1 → 2:** User reviews corpus statistics, split sizes, answer-type breakdown, and approves connecting free-tier Gemini and Groq API keys for live smoke testing.

---

## Phase 2 — Controlled Retrieval Study & Faithfulness Validation (Module 2)

**Goal:** Implement chunkers, embeddings, retrievers, Gemini generator adapter, Groq faithfulness judge, and human validation workflow; execute controlled single-factor experiments on the frozen benchmark.

**Planned Tasks:**
1. **Chunking (`chunking/`):** Implement `fixed_size`, `semantic`, and `section_aware` chunkers with full paragraph/section provenance and matched-budget reporting.
2. **Embeddings (`embeddings/`):** Implement CPU `sentence-transformers` wrapper with L2 normalization, disk caching, and exact model revision logging. Download only approved lightweight CPU models (e.g., `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `thenlper/gte-small` or approved scientific model).
3. **Retrieval (`retrieval/`):** Implement BM25 (`rank-bm25`), dense (`faiss-cpu`), and hybrid (RRF / configurable alpha weighting) with index caching.
4. **Live API verification:** Verify active Gemini free-tier model ID & limits in AI Studio and Groq free-tier model ID & limits via `GET /openai/v1/models` before running any experiment.
5. **Generation (`generation/`):** Implement `google-genai` adapter with persistent SQLite caching, rate limiter, bounded retries, prompt versioning, and strict anti-leakage input type.
6. **Faithfulness judge (`evaluation/`):** Implement `groq` adapter with independent prompt, strict JSON schema validation, caching, and resumable queue.
7. **Pilot calibration on `dev`:** Run a small pilot (e.g., 20–30 dev questions) to verify latency, token consumption, JSON reliability, and free-tier daily quota feasibility.
8. **Human validation (`validation/`):** Export stratified sample for genuine human annotation, import completed labels, compute Cohen's $\kappa$, percent agreement, Spearman's $\rho$, binary F1, and confusion matrix.
9. **Controlled experiment matrix (`experiments/`):** Execute single-factor sweeps (one factor varied at a time) using resumable runner, budgeting calls across daily free-tier limits (especially Groq's ~100 RPD cap).

**Exit Criteria:**
- Genuine experimental records stored in SQLite for every planned axis (chunking, retrieval, embedding, Top-K).
- Human–LLM judge agreement computed from genuine user-supplied annotations.
- Retrieval-only metrics computed over the full frozen eval set; LLM generation & judge run on full frozen eval set or a clearly documented, fixed, stratified eval subset if free-tier daily caps constrain full execution (never mixed silently).

**Gate 2 → 3:** User reviews measured experiment tables, human–LLM agreement scores, and approves dashboard & release preparation.

---

## Phase 3 — Analysis, Dashboard & Public Release (Module 3)

**Goal:** Deliver automated statistical analysis, recommendations, interactive web dashboard, and public-release packaging.

**Planned Tasks:**
1. **Analysis (`analysis/`):** Ranking with bootstrap confidence intervals, 4-way retrieval-vs-answer gap analysis, error categorization, judge agreement summary, and evidence-based configuration recommendations.
2. **Backend API (`api/`):** FastAPI service exposing typed endpoints (`/api/health`, `/api/benchmark`, `/api/runs`, `/api/runs/{id}`, `/api/runs/{id}/traces`, `/api/analysis/gap`, `/api/validation/agreement`, `/api/recommendations`).
3. **Frontend (`frontend/`):** Scaffold React + Vite + Tailwind CSS + Recharts app in `frontend/`; build interactive views:
   - Overview & benchmark metadata
   - Controlled study leaderboard & factor comparison charts
   - Retrieval vs. Answer gap explorer (filterable trace inspection)
   - Human–LLM judge validation & confusion matrix
   - Evidence-based recommendations
4. **Release preparation:** Finalize CLI documentation, reproducibility guide, data/model attribution, `LICENSE`, clean-clone verification, and `docs/` guides.

**Exit Criteria:**
- All dashboard views render exclusively from live FastAPI + SQLite measured results (honest empty states when unpopulated).
- Full test suite passes; frontend builds cleanly (`npm run build`).
- Clean Git history with zero secrets, raw datasets, weights, or artifacts committed.

---

## Key Risks & Mitigations

| Risk | Severity | Mitigation |
| --- | --- | --- |
| **Groq Free Tier tight RPD (~100 RPD / ~8K TPM)** | High | Design persistent cache, resumable runner, compact grounded prompts, and confirm quota-feasible eval question budget in Phase 2 before running sweeps. |
| **Model deprecation / silent routing (Gemini / Groq)** | High | Pin exact model IDs in config, verify live via API before runs, record returned model version metadata, never silently fall back. |
| **PyTorch accidental CUDA download on Windows** | Medium | Install CPU-only PyTorch wheel (`--index-url https://download.pytorch.org/whl/cpu`) prior to `sentence-transformers` in Phase 1. |
| **QASPER legacy script error in `datasets` 3.x/4.x** | Medium | Explicitly load Parquet backend (`allenai/qasper` native Parquet / `refs/convert/parquet`) and avoid `trust_remote_code=True`. |
| **Evidence alignment mismatch across chunkers** | Medium | Enforce `paragraph_ids` + char-offset provenance on every chunk from day one; test alignment invariants in `tests/`. |
| **Data leakage (gold evidence or dev→eval overlap)** | High | Paper-level dev/eval split + typed boundary dataclasses (`QuestionInput` vs `GoldReference`) + automated leakage tests. |
| **Free-tier data privacy policy** | Low–Med | QASPER contains public arXiv NLP papers; never send private/unpublished manuscripts or secrets to free-tier APIs. |
