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

## Phase 1 — Corpus, Frozen Benchmark & Core Evaluation (Module 1 — Complete)

**Goal:** Build the reproducible QASPER corpus, freeze the dev/eval benchmark, implement non-LLM evaluation metrics and anti-leakage boundaries, and verify everything with automated tests.

**Completed Tasks:**
- [x] Committed Phase 0 baseline locally (`d1d8239`).
- [x] Grouped dependencies in `pyproject.toml` and `requirements.txt`; installed **only** Phase 1 core/dataset + dev/test packages into `.venv` (`pip check` clean). Heavy retrieval, LLM, analysis, and API groups deferred.
- [x] Inspected real `allenai/qasper` Parquet splits (`refs/convert/parquet` pinned at `06806e4608976fc2fac0a090ac425d5b2b29caf4`: train 888, validation 281, test 416).
- [x] Implemented `src/benchqa/config.py`, `src/benchqa/schemas.py`, `src/benchqa/db.py`, `src/benchqa/ingestion/qasper.py`, `src/benchqa/corpus/builder.py`, `src/benchqa/benchmark/builder.py`, `src/benchqa/evaluation/metrics.py`, and `src/benchqa/cli.py`.
- [x] Ran live ingestion smoke test (10 papers, 47 questions), then built deterministic 180-paper corpus (`seed=42`, 594 questions, 770 annotations) and frozen paper-level benchmark `qasper_en_180_v1` (36 dev / 144 eval papers) with SQLite persistence.
- [x] Verified SHA-256 hashes, split isolation, anti-leakage schemas, and 33 passing Pytest tests.
- [x] Documented evaluation protocol in `docs/evaluation_protocol.md` and CLI commands in `README.md`.

**Exit Criteria:**
- Reproducible frozen benchmark manifest verified (`06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`).
- 33/33 Pytest tests pass; `ruff check` passes cleanly.
- No heavy retrieval deps, no CUDA, no API keys requested, no external LLM calls made.

**Gate 1 → 2:** User reviews Phase 1 completion report, corpus stats, and approves Phase 2 plan (CPU PyTorch + retrieval deps, chunking, embeddings, retrieval, verified Gemini/Groq model selection & quotas, pilot calibration, and human validation).

---

## Phase 2 — Chunking Engine Implementation (Complete)

**Goal:** Implement and validate `fixed_size`, `section_aware`, and `semantic` chunking with full source-span provenance, deterministic IDs, persistent caching, and CPU/memory safety on `dev` papers only — without touching retrieval, LLMs, or the frozen `eval` split.

**Completed Tasks:**
- [x] Verified Phase 1 frozen benchmark integrity (`06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`) and committed Phase 1 locally (`eada2aa`).
- [x] Inspected hardware (`AMD64`, 8 logical cores, 15.24 GB total / 3.13 GB free RAM, 212.5 GB free disk) and model download size (`all-MiniLM-L6-v2` ~87.33 MB safetensors + tokenizer).
- [x] Installed CPU-only `torch 2.16.0+cpu` (`cuda_available: False`) followed by `sentence-transformers 5.7.0` (`pip check` clean).
- [x] Implemented `src/benchqa/chunking/` (`schemas.py`, `tokenizers.py`, `base.py`, `cache.py`, `fixed.py`, `section_aware.py`, `semantic.py`, `validation.py`, `stats.py`, `runner.py`) plus `configs/chunking.yaml` and CLI commands (`chunk`, `validate-chunks`, `chunk-stats`).
- [x] Added partial-paragraph evidence coverage extension metric (`compute_paragraph_evidence_coverage`) while keeping Phase 1 binary paragraph-ID metrics unchanged.
- [x] Verified 3-paper smoke test and all 36 `dev` papers across all 3 strategies (100% char/paragraph coverage, 0 validation errors/warnings, byte-identical cache replay SHA-256 hashes).
- [x] Verified all Pytest unit tests, `ruff check`, and unchanged frozen benchmark hashes.

**Gate 2 → 3:** User reviews Phase 2 chunking report and approves Phase 3 (CPU retrieval & embedding index layer: BM25, FAISS CPU dense, hybrid RRF, and coverage-aware evaluation).

---

## Phase 3 — Embeddings & Retrieval Engine (Complete — `dev` Only)

**Goal:** Fix Phase 2 chunking edge cases (`v1.1.0`), install CPU-only `faiss-cpu` and `rank-bm25`, implement token-safe cached CPU embeddings, sparse BM25, dense FAISS CPU, and hybrid RRF retrieval, and validate on all 36 `dev` papers (124 questions) without touching `frozen_eval` or calling external LLM APIs.

**Completed Tasks:**
- [x] Committed Phase 2 baseline locally (`059a357`).
- [x] Fixed `fixed_size` 256 vs. 257 overflow (`max=256`) and `semantic` sub-`min_tokens` trailing chunks (`min=32`, `1,225` chunks); bumped `chunking_version` to `1.1.0`, preserving `v1.0.0` manifests under `artifacts/chunking_dev/`.
- [x] Installed `faiss-cpu 1.16.1` and `rank-bm25 0.2.2` (`pip check` clean).
- [x] Implemented `src/benchqa/embeddings/` (`schemas.py`, `windowing.py`, `engine.py`) with token-safe sliding windows + token-weighted mean pooling (zero silent truncation) and `.npz` caching.
- [x] Implemented `src/benchqa/retrieval/` (`schemas.py`, `base.py`, `bm25.py`, `dense.py`, `hybrid.py`, `evaluator.py`) under strict `within_paper` scope and `QuestionInput` anti-leakage boundary.
- [x] Added CLI commands (`embed-chunks`, `build-indexes`, `retrieve`, `eval-retrieval`, `validate-indexes`, `retrieval-stats`) and `configs/retrieval.yaml`.
- [x] Evaluated full 36-paper `dev` matrix (3 chunkers × 3 retrievers × K ∈ {3,5,8,10}) using real `all-MiniLM-L6-v2` embeddings; verified cache replay, FAISS/NumPy equivalence, index integrity, and unchanged frozen benchmark hashes.

**Gate 3 → 4:** User reviews Phase 3 dev retrieval report and approves Phase 4 (multiple embedding-model comparisons on `dev` / approved scope before any `frozen_eval` runs or LLM integration).

---

## Phase 4 — Multiple Embedding-Model Comparison (Complete — `dev` Only)

**Goal:** Compare three verified, lightweight CPU-only open-source embedding models (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `thenlper/gte-small`) on identical `fixed_size` `v1.1.0` chunks across all 36 `dev` papers (124 questions) with paper-level paired bootstrap confidence intervals — without touching `frozen_eval` or calling external LLM APIs.

**Completed Tasks:**
- [x] Committed Phase 3 baseline locally (`7ad889c`).
- [x] Verified live Hub revision SHAs, licenses, architectures, native pooling, query instructions, and safetensors download sizes (`bge-small`: `128.18 MB`, `gte-small`: `64.56 MB`, total `192.74 MB <= 400 MB`).
- [x] Extended `src/benchqa/embeddings/` with `EmbeddingModelProfile`, model-isolated caching, explicit `unload()`, `trust_remote_code=False`, lossless CPU `float32` upcasting, and `comparison.py` (paper-level paired bootstrap).
- [x] Added CLI commands (`list-models`, `inspect-model`, `download-model`, `compare-embeddings`) and `configs/embedding_models.yaml`.
- [x] Downloaded models one at a time, smoke-tested both new models, and ran controlled 36-paper `dev` comparison.
- [x] Verified unit tests, `ruff check`, cache replay, and unchanged frozen benchmark hashes.

**Gate 4 → 5:** User reviews Phase 4 embedding comparison report and approves Phase 5 (live Gemini API verification & answer-generation pilot on `dev`).

---

## Phase 5 — Genuine Gemini API Answer Generation Pilot (Complete — `dev` Only)

**Goal:** Integrate the official `google-genai` SDK with strict anti-leakage `GenerationInput`, versioned injection-hardened prompts, structured JSON validation, SQLite generation caching, persistent RPM/TPM/RPD rate limiting, and evaluate a stratified 24-question `dev` pilot without touching `frozen_eval` or calling Groq.

**Completed Tasks:**
- [x] Committed Phase 4 baseline locally (`d73ccd5`; caught and removed an accidentally placed key in `.env.example` prior to commit).
- [x] Installed `google-genai 1.75.0` and `tenacity 9.1.4` (`pip check` clean).
- [x] Verified live model availability via `client.models.list()` (`gemini-3.5-flash-lite`, 1M input / 64K output, `thinking_level=MINIMAL`).
- [x] Implemented `src/benchqa/generation/` (`redaction.py`, `schemas.py`, `prompts.py`, `context.py`, `validation.py`, `cache.py`, `rate_limiter.py`, `provider.py`, `pilot.py`).
- [x] Added CLI commands (`check-gemini`, `inspect-generation`, `estimate-pilot`, `run-pilot`, `api-usage`) and `configs/providers.yaml`.
- [x] Ran budget estimate, single-request smoke check, full 24-question `dev` pilot, cache replay, unit tests, `ruff check`, and frozen benchmark verification.

**Gate 5 → 6:** User reviews Phase 5 pilot report and approves Phase 6 (independent Groq faithfulness evaluation & genuine human validation protocol).

---

## Phase 6 — Independent Groq Faithfulness Judge & Human Validation (Implementation Complete; Human Labels Pending)

**Goal:** Implement an independent Groq faithfulness judge (`openai/gpt-oss-120b`), correct Phase 5 reporting inconsistencies in a versioned v1.1 report without modifying original artifacts, evaluate the exact 24 cached Phase 5 `dev` answers, and provide a strictly blind human-annotation export/import and agreement pipeline — without touching `frozen_eval` or regenerating Gemini answers.

**Completed Tasks:**
- [x] Security & baseline verification (`.env` gitignored, `.env.example` empty placeholders, Phase 5 committed locally as `8b62f25`, frozen benchmark hash verified).
- [x] Corrected Phase 5 reporting inconsistencies in `src/benchqa/generation/{schemas,provider,pilot}.py` and produced versioned report `artifacts/generation_pilot_dev_v1_1_report/` (0 Gemini calls; original `artifacts/generation_pilot_dev/` preserved untouched).
- [x] Verified live Groq models via `client.models.list()` (`openai/gpt-oss-120b` active, 131K context; `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` not available on account).
- [x] Installed official `groq 1.7.0` SDK (`pip check` clean).
- [x] Implemented `src/benchqa/evaluation/{judge_schemas,judge_prompts,judge_cache,judge_provider,judge_runner}.py` with strict `JudgeInput` (`extra="forbid"`), separate SQLite `judge_cache`, RPM/TPM/RPD/TPD pacing (`3 RPM`, `7,000 TPM`, `30 RPD`), and post-hoc exploratory retrieval-to-faithfulness join.
- [x] Implemented `src/benchqa/validation/{schemas,worksheet,importer,agreement}.py`, exported blind 24-item worksheets (`artifacts/human_validation/blind_worksheet.{csv,json}`), and authored `docs/annotation_guidelines.md`.
- [x] Authored development-only generation-quality improvement plan (`docs/generation_improvement_plan.md`).
- [ ] **Pending user input:** Genuine independent human annotations (at least 2 annotators recommended) imported and evaluated via `import-annotations` and `compute-agreement`.

**Gate 6 → 7:** User completes genuine human annotation on `blind_worksheet.csv`/`.json`, reviews human–human and human–judge agreement metrics, and approves Phase 7 controlled experiments (`dev` tuning followed by locked `frozen_eval` protocol).

---

## Phase 6.1 — Controlled G1 Concise-Formatting Experiment (Complete — `dev` Only)

**Goal:** Test single-factor prompt formatting (`qa_grounded_v1` → `qa_concise_v2`) on the exact 24 original `dev` pilot questions with identical supplied contexts, unchanged abstention rule, and independent Groq faithfulness judging.

**Completed Tasks:**
- [x] Security check & local Phase 6 baseline commit (`f794924`).
- [x] Audited G0 EM/F1 metrics on genuine cached answers and added supplementary normalized `yes_no` metric separately.
- [x] Added `qa_concise_v2` (`5c272d618f02e9edcbfcafbab76eaa35a24652cb4d6f165f3cdd5287754cc266`) changing ONLY Rule 2 formatting instructions (`qa_grounded_v1` preserved verbatim).
- [x] Verified `24/24` byte-identical `context_content_hash` and chunk IDs across G0 and G1.
- [x] Executed live Gemini G1 (`26/30` additional attempts incl. 1 smoke, `24/24` success) and unchanged Groq judge (`15/30` additional attempts, `9` cache hits, `24/24` success).
- [x] Computed paired bootstrap comparison (`artifacts/g1_comparison_dev/`) and preserved original Phase 5/6 artifacts and blind human worksheets untouched.
- [ ] **Pending user input:** Genuine human annotations remain pending.

---

## Phase 6.2 — Controlled Top-K Retrieval-to-Answer Experiment (G3 — Complete, `dev` Only)

**Goal:** Test single-factor Top-K (`K=5` vs. `K=8` vs. `K=10`) with locked `qa_grounded_v1` prompt, `max_input_context_tokens=4096`, `drop_tail_chunks`, and exact `cache_key` isolation.

**Completed Tasks:**
- [x] Committed Phase 6.1 locally (`1e642e5`), verified rotated `GEMINI_API_KEY`, added citation-completeness and live-vs-historical token accounting.
- [x] Retrieval-only preflight (`artifacts/g3_topk_preflight/`): `g0_k5_exact_reproduction=true`, `prefix_ordering_valid=true`, `0` packing exclusions across K5/K8/K10, `1` identical context reused between K8 and K10.
- [x] Exported separate blind G1 challenge worksheet (`artifacts/human_validation_g1_challenge/`, `HVG1_...`).
- [x] Executed live G3-K8 generation (`24/24`, `26/60` attempts incl. smoke) + Groq judging (`24/24`, `25/60` attempts, `14/24 = 58.33%` supported, `0` unsupported) + replay verification (`0` live calls/tokens).
- [x] Executed live G3-K10 generation (`24/24`, `25` live attempts reusing `1` K8 hit → `51/60` cumulative Gemini attempts) + replay verification.
- [x] Executed live G3-K10 Groq judging after `00:00 UTC` reset (`24/24`, `23` new live attempts + `1` reused K8 hit → `48/60` cumulative Phase 6.2 Groq attempts; caught `2` judge abstention-labeling slips via validator) + replay verification (`0` live calls/tokens).
- [x] Finalized 3-way comparison (`K8 vs K5`, `K10 vs K5`, `K10 vs K8`) and newly-retrieved-evidence gap analysis (`artifacts/g3_comparison_final_dev/`).
- [ ] **Pending user input:** Genuine human annotations remain pending on both G0 (`HV_...`) and G1 challenge (`HVG1_...`) blind worksheets.

---

## Phase 6.3 — Evaluation Reliability & Final Protocol Preparation (Complete — Strictly Offline)

**Goal:** Audit the 2 G3-K10 judge abstention-consistency slips, strengthen judge response validation (`v1.1.0`), prepare `faithfulness_judge_v2` candidate (without running it), and finalize the Phase 7 controlled retrieval & free-tier generation protocol/budgets — with zero live API calls and zero `frozen_eval` execution.

**Completed Tasks:**
- [x] Committed Phase 6.2 locally (`460d0c2`); verified caches (`95` gen / `86` judge), worksheets, and benchmark hash.
- [x] Audited `71e4ba4e` and `73e83c54` (`artifacts/judge_reliability_audit_v1_1/audit_summary.json`, `docs/judge_reliability_audit.md`).
- [x] Strengthened `validate_judge_response` (`validation_version="1.1.0"`, `is_semantically_valid`, `evaluation_state`, backward-compatible defaults) and added `build_validated_judge_audit`.
- [x] Added candidate prompt `faithfulness_judge_v2` (`0ae4ff7b...`, NOT executed; `v1` preserved verbatim).
- [x] Authored `docs/final_experiment_protocol.md` (`7` unique index configs / `10` deduplicated study rows + matched token-budget comparison) and `docs/final_experiment_budget.md` (Minimum/Balanced/Expanded free-tier plans).
- [x] Added `tests/test_phase63_reliability.py`, passed `ruff check` and standalone `pytest -v`.
- [ ] **Pending user input:** Genuine human annotations remain pending before locking Phase 7.

---

## Phase 7A — Final Frozen Retrieval Benchmark (Complete — CPU-Only, `$0.00`)

**Completed Tasks:**
- [x] Verified `04f1001`, benchmark hash (`06da352d...`), and pre-registered 96-Q subset hash (`2f70800f...`); saved `protocol_snapshot.json`.
- [x] Chunked all `144` `frozen_eval` papers (`fixed_size`: `3,352`, `section_aware`: `4,224`, `semantic`: `4,896`; `100%` char/paragraph coverage, `0` errors/warnings).
- [x] Sequentially embedded & indexed all `7` unique configs on CPU (`2` threads, batch `16`, peak RSS `479.98 MB`, `63.71 MB` cache disk, `0` live LLM calls).
- [x] Exported `primary_10_comparison.{csv,json}`, `extended_28_comparison.{csv,json}`, `matched_token_budget.{csv,json}`, `bootstrap_comparisons.json`, `answer_type_breakdowns_k8.json`, and full `470`-Q JSONLs under `artifacts/frozen_retrieval_phase7a/`.
- [x] Key findings (`n=400`, `144` papers): `fixed_size` significantly outperformed `section_aware` (`-0.1597` R@8) and `semantic` (`-0.1061` R@8); `Hybrid RRF` led R@8 (`0.8512`, `+0.0133` vs. `Dense` CI `[-0.0184, +0.0446]`); `BM25` trailed significantly (`-0.0601` R@8, `-0.1243` MRR@8); `BGE-small` matched `MiniLM` (`-0.0045` R@8); `GTE-small` trailed MRR@8 (`-0.0522`, CI `[-0.0900, -0.0177]`).
- [ ] **Pending:** Human validation & explicit approval before Phase 7B/7C live generation/judging.

---

## Phase 7A.1 — Matched-Token-Budget Correction & Deep Frozen Index Audit (Complete — Post-Execution Amendment, Offline)

**Completed Tasks:**
- [x] Committed Phase 7A locally (`0d3d3af`); preserved all original Phase 7A outputs, caches, and blind worksheets untouched.
- [x] Removed `top_10` truncation from matched-context-token-budget comparison using full within-paper exact FAISS rankings (`470/470` × `3` strategies reproduced original `top_10` prefix with `0` mismatches).
- [x] **Major finding (post-execution amendment):** Under equal token budgets (`1024`/`2048`/`3072`), **`semantic` led paragraph Recall** (`0.6539`/`0.8491`/`0.9537`) and **`section_aware` led char-weighted coverage** (`0.5768`/`0.7917`/`0.9059`), overturning the chunk-size-confounded fixed-`K=8` ordering.
- [x] Deep-validated all `720` FAISS + `144` BM25 frozen eval indexes (`error_count: 0`, `3.0s`) via `benchqa validate-indexes --eval-deep`.
- [x] Verified cache replay byte-identical SHA-256 hashes, Ruff lint, standalone `pytest -v`, and unchanged `google_genai=103` / `groq=87`.

---

## Phase 7B.5 — Judge Refinement & Research Recovery Planning (Complete — Offline, `$0.00`)

- [x] Committed Phase 7B.4 documentation locally (`c8d6a7b`); preserved all prior validation artifacts and original evaluator submissions untouched.
- [x] Inspected exact judge rationales for all `9` Phase 7B.4 flagged items (confirmed completeness confusion, abstention semantic slips, terse Yes/No nuance, and 2 items where judge cited verifiable text contradicting unverified human comments).
- [x] Added offline candidate **`faithfulness_judge_v3`** (`faithfulness_rubric_v2`) in `src/benchqa/evaluation/judge_prompts.py` while preserving `v1` (`a74d8435…`) and `v2` (`0ae4ff7b…`) byte-for-byte unchanged, plus regression tests in `tests/test_phase63_reliability.py`.
- [x] Checked disjoint unused `dev` pool (`76` Qs / `28` papers: `65` extractive, `7` yes/no, `3` abstractive, `1` unanswerable).
- [x] Authored `docs/faculty_review_brief.md` comparing **Options A, B, and C** with API/day budgets and faculty decision items.
- [ ] **Awaiting faculty & project-owner decision:** Choose Option A, B, or C before running any live pilot or Phase 7C.

---

## Phase 7B.4 — Supervised Human Audit Analysis (Complete — Outcome: `D. INCONCLUSIVE`, Commit `c8d6a7b`, `$0.00`)

- [x] Backed up and strictly validated both completed 24-item workbooks (`48/48` schema-valid, `0` errors/warnings, byte-identical protected fields).
- [x] Flagged **`PROVENANCE_ANOMALY_FLAGGED`**: `24/24` byte-identical comments, `2/2` identical `unsupported_claims`, and `supervisor_initials = "N/A"` despite `7/7 YES` declarations.
- [x] Computed corrected HH & HJ agreement (`artifacts/supervised_human_audit_results_v1/`, `docs/supervised_human_audit_findings.md`), excluding the `2` audited abstention slips: HJ subst. exact **`0.6250`** (CI `[0.3750, 0.8667]`), binary exact **`0.6875`** (Reject `< 0.70`), binary κ **`0.3103`** (Reject `< 0.40`), Macro F1 **`0.3942`**, LWK **`0.3191`**, QWK **`0.3962`**, abstention exact **`0.8333`**.
- [x] Decision: **`D. INCONCLUSIVE`** (provenance blocked; even at face value triggers Reject thresholds due to judge over-strictness on terse Yes/No and `partially_supported` items). Faculty review `pending`; Phase 7C NOT auto-authorized.

---

## Phase 10.2 — Controlled Dependency Security Remediation (Complete — Merged to `main` as `6e9b329`, `$0.00`)

- [x] Created isolated local maintenance branch `chore/phase10-2-security-remediation` from `e160a68` (not yet merged into `main`, no remote push).
- [x] Remediated all `10` baseline npm advisories (`0` remaining across both `npm audit` and `npm audit --omit=dev`): upgraded `vitest 2.1.9 → 4.1.12`, `jsdom 25.0.1 → 31.3.0`, and `react-router-dom 6.30.6 → 7.18.8` (declarative mode only, zero `--force`, zero overrides).
- [x] Fixed inline Markdown code-inside-italic rendering in `frontend/src/utils/safeMarkdown.tsx` without modifying preserved Phase 8A report artifacts.
- [x] Documented full advisory analysis and before/after hashes in `docs/dependency_security_review.md`.
- [ ] **Awaiting approval:** Review Phase 10.2 completion report before merging into `main`.

---

## Phase 10 — Professional React Research Dashboard (Complete — Localhost-Only, `$0.00`, Commit `e160a68`)

- [x] Corrected Phase 9 dense retrieval latency attribution (`queue_wait`, `model_load`, `query_embedding`, `index_load`, `search`, `end_to_end`), regenerated `openapi_v0_9_0.json`, added timing regression test (`114/114` pytest passed), and committed Phase 9 locally (`cfa698e`).
- [x] Built modular React + Vite + TypeScript + Tailwind CSS + Recharts + React Router + Lucide dashboard under `frontend/` with strict typing, zero hardcoded metrics, safe pure-React Markdown & `<img>` SVG rendering, and responsive navy sidebar layout.
- [x] Implemented all 7 core research pages + Charts & Findings viewer (`/`, `/retrieval`, `/chunking`, `/embeddings`, `/validation`, `/experiments`, `/sandbox`, `/reports`), connected to live FastAPI endpoints with honest `Pending`, `Undefined`, and `INCONCLUSIVE` states.
- [x] Authored `docs/frontend_guide.md` and `scripts/start_benchqa.ps1` launcher; updated `README.md`, `ARCHITECTURE.md`, and `docs/api_reference.md`.
- [ ] **Awaiting approval:** Review Phase 10 completion report before committing Phase 10 locally or authorizing Phase 7C.

---

## Phase 9 — FastAPI Backend (Complete — Localhost-Only, Read-Only, `$0.00`, Commit `cfa698e`)

- [x] Committed Phase 8A baseline locally (`c8e680a`).
- [x] Installed minimal dependencies (`fastapi 0.168.5`, `uvicorn 0.58.0`, `starlette 1.11.2`; `pip check` clean; zero upgrades to ML packages).
- [x] Implemented `src/benchqa/api/` (`config.py`, `errors.py`, `schemas.py`, `dependencies.py`, `app.py`, `services/{db,artifacts,retrieval_demo}.py`, `routers/{health,benchmark,retrieval,validation,charts,demo}.py`) — `17` endpoints, strict CORS, read-only SQLite, allowlisted SVG charts, lazy CPU-only `dev`-only retrieval demo, and gated `/api/demo/qa` (`503 live_generation_disabled`).
- [x] Exported OpenAPI spec (`artifacts/phase9_api/openapi_v0_9_0.json`), authored `docs/api_reference.md`, and verified live localhost smoke test.
- [ ] **Awaiting approval:** Review Phase 9 before starting Phase 10 (React Dashboard) or Phase 7C.

---

## Phase 8A — Offline Research Analysis & Results Processing (Complete — `$0.00`)

- [x] Committed Phase 7B–7B.3 baseline locally (`61a8a26`).
- [x] Implemented `src/benchqa/analysis/{loader,charts,pipeline}.py` + CLI `benchqa run-analysis` (`0.24s`, peak RSS `133.45 MB`, `25` SHA-256-verified source artifacts, strict `dev`/`eval` separation, zero hardcoded scores).
- [x] Generated `artifacts/phase8a_research_analysis/`: `7` CSV tables, `3` JSON summaries, **`12` publication-quality native SVG charts** (zero new dependencies), versioned `benchqa_dashboard_v1.json` (explicit `null`/`pending` for Phase 7C), `phase8a_research_findings.md`, and `analysis_manifest.json`.
- [ ] **Awaiting approval:** Review Phase 8A, then authorize Phase 9 (FastAPI) / Phase 10 (React Dashboard) and/or Phase 7C.

---

## Phase 7B.3 — `K=8` Human Validation & Judge Acceptance (Complete — Recommendation: `INCONCLUSIVE`)

- [x] **Artifacts (`artifacts/human_validation_k8_results_v1/`, kept separate from prior `K=5` `v1`/`v2`/`v3`):** Validated & strictly imported both shuffled workbooks (`48/48`, `0` errors, `0` leaks, sheet protection intact).
- [x] **Provenance anomaly & class collapse:** `annotator_01_filled.xlsx` and `annotator_02_filled.xlsx` had **`24/24` exact comment matches** (`sim=1.0000`) and single-class human labels (`16/16` `supported`, `8/8` `abstention_appropriate=True`), leaving HH κ undefined, HJ κ=`0.0`, Macro F1 restricted to `1` class (`0.9333`), and unsupported recall untestable.
- [x] **HJ agreement (`n=16` subst., `n=8` abst.):** Substantive exact **`0.8750`** (`14/16`), abstention exact **`0.7500`** (`6/8`). Raw evidence checks confirmed `faithfulness_judge_v1` caught real facts on **3 of 4 disagreements** (`HVK8_4DD5DFF55D`, `HVK8_746A4C3BDC`, `HVK8_F2C90E34A0`).
- [x] **Pre-registered policy outcome:** **`D. INCONCLUSIVE`** (faculty mentor review remains `pending`; Phase 7C NOT automatically authorized; zero live API calls, `$0.00`).

---

## Phase 7B.1 — Fresh `K=8` Judge Validation Readiness (Offline Prep Complete — Awaiting Approval)

- [x] Finalized documentation status: Phase 6 technical implementation complete; Phase 7B offline & statistical review complete; human-validation limitations disclosed; `faithfulness_judge_v1` retained provisionally (official gate NOT unconditionally passed).
- [x] Constructed deterministic fresh **`24`-Q / `24`-paper** `dev` `K=8` sample manifest (`artifacts/phase7b1_k8_val_plan/dev_k8_24_fresh_manifest.json`, SHA-256 `46856952bdb3f7ae2f385000a9340c02ccd467e4a3637bd2dc00372d7f8ef80c`; `extractive: 9`, `abstractive: 6`, `yes_no: 6`, `unanswerable: 3`; `18` disjoint papers; `0` overlap with old pilot or `frozen_eval`; `24/24` FAISS indexes ready on disk; `0/24` gen/judge cache hits).
- [x] Authored protected XLSX workflow spec, pre-registered statistical evaluation & judge acceptance policy, account quota verification instructions, and updated Phase 7C budget (`docs/phase7b1_k8_validation_protocol.md`).
- [x] **Phase 7B.2 pilot executed (`artifacts/phase7b2_k8_dev_pilot/`):** `24/24` Gemini `K=8` generations (`25/30` live attempts, `66,053` tok, `$0.00`), `24/24` semantically valid Groq `K=8` judgments (`24/30` live attempts, `75,695` tok, `$0.00`), and two protected blind XLSX workbooks exported (`artifacts/human_validation_k8_dev/annotator_{01,02}.xlsx`, zero judge/gold leaks).
- [ ] **Awaiting independent evaluators:** Complete both `K=8` blind XLSX workbooks (never share judge outputs!) before running strict XLSX-to-CSV import, agreement analysis, and deciding on Phase 7C.

---

## Phase 7B — Human Validation & Final Judge Readiness (`v3` Final Review Complete; Provenance Anomaly Disclosed)

**`v3` Final Review (`artifacts/human_validation_results_v3/`, [docs/human_validation_findings.md](docs/human_validation_findings.md); `v1` & `v2` preserved untouched):**
- [x] Recorded project owner's self-reported independence declarations separately from observed identical `annotator_01`/`annotator_02` records (`24/24` exact comment matches in G0 & G1) and drafted 7-item provenance confirmation checklist.
- [x] Fixed `src/benchqa/validation/agreement.py` (+ regression tests): single-observed-class `cohens_kappa` returns `defined=False` even with explicit `labels=`; zero-TP reference-supported classes get `F1 = 0.0` (never dropped from `macro_f1`).
- [x] Recalculated `v3` metrics (no label changes): G0 Macro F1 `0.9524 → 0.4762` (`2` classes), G1 Macro F1 `0.5952 → 0.3968` (`3` classes); `faithfulness_judge_v1` retained provisionally with explicit limitations (not unqualifiedly approved; judge `v2` NOT executed).
- [ ] **Remaining blockers:** Resolve provenance checklist (or commit to fresh `K=8` independent human validation audit), verify live free-tier quotas, and approve Phase 7C execution.

---

## Phase 7C-C (Option C) & Phase 8B — Objective Evaluation & Final Analysis (COMPLETE; `$0.00`)

**Prospective Methodological Amendment ([docs/phase7c_option_c_protocol.md](docs/phase7c_option_c_protocol.md)):**
- [x] **Stage 1 (`058d564`, `f9ce4dd`, `cd0fc41`):** Offline preparation, fail-closed dual authorization gate, cumulative 332-attempt budget with pre-invoke `in_flight` reservation, rolling 24h quota guard, and checkpoint tail-preservation fix.
- [x] **Stage 2 (COMPLETE):** Owner-reported verbal approval (`Ms. Nikita Nikita`, `2026-12-26`, recorded by `Chandan N`; no written evidence supplied). Executed **`288/288`** frozen jobs (`C1_bm25_k8`, `C2_dense_minilm_k8`, `C3_hybrid_rrf_k8` × `96` Qs) on `gemini-3.5-flash-lite` (`311/332` attempts, `23` transient retries, `801,500` successful tokens, `0` Groq calls, `0` judge calls, `$0.00` estimated). Faithfulness remains **`NOT_EVALUATED` (`null`)**.
- [x] **Phase 8B (COMPLETE, `$0.00`):** Implemented `src/benchqa/analysis/phase8b.py` + `benchqa run-phase8b`; produced objective metric audit (incl. Yes/No verbosity vs EM), citation denominator audit, 4-tier retrieval-answer gap audit + correlations, exploratory paired bootstrap CIs, multi-objective Pareto frontier, `15` deterministic vector SVG charts, `benchqa_dashboard_v2.json` (preserving `v1`), `final_research_findings.md`, and `research_limitations.md` under `artifacts/phase8b_final_research_analysis/`.
- [x] **Phase 10.3 (`9f78fc8`, COMPLETE, `$0.00`):** Integrated `benchqa_dashboard_v2.json` (`schema_version: "2.0.0"`), `15` Phase 8B + `12` Phase 8A allowlisted SVGs, `final_research_findings.md`, and `research_limitations.md` into FastAPI (`v0.10.3`, `19` paths) and React dashboard pages (`Overview`, `Retrieval`, `Validation`, `Experiments`, `Reports`; `Sandbox` preserved dev-only with live generation disabled). See [docs/phase10_3_dashboard_integration.md](docs/phase10_3_dashboard_integration.md).
- [x] **Phase 10.4 (`14ba4b1`, COMPLETE, `$0.00`):** Real-browser Chrome visual acceptance across all `8` routes at `1440×900`, `768×1024`, and `390×844` (`27` genuine screenshots + SHA-256 manifest, `0` console/network/CORS errors); fixed stale global header pill (`Phase 7C-C: Completed`), stale `/embeddings` footnote, `<ol>` rendering in `SafeMarkdown`, and explicit lazy SVG dimensions. See [docs/phase10_4_visual_acceptance.md](docs/phase10_4_visual_acceptance.md).
- [x] **Phase 11 (Local Release Preparation COMPLETE, `$0.00`):** Finalized `README.md`, verified git history/tracked files secret scan (`0` real credentials; `1` fake test fixture in `tests/test_generation.py:101`), wrote `docs/reproducibility_guide.md`, `docs/licensing_review.md`, `docs/release_artifact_inventory.md`, and `docs/demo_and_release_checklist.md`, verified isolated local clean clone, and re-verified hashes/SQLite totals (`407 / 110 / 439 / 111`).
- [ ] **Owner Decisions Pending (Before Public Release):** Choose project license (**MIT** vs **Apache-2.0**) to add `LICENSE`, and authorize any remote Git push or public publication (none performed).

---

## Phase 7B/7C — Human Validation, Judge Calibration & Frozen Generation/Judging (Historical Plan)

**Planned Tasks:**
1. **Retrieval dependencies (CPU-only):** Install `faiss-cpu` and `rank-bm25` (`pip install -e ".[retrieval]"`).
2. **Embeddings (`embeddings/`):** Full-chunk CPU embedding builder with disk caching and model revision pinning.
3. **Retrieval (`retrieval/`):** Implement BM25 (`rank-bm25`), dense (`faiss-cpu`), and hybrid (RRF / weighted) retrievers under `within_paper` scope.
4. **Live API verification:** Verify active Gemini free-tier model ID & limits in AI Studio and Groq free-tier model ID & limits via `GET /openai/v1/models` before running any experiment.
5. **Generation (`generation/`):** Implement `google-genai` adapter with persistent SQLite caching, rate limiter, bounded retries, prompt versioning, and strict anti-leakage input type.
6. **Faithfulness judge (`evaluation/`):** Implement `groq` adapter with independent prompt, strict JSON schema validation, caching, and resumable queue.
7. **Pilot calibration on `dev`:** Run a small pilot (e.g., 20–30 dev questions) to verify latency, token consumption, JSON reliability, and free-tier daily quota feasibility.
8. **Human validation (`validation/`):** Export stratified sample for genuine human annotation, import completed labels, compute Cohen's $\kappa$, percent agreement, Spearman's $\rho$, binary F1, and confusion matrix.
9. **Controlled experiment matrix (`experiments/`):** Execute single-factor sweeps (one factor varied at a time) using resumable runner, budgeting calls across daily free-tier limits.

**Exit Criteria:**
- Genuine experimental records stored in SQLite for every planned axis (chunking, retrieval, embedding, Top-K).
- Human–LLM judge agreement computed from genuine user-supplied annotations.
- Retrieval-only metrics computed over the full frozen eval set; LLM generation & judge run on full frozen eval set or a clearly documented, fixed, stratified eval subset if free-tier daily caps constrain full execution (never mixed silently).

**Gate 3 → 4:** User reviews measured experiment tables, human–LLM agreement scores, and approves dashboard & release preparation.

---

## Phase 4 — Analysis, Dashboard & Public Release (Module 3 — Planned)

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
