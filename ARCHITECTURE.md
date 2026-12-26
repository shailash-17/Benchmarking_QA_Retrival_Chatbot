# BenchQA — Architecture

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Sources["External Sources (Read-Only / Cached)"]
        HF["Hugging Face Hub: allenai/qasper (Parquet)"]
        GEM["Google Gemini API (Generator, Free Tier)"]
        GRQ["Groq API (Faithfulness Judge, Free Tier)"]
    end

    subgraph Offline["Offline Research Pipeline (Python 3.11 CPU)"]
        ING["ingestion: Load & Normalize QASPER"]
        CRP["corpus: Filter 150-200 EN NLP Papers"]
        BMK["benchmark: Dev vs Frozen Eval Split + Manifest"]
        CHK["chunking: Fixed / Semantic / Section-Aware"]
        EMB["embeddings: Sentence Transformers CPU + Cache"]
        RET["retrieval: BM25 / FAISS CPU / Hybrid RRF"]
        GEN["generation: Prompt Builder + Gemini Adapter"]
        EVL["evaluation: Recall@K, MRR, EM, F1, Judge"]
        VAL["validation: Human Annotation & Agreement"]
        EXP["experiments: Single-Factor Runner + Resumability"]
        ANA["analysis: Ranking, Gap Analysis, Recommendations"]
    end

    subgraph Store["Local Persistent Storage (Gitignored)"]
        DATA["data/ (raw Parquet, processed corpus, frozen manifest)"]
        CACHE["cache/ (embeddings, FAISS indexes, API response cache)"]
        DB[("SQLite: benchqa.db (runs, traces, metrics, cache, annotations)")]
    end

    subgraph App["Serving & UI (Module 3)"]
        API["api: FastAPI (Read-Only + Job Status)"]
        UI["frontend: React + Vite + Tailwind + Recharts"]
    end

    HF --> ING --> CRP --> BMK --> DATA
    BMK --> EXP
    EXP --> CHK --> EMB --> CACHE
    CHK --> RET
    EMB --> RET
    RET --> GEN --> GEM
    GEN --> EVL --> GRQ
    EVL --> DB
    VAL --> DB
    DB --> ANA --> DB
    DB --> API --> UI
```

## 2. Component Responsibilities

| Component | Path | Responsibility | Key Boundaries |
| --- | --- | --- | --- |
| Configuration | `configs/*.yaml` | Declarative YAML configs for paths, benchmark parameters, study matrix, and LLM providers/quotas. | No secrets stored in YAML; API keys loaded from `.env`. |
| Dataset Ingestion | `src/benchqa/ingestion/` | Load `allenai/qasper` Parquet splits, pin Hub revision SHA, normalize raw records into typed Pydantic/dataclass models. | Never modifies source files; outputs immutable snapshots. |
| Corpus Management | `src/benchqa/corpus/` | Select 150–200 English NLP papers deterministically; preserve title, abstract, ordered sections, paragraphs, and stable IDs. | Stores canonical text independent of any chunking strategy. |
| Benchmark Construction | `src/benchqa/benchmark/` | Partition into `dev` and `frozen_eval` sets, extract question/answer/gold-evidence tables, compute SHA-256 manifest. | **Strict boundary:** separates public runtime inputs from gold evaluation labels. |
| Chunking | `src/benchqa/chunking/` | Implement `fixed_size`, `semantic`, and `section_aware` chunkers behind a common `Chunker` interface. | Every chunk preserves `paper_id`, `section_path`, `paragraph_ids`, and char offsets for evidence matching. |
| Embeddings | `src/benchqa/embeddings/` | Compute CPU embeddings with `sentence-transformers`; persist L2-normalized arrays keyed by `(model_id, model_rev, chunk_set_hash)`. | CPU-only (`device="cpu"`); zero silent model fallback. |
| Retrieval | `src/benchqa/retrieval/` | Sparse (`rank-bm25`), dense (`faiss-cpu` `IndexFlatIP`), and hybrid (RRF / weighted score fusion) behind a common `Retriever` interface. | Receives **only** `question` + corpus chunks; never sees gold evidence or reference answers. |
| Answer Generation | `src/benchqa/generation/` | Build grounded QA prompts and invoke Google Gemini via `google-genai` SDK with pacing, retries, and SQLite cache. | Receives **only** `question` + top-$K$ retrieved chunks; never sees gold labels. |
| Evaluation | `src/benchqa/evaluation/` | Compute Recall@K, MRR, EM, token F1; run independent Groq faithfulness judge via `groq` SDK with strict JSON parsing. | Judge receives `(question, retrieved_context, generated_answer)` only — never reference answers. |
| Human Validation | `src/benchqa/validation/` | Sample predictions across strata, export/import genuine human annotation CSV/JSON, compute agreement statistics. | Human annotations are append-only, attributed, and never auto-generated. |
| Controlled Experiments | `src/benchqa/experiments/` | Execute single-factor sweeps, validate invariants (fixed corpus/questions/generator), enforce resumability and quota budgets. | Aborts on silent config drift or unexpected model substitution. |
| Results Analysis | `src/benchqa/analysis/` | Offline research analysis pipeline (Phase 8A): SHA-256-verified artifact loading, CSV/JSON tables, 12 pure-Python native SVG charts, and `benchqa_dashboard_v1.json` export. | Purely derived from measured persisted artifacts; zero synthetic fallbacks; explicit `null`/`pending` states for unrun Phase 7C. |
| Backend API | `src/benchqa/api/` | Modular FastAPI REST service (Phase 9) exposing read-only benchmark, retrieval, validation, chart, and report endpoints plus lazy CPU-only `dev`-split retrieval demo (`POST /api/demo/qa` disabled by default). | Localhost-only by default; read-only SQLite URI (`mode=ro`); zero eager ML model loads; never exposes `.env`, API keys, or private human comments. |
| Frontend Dashboard | `frontend/` | React + Vite + TypeScript + Tailwind CSS + Recharts interactive UI (Phase 10, `v0.10.0`) with 8 lazy-loaded views: Overview, Retrieval Comparison, Chunking Analysis, Embeddings & Efficiency, Human Validation, End-to-End (Phase 7C pending), QA Retrieval Sandbox (`dev`-only), and Charts & Findings gallery. | Consumes FastAPI JSON only; zero hardcoded scores or browser API keys; pure-React safe Markdown & `<img>` SVG rendering; honest `Pending`/`Undefined`/`INCONCLUSIVE` states. |
| Tests | `tests/` | Unit, property, leakage-guard, metric-correctness, and isolated API/UI contract tests. | Mocks permitted strictly inside `tests/`. |

## 3. Data Isolation & Anti-Leakage Design

To guarantee valid benchmark measurements, BenchQA enforces a **three-zone data boundary**:

1. **Retrieval & Generation Input Zone (`QuestionInput`):** Contains only `question_id`, `paper_id` (if within-paper scope), and `question_text`. Passed to retrievers and the generator.
2. **Gold Label Zone (`GoldReference`):** Contains `reference_answers[]`, `answer_types[]`, and `gold_evidence_units[]`. Accessible **only** to `evaluation/` (after retrieval and generation have already been persisted).
3. **Judge Input Zone (`JudgeInput`):** Contains `question_text`, exact rendered `retrieved_context`, and `generated_answer`. Excludes gold evidence and reference answers so faithfulness solely measures grounding in retrieved context.

Automated leakage tests in `tests/` will assert these object boundaries and verify zero overlap of gold fields in retriever/generator prompt logs.

## 4. Caching, Rate Limiting & Resumability

- **Chunk cache (`cache/chunks/`):** Atomic per-paper JSONL + SHA-256 `meta.json` keyed by `(paper_doc_hash, strategy, config_hash, tokenizer_model, tokenizer_revision, chunking_version[, semantic_model, semantic_model_revision])`. Automatically invalidates on config/model drift or checksum corruption.
- **Semantic unit embedding cache (`cache/chunking_embeddings/`):** Compressed `.npz` arrays keyed by `(paper_doc_hash, model_name, revision, texts_sha256)` preventing redundant CPU inference during semantic boundary tuning.
- **Embedding cache (`cache/embeddings/`):** Disk-backed `.npz` + `meta.json` + `window_stats.jsonl` keyed by `(embedding_config_hash, role, extra_fingerprint, items_sha256)` including `model_name`, `model_revision`, `tokenizer_name`, `tokenizer_revision`, `native_pooling`, `query_prefix`, `document_prefix`, `window_overlap_tokens`, and cross-window `pooling_method` (`token_weighted_mean`). Enforces single-model lazy loading, explicit `unload()`, lossless CPU `float32` execution, `trust_remote_code=False`, and token-safe sliding windows so inputs exceeding each model's `max_seq_length` are never silently truncated.
- **Index cache (`cache/indexes/`):** Per-paper BM25 metadata (`bm25/`), Phase 3 single-model FAISS indexes (`faiss/`), and Phase 4 model-isolated FAISS CPU `IndexFlatIP` binaries (`faiss_models/<model>_<rev>_<chunk_hash>_<emb_hash>/`) keyed by chunk set and embedding vector SHA-256 hashes.
- **Retrieval result cache (`cache/retrieval/`):** Deterministic ranked JSONL results keyed by `(strategy, chunk_cfg_hash, method, retriever_cfg_hash, max_k, question_ids)`.
- **LLM response caches & usage ledger (SQLite):**
  - `generation_cache` (Phase 5): keyed by SHA-256 of provider, configured model, prompt version/hash, question ID/hash, ordered included/excluded chunk IDs, context content hash, packing policy, generation params, schema version, and generation version. Distinguishes `live_attempts_in_run` from `historical_attempts_used`, `original_api_latency_ms` from `cache_lookup_latency_ms`, and captures `thoughts_tokens` when reported.
  - `judge_cache` (Phase 6): completely separate table from `generation_cache`, keyed by SHA-256 of provider, configured model, prompt version/hash, rubric version, question ID/hash, exact supplied context hash, ordered supplied chunk IDs, generated answer hash, cited chunk IDs, abstained flag, schema version, judge params, and judge implementation version.
  - `api_usage_ledger`: shared append-only ledger partitioned by `provider` (`google_genai`, `groq`) recording every live attempt (including retries/errors), token counts, HTTP status, and latency. Transient API errors are never cached as successful responses. Client-side RPM/TPM/RPD/TPD limiters read directly from `api_usage_ledger`.
- **Rate limiter:** Per-provider token-bucket / sliding-window limiter configured via `configs/providers.yaml` (RPM, RPD, TPM, TPD).
- **Bounded retries:** Retry transient `429` / `5xx` errors with exponential backoff + jitter up to `max_retries`; never retry `400`/`401`/`403` or model-not-found errors.
- **Resumable runner:** Each `(run_id, question_id)` step is committed atomically to SQLite. Re-running an interrupted experiment skips completed questions and resumes cleanly while enforcing matching config hash and model ID.

## 5. Planned SQLite Schema (`data/benchqa.db`)

Core normalized tables (to be created via schema module/migrations in Phase 1):

- `benchmarks`: `benchmark_id`, `manifest_sha256`, `dataset_name`, `dataset_revision`, `seed`, `paper_count`, `dev_question_count`, `eval_question_count`, `created_at`.
- `papers` & `paragraphs`: Canonical corpus text with ordered `section_path` and `paragraph_id`.
- `questions`: `question_id`, `paper_id`, `split` (`dev` | `eval`), `question_text`, `answer_type_primary`, `is_unanswerable`.
- `gold_answers` & `gold_evidence`: Separate tables enforcing logical isolation from runtime retrieval queries.
- `experiment_runs`: `run_id`, `study_group`, `varied_factor`, `config_json`, `config_sha256`, `benchmark_id`, `generator_model`, `judge_model`, `retrieval_scope`, `status`, `started_at`, `finished_at`.
- `retrieval_traces`: `run_id`, `question_id`, `rank`, `chunk_id`, `score`, `hit_gold_evidence`, `latency_ms`.
- `generation_outputs`: `run_id`, `question_id`, `answer_text`, `prompt_tokens`, `output_tokens`, `latency_ms`, `cache_hit`, `exact_match`, `token_f1`.
- `judge_evaluations`: `run_id`, `question_id`, `judge_model`, `verdict`, `score`, `unsupported_claims_json`, `rationale`, `cache_hit`, `latency_ms`.
- `human_annotations`: `annotation_id`, `run_id`, `question_id`, `annotator_id`, `label`, `score`, `notes`, `created_at`.
- `llm_cache`: `cache_key`, `provider`, `model_id`, `response_json`, `usage_json`, `created_at`.

## 6. Architecture Decision Records (Summary)

| Decision | Choice | Rationale |
| --- | --- | --- |
| Package layout | `src/benchqa/` | Clean imports, prevents accidental local shadowing, standard `pyproject.toml` packaging. |
| Dataset format | Hugging Face Parquet (`allenai/qasper`) | Required by `datasets` 3.x/4.x (legacy `qasper.py` script removed); fast, columnar, revision-pinnable. |
| Storage | SQLite + local disk cache | Zero infrastructure, ACID resumability, easy export to CSV/JSON/Parquet for public release. |
| Dense vector search | `faiss-cpu` (`IndexFlatIP` on L2-normalized vectors) | Exact cosine search, prebuilt Windows Python 3.11 wheels, negligible RAM for 150–200 papers (~5k–25k chunks). |
| Sparse retrieval | `rank-bm25` | Pure Python, fast, transparent, zero external server required. |
| Generator SDK | `google-genai` | Official current Google Gemini SDK (replaces deprecated `google-generativeai`). |
| Judge SDK | `groq` (independent provider) | Avoids same-family self-bias; fast open-weight inference; official Python client. |
| Dashboard | FastAPI + React + Vite + Tailwind + Recharts | Fast iteration, clean REST separation, rich interactive charts for trade-offs and gap analysis. |
| Embedding execution | CPU-only `sentence-transformers` | Respects no-GPU rule; caching makes repeated retrieval sweeps fast. |
