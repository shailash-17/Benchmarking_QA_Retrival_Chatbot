# BenchQA — Benchmarking Retrieval for Scientific-Paper QA

**BenchQA** is a reproducible, research-grade evaluation framework for retrieval-augmented generation (RAG) over scientific research papers using the **QASPER** dataset. It supports controlled single-factor experiments across chunking strategies, embedding models, retrieval algorithms, and Top-K settings, paired with evidence retrieval metrics, answer accuracy metrics, independent LLM-as-judge faithfulness evaluation validated against human annotations, and an interactive analysis dashboard.

> **Project Status:** **Phase 7A + 7A.1 (Frozen Retrieval Benchmark & Amendment, `$0.00`) COMPLETE.** **Phase 7B.2 `K=8` dev pilot COMPLETE** (`24/24` Gemini `K=8`, `24/24` semantically valid Groq `K=8`, `$0.00`; `google_genai=128`, `groq=111`). **Phase 7B.3 `K=8` human validation COMPLETE (`artifacts/human_validation_k8_results_v1/`): recommendation `D. INCONCLUSIVE`** (`48/48` imported strictly; `0` errors; `24/24` exact comment matches across shuffled workbooks; single-class human labels `16/16` `supported`, `8/8` `abst=True`; HJ exact `0.8750` subst. / `0.7500` abst., raw evidence favors judge on 3/4 disagreements). Faculty mentor review pending; Phase 7C awaits explicit approval.

## Research Modules

1. **Module 1 — Corpus & Evaluation Framework:** Load real `allenai/qasper` data, construct a fixed 150–200 paper English NLP corpus with preserved human-authored questions, reference answers, and gold supporting evidence, freeze a reproducible dev/eval split, implement Recall@K, MRR, Exact Match, and token-level F1, and establish a human-validated LLM-as-judge faithfulness protocol.
2. **Module 2 — Controlled Retrieval Study:** Compare fixed-size, semantic, and section-aware chunking; sparse BM25, dense vector search (FAISS CPU), and hybrid retrieval; multiple configurable CPU embedding models; and configurable Top-K values — varying one experimental factor at a time against a fixed corpus, question set, and generator.
3. **Module 3 — Analysis, Guidance & Dashboard:** Rank configurations from genuine measured runs, analyze the retrieval-to-answer correctness gap, report human–LLM judge agreement, derive evidence-based recommendations, expose results through a FastAPI + React/Vite/Recharts dashboard, and prepare for public release.

## Environment

| Tool | Verified Version | Notes |
| --- | --- | --- |
| OS | Windows 10/11 (64-bit, build 26300) | Windows PowerShell 5.1 |
| Python | `3.11.9` | Existing `.venv\Scripts\python.exe` |
| pip | `26.3.1` | Do not recreate `.venv` |
| Node.js | `24.19.0` | For Phase 3 frontend |
| npm | `11.17.0` | For Phase 3 frontend |
| Git | `2.53.0.windows.2` | Local repo initialized in Phase 0 |

## Repository Structure

```text
scientific_paper_qa/
├── .env.example              # Environment variable template (no real secrets)
├── .gitignore                # Excludes .venv, .env, caches, datasets, weights, artifacts
├── AGENTS.md                 # Engineering rules & operational constraints for AI/human contributors
├── ARCHITECTURE.md           # System architecture, data flow, leakage prevention, storage schema
├── IMPLEMENTATION_PLAN.md    # Phased roadmap with gates, risks, and approval checkpoints
├── PROJECT_SPEC.md           # Formal research spec, metrics, datasets, and non-functional rules
├── README.md                 # Project overview (this file)
├── pyproject.toml            # Packaging metadata, pytest/ruff configuration, Python 3.11 target
├── requirements.txt          # CPU-only, Windows-compatible proposed dependency set
├── configs/
│   ├── base.yaml             # Paths, logging, seeds, caching, runtime defaults
│   ├── benchmark.yaml        # QASPER corpus sizing, split rules, gold evidence policy
│   ├── experiments.yaml      # Controlled single-factor study matrix
│   └── providers.yaml        # Configurable Gemini (generator) & Groq (judge) adapters + quotas
├── docs/
│   └── README.md             # Index of research protocols & future release documentation
├── src/benchqa/
│   ├── ingestion/            # QASPER Parquet loading & schema normalization
│   ├── corpus/               # Fixed 150–200 paper corpus builder & metadata store
│   ├── benchmark/            # Dev/frozen benchmark splits, evidence mappings, manifests
│   ├── chunking/             # Fixed-size, semantic, and section-aware chunkers
│   ├── embeddings/           # Sentence Transformers (CPU) wrapper + persistent vector cache
│   ├── retrieval/            # BM25, FAISS CPU dense, and hybrid retrievers
│   ├── generation/           # Google Gemini API adapter with cache, rate limiter, retries
│   ├── evaluation/           # Recall@K, MRR, EM, token F1, Groq LLM-as-judge faithfulness
│   ├── validation/           # Human annotation sampling & inter-annotator / judge agreement
│   ├── experiments/          # Controlled single-factor runner, SQLite tracking, resumability
│   ├── analysis/             # Ranking, error/gap analysis, stats, recommendations
│   └── api/                  # FastAPI backend serving verified experiment artifacts
├── frontend/
│   └── README.md             # Planned React + Vite + Tailwind CSS + Recharts dashboard
└── tests/                    # Automated test suite (isolated mocks permitted only here)
```

## Key Documents

- [PROJECT_SPEC.md](PROJECT_SPEC.md) — research goals, dataset contract, metrics, strict rules.
- [ARCHITECTURE.md](ARCHITECTURE.md) — component responsibilities, data/leakage boundaries, caching, DB schema.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — phased delivery plan and Phase 0 → Phase 1 approval gate.
- [AGENTS.md](AGENTS.md) — mandatory guardrails for coding agents and contributors.
- [docs/README.md](docs/README.md) — documentation roadmap.

## Phase 1 CLI & Setup

Use the existing `.venv\Scripts\python.exe` (do not recreate):

```powershell
# 1. Install Phase 1 core/dataset + dev/test dependencies only
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pip check

# 2. Inspect real allenai/qasper Parquet splits and schema
.venv\Scripts\benchqa.exe inspect-dataset

# 3. Run real-data ingestion & evidence-mapping smoke test (5 papers/split)
.venv\Scripts\benchqa.exe smoke-test --limit-per-split 5

# 4. Build deterministic 180-paper corpus (seed=42)
.venv\Scripts\benchqa.exe build-corpus

# 5. Build frozen paper-level benchmark (36 dev / 144 eval) + SQLite DB
.venv\Scripts\benchqa.exe build-benchmark

# 6. Validate SHA-256 hashes, split isolation, and anti-leakage schemas
.venv\Scripts\benchqa.exe validate-benchmark

# 7. Display corpus & benchmark statistics from disk
.venv\Scripts\benchqa.exe stats

# 8. Run automated test suite and linter
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m ruff check src tests
```

Heavy retrieval (`[retrieval]`), LLM (`[llm]`), analysis (`[analysis]`), and API (`[api]`) dependency groups remain deferred to Phase 3+. See [docs/evaluation_protocol.md](docs/evaluation_protocol.md) for metric and evidence-mapping definitions.

## Phase 2 Chunking CLI

```powershell
# 1. Install CPU-only PyTorch FIRST, then Phase 2 chunking dependency
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e ".[chunking,dev]"
.venv\Scripts\python.exe -m pip check

# 2. Keep Hugging Face model cache inside workspace (gitignored)
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"

# 3. Smoke test all three strategies on 3 dev papers
.venv\Scripts\benchqa.exe chunk --strategy all --split dev --limit 3 --quiet --output-dir artifacts/chunking_smoke

# 4. Run all three strategies on all 36 dev papers (never tune on eval)
.venv\Scripts\benchqa.exe chunk --strategy all --split dev --quiet --output-dir artifacts/chunking_dev

# 5. Validate saved chunk provenance & view stats
.venv\Scripts\benchqa.exe validate-chunks --summary-file artifacts/chunking_dev_v1_1/fixed_size_ff430234_summary.json
.venv\Scripts\benchqa.exe chunk-stats --dir artifacts/chunking_dev_v1_1
```

## Phase 3 Embeddings & Retrieval CLI (`dev` Only)

```powershell
# 1. Install Phase 3 CPU retrieval dependencies only
.venv\Scripts\python.exe -m pip install "faiss-cpu>=1.8,<2" "rank-bm25>=0.2.2,<0.3"
.venv\Scripts\python.exe -m pip check

# 2. Precompute cached CPU document embeddings & build BM25 + FAISS indexes
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
.venv\Scripts\benchqa.exe embed-chunks --strategy all --quiet
.venv\Scripts\benchqa.exe build-indexes --strategy all --quiet
.venv\Scripts\benchqa.exe validate-indexes

# 3. Run full 36-paper dev evaluation matrix (3 chunkers x 3 retrievers x K={3,5,8,10})
.venv\Scripts\benchqa.exe eval-retrieval --split dev --strategy all --method all --top-k 3,5,8,10 --quiet --output-dir artifacts/retrieval_dev
.venv\Scripts\benchqa.exe retrieval-stats --summary-file artifacts/retrieval_dev/retrieval_matrix_summary.json

# 4. Ad-hoc single-question within-paper retrieval
.venv\Scripts\benchqa.exe retrieve --strategy section_aware --method hybrid --paper-id 1603.04513 --query "What dataset is used?" --top-k 5
```

## Phase 4 Multi-Embedding Comparison CLI (`dev` Only)

```powershell
# 1. List and inspect verified embedding model profiles
.venv\Scripts\benchqa.exe list-models
.venv\Scripts\benchqa.exe inspect-model bge_small_en_v1_5

# 2. Download approved safetensors weights one model at a time (<= 200 MB each)
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
.venv\Scripts\benchqa.exe download-model bge_small_en_v1_5
.venv\Scripts\benchqa.exe download-model gte_small

# 3. Run controlled single-factor comparison across all 3 models on 36 dev papers
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\benchqa.exe compare-embeddings --split dev --models all --top-k 3,5,8,10 --quiet --output-dir artifacts/embedding_comparison_dev
```

## Phase 5 Gemini Answer Generation CLI (`dev` Pilot Only)

```powershell
# 1. Install official Gemini SDK + retry dependency
.venv\Scripts\python.exe -m pip install "google-genai>=1.0,<2" "tenacity>=8.3,<10"
.venv\Scripts\python.exe -m pip check

# 2. Configure GEMINI_API_KEY in local gitignored .env (never in .env.example or Git)
.venv\Scripts\benchqa.exe check-gemini
.venv\Scripts\benchqa.exe inspect-generation

# 3. Estimate pilot request & token budget BEFORE calling the API
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\benchqa.exe estimate-pilot

# 4. Run single smoke request, then full 24-question resumable pilot (max 30 requests)
.venv\Scripts\benchqa.exe run-pilot --smoke-one --output-dir artifacts/generation_smoke_one
.venv\Scripts\benchqa.exe run-pilot --output-dir artifacts/generation_pilot_dev

# 5. Inspect persistent SQLite API usage & replay cached responses (0 extra API calls)
.venv\Scripts\benchqa.exe api-usage --provider google_genai
.venv\Scripts\benchqa.exe run-pilot --output-dir artifacts/generation_pilot_dev_replay
```

## Phase 6 Independent Groq Faithfulness Judge & Human Validation CLI (`dev` Only)

```powershell
# 1. Install official Groq SDK (CPU-only, reuses existing httpx/pydantic)
.venv\Scripts\python.exe -m pip install "groq>=0.15,<2"
.venv\Scripts\python.exe -m pip check

# 2. Configure GROQ_API_KEY in local gitignored .env (never in .env.example or Git)
.venv\Scripts\benchqa.exe check-groq
.venv\Scripts\benchqa.exe inspect-judge

# 3. Estimate judge request & token budget BEFORE calling the API
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\benchqa.exe estimate-judge

# 4. Run single smoke request, then full 24-item judge pilot (max 30 requests)
.venv\Scripts\benchqa.exe run-judge --smoke-one --output-dir artifacts/judge_pilot_dev_smoke
.venv\Scripts\benchqa.exe run-judge --output-dir artifacts/judge_pilot_dev

# 5. Inspect Groq usage ledger & replay cached judgments (0 live API calls)
.venv\Scripts\benchqa.exe judge-usage
.venv\Scripts\benchqa.exe run-judge --output-dir artifacts/judge_pilot_dev_replay

# 6. Export blind human-annotation worksheets, import genuine labels, compute agreement
.venv\Scripts\benchqa.exe export-annotations --seed 42
.venv\Scripts\benchqa.exe import-annotations --input path\to\annotator_01_completed.csv
.venv\Scripts\benchqa.exe compute-agreement --mode human-human --a artifacts\human_validation\imported\annotations_annotator_01.jsonl --b artifacts\human_validation\imported\annotations_annotator_02.jsonl
.venv\Scripts\benchqa.exe compute-agreement --mode human-judge --a artifacts\human_validation\imported\annotations_annotator_01.jsonl
```

See [docs/annotation_guidelines.md](docs/annotation_guidelines.md) for the blind human-annotation rubric and toy examples, and [docs/generation_improvement_plan.md](docs/generation_improvement_plan.md) for the proposed single-factor generation-quality study.

## Phase 7A & 7A.1 Frozen Retrieval Benchmark & Matched-Budget Amendment (Offline, `$0.00`)

Keep Hugging Face offline using the pinned local cache inside the workspace:

```powershell
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"

# 1. Validate frozen benchmark & deep-audit all 720 FAISS + 144 BM25 frozen eval indexes
.venv\Scripts\benchqa.exe validate-benchmark
.venv\Scripts\benchqa.exe validate-indexes --eval-deep

# 2. Reproduce full Phase 7A frozen retrieval benchmark (uses cached chunks/embeddings/indexes)
.venv\Scripts\python.exe -c "from pathlib import Path; from benchqa.config import find_repo_root, load_base_config, load_benchmark_config; from benchqa.cli import _load_split_papers, _load_split_questions_and_gold, _get_ref_tokenizer; from benchqa.embeddings.engine import load_model_profiles; from benchqa.experiments.phase7a_retrieval import run_phase7a_frozen_retrieval; r=find_repo_root(); b=load_base_config(repo_root=r).paths.resolve(r)['benchmark_dir']/load_benchmark_config(repo_root=r).benchmark_id; ps=_load_split_papers(b,'eval'); qs,g=_load_split_questions_and_gold(b,'eval'); pr,_=load_model_profiles(r/'configs'/'embedding_models.yaml'); run_phase7a_frozen_retrieval(papers=ps, questions=qs, gold_by_qid=g, chunk_artifacts_dir=r/'artifacts'/'chunking_eval_v1_1', profiles=pr, embedding_cache_dir=r/'cache'/'embeddings_eval', index_cache_dir=r/'cache'/'indexes_eval', retrieval_cache_dir=r/'cache'/'retrieval_eval', output_dir=r/'artifacts'/'frozen_retrieval_phase7a', ref_tokenizer=_get_ref_tokenizer(r), use_cache=True)"

# 3. Reproduce Phase 7A.1 unconstrained matched-token-budget amendment (uses full-rankings cache)
.venv\Scripts\python.exe -c "from benchqa.config import find_repo_root, load_base_config, load_benchmark_config; from benchqa.cli import _load_split_papers, _load_split_questions_and_gold, _get_ref_tokenizer; from benchqa.embeddings.engine import load_model_profiles; from benchqa.experiments.phase7a1_audit import run_corrected_matched_token_budget; r=find_repo_root(); b=load_base_config(repo_root=r).paths.resolve(r)['benchmark_dir']/load_benchmark_config(repo_root=r).benchmark_id; ps=_load_split_papers(b,'eval'); qs,g=_load_split_questions_and_gold(b,'eval'); pr,_=load_model_profiles(r/'configs'/'embedding_models.yaml'); run_corrected_matched_token_budget(papers=ps, questions=qs, gold_by_qid=g, chunk_artifacts_dir=r/'artifacts'/'chunking_eval_v1_1', minilm_profile=pr['minilm_l6_v2'], embedding_cache_dir=r/'cache'/'embeddings_eval', index_cache_dir=r/'cache'/'indexes_eval', retrieval_cache_dir=r/'cache'/'retrieval_eval', original_matched_json=r/'artifacts'/'frozen_retrieval_phase7a'/'matched_token_budget.json', output_dir=r/'artifacts'/'frozen_retrieval_phase7a1_matched_budget', ref_tokenizer=_get_ref_tokenizer(r), use_cache=True)"

# 4. Run linter and full automated test suite (strictly standalone on Windows)
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\python.exe -m pytest -v
```

## Security & Research Integrity

- API keys belong exclusively in `.env` (gitignored) and are never logged, committed, or sent to the frontend.
- Gold supporting evidence and reference answers are strictly isolated from retrieval and answer generation.
- No hardcoded data, fabricated API responses, or simulated metrics are permitted in production code or the dashboard.
- Development data is kept strictly separate from the frozen evaluation benchmark.

## License

To be finalized during Phase 3 public release preparation (MIT or Apache-2.0 recommended; QASPER retains its original license and attribution).
