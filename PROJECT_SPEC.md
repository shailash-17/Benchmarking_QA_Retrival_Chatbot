# BenchQA — Project Specification

## 1. Purpose & Research Objective

BenchQA is a reusable evaluation framework for retrieval-augmented question answering (RAG) over scientific research papers. It enables controlled, reproducible experiments to measure how **chunking**, **embedding models**, **retrieval strategy**, and **Top-K** affect:

1. **Evidence retrieval quality** (finding the gold supporting paragraphs/evidence),
2. **Answer correctness** (matching human-authored reference answers), and
3. **Answer faithfulness** (grounding claims strictly in the retrieved context, assessed via an independent LLM judge validated against genuine human annotations).

## 2. Dataset & Benchmark Contract (Module 1)

- **Source dataset:** `allenai/qasper` (real English NLP scientific papers with human-authored questions, answers, and supporting evidence).
- **Loading format:** Native Apache Parquet via Hugging Face `datasets` (3.x/4.x compatible). Legacy Python loading scripts (`qasper.py`) are unsupported in modern `datasets` and must not be used. Record the exact Hub commit hash / revision SHA in the benchmark manifest.
- **Corpus size:** Fixed subset of **150–200 English NLP papers** sampled reproducibly using a pinned random seed.
- **Preserved fields:**
  - `paper_id` (canonical document ID)
  - Paper title, abstract, full section tree (headings, paragraph order, paragraph IDs)
  - `question_id`, `question` (human-authored)
  - All reference `answers` (extractive span, abstractive free-form, yes/no, unanswerable — preserving answer type)
  - Gold `highlighted_evidence` and `evidence` text/paragraph mappings
- **Split discipline:**
  - **Development split:** Used for prompt tuning, chunking debugging, smoke tests, and judge rubric calibration.
  - **Frozen evaluation benchmark:** Immutable once built. Identified by a SHA-256 content manifest (`benchmark_manifest.json`) capturing dataset revision, seed, paper IDs, question IDs, and answer-type distribution. Never modified during Phase 2 experiments.
- **Answerability policy:** Track answerable vs. unanswerable questions explicitly. Report primary metrics on answerable questions with non-empty gold evidence, and report abstention/unanswerable behavior separately rather than dropping records silently.

## 3. Evaluation Metrics

### 3.1 Retrieval Metrics (Chunk-to-Gold-Evidence Alignment)

Because chunks vary across chunking strategies, every chunk must retain provenance (`paper_id`, `section_path`, `paragraph_ids`, character spans). Gold evidence mapping converts retrieved chunks to covered gold evidence units deterministically and transparently.

- **Recall@K:** Fraction of gold evidence units (for a question) covered by the top-$K$ retrieved chunks (macro-averaged over questions; micro-average optional secondary stat). Also define a secondary strict variant (normalized substring / token-overlap threshold) documented alongside paragraph-ID matching.
- **MRR (Mean Reciprocal Rank):** Mean of $1 / r$ where $r \le K$ is the rank of the first retrieved chunk hitting a gold evidence unit ($0$ if none in top-$K$).
- **Document/Paper precision check:** Support both *within-paper* QA (default QASPER setting) and *cross-paper corpus* retrieval (harder global index setting). The active retrieval scope must be recorded in every experiment config and manifest — never mixed in comparisons.

### 3.2 Answer Quality Metrics

Standardized QASPER-style normalization (lowercase, strip punctuation/articles/extra whitespace):

- **Exact Match (EM):** $1$ if normalized prediction equals any normalized reference answer, else $0$ (max across multiple human annotators).
- **Token-level F1:** Maximum token-set/bag overlap F1 across reference answers for each question.
- Report both overall and stratified by answer type (`extractive`, `abstractive`, `yes_no`, `unanswerable`).

### 3.3 Faithfulness Evaluation (Independent LLM-as-Judge)

- **Independence:** Use **Groq API** (separate provider/model family from the **Google Gemini API** generator) to reduce self-preference bias.
- **Inputs to judge:** Question, exact retrieved context passed to the generator, and generated answer. **Reference answers and gold evidence are NOT shown to the faithfulness judge** (faithfulness measures grounding in retrieved context, not correctness against gold).
- **Structured output:** JSON verdict with claim-level or ordinal score (e.g., `supported`, `partially_supported`, `unsupported`, plus binary/0–1 faithfulness score, unsupported claims list, and brief rationale).
- **Caching & resumability:** Every judge call is keyed by a deterministic hash of `(provider, model_id, prompt_version, question, context_hash, answer_hash)` and persisted in SQLite.

### 3.4 Human Validation of the Judge

- Draw a **stratified random sample** (across retrieval quality bands, answer types, and configurations) for manual annotation by genuine human annotator(s).
- Record annotations in a structured schema (`annotation_id`, `annotator_id`, `label`, `score`, `notes`, timestamp) — **never fabricated**.
- Report agreement metrics between human labels and LLM judge verdicts:
  - Cohen's $\kappa$ (weighted and unweighted for ordinal/categorical labels)
  - Percent agreement
  - Spearman's $\rho$ (if ordinal/continuous)
  - Binary F1 / Precision / Recall (grounded vs. ungrounded)
  - Confusion matrix and disagreement examples

## 4. Controlled Retrieval Study (Module 2)

Single-factor-at-a-time experimental design holding **corpus**, **frozen question set**, **retrieval scope**, **generator model + prompt + temperature**, and **random seed** constant:

1. **Chunking axis:** `fixed_size` vs. `semantic` vs. `section_aware` (with matched target token budgets documented).
2. **Retrieval axis:** `bm25` (sparse) vs. `dense` (FAISS CPU) vs. `hybrid` (Reciprocal Rank Fusion / configurable weighting).
3. **Embedding axis:** Multiple configurable open-source CPU-friendly `sentence-transformers` models (exact model IDs & revisions pinned in `configs/experiments.yaml` and verified before downloading).
4. **Top-K axis:** Configurable $K$ values (e.g., `3`, `5`, `8`, `10` — respecting generator context and free-tier TPM limits).

Every run persists:
- Resolved YAML config snapshot & SHA-256 hash
- Corpus/benchmark manifest hash
- Chunking & embedding index fingerprints
- Exact generator and judge model IDs (no silent fallback/switching)
- Per-question retrieval trace, generated answer, latencies, token counts, cache hit flags
- Aggregate metrics and bootstrap confidence intervals (where sample size supports it)

## 5. Analysis, Guidance & Dashboard (Module 3)

- **Ranking:** Order measured configurations by user-selected metric (Recall@K, MRR, EM, F1, Faithfulness) with error bars/CIs.
- **Retrieval-to-answer gap analysis:** Quantify four buckets:
  1. Evidence retrieved + Answer correct
  2. Evidence retrieved + Answer wrong (generator/synthesis failure)
  3. Evidence missed + Answer correct (parametric memory / ungrounded hit)
  4. Evidence missed + Answer wrong (retrieval failure)
- **Judge validation view:** Agreement scores, confusion matrix, and sampled disagreements.
- **Recommendations:** Evidence-based guidance derived strictly from measured trade-offs (accuracy vs. faithfulness vs. latency/cost/index size), explicitly calling out statistically indistinguishable differences.
- **Dashboard:** React + Vite + Tailwind CSS + Recharts connected solely to verified FastAPI endpoints reading SQLite/artifacts. Empty states shown honestly when no runs exist.

## 6. Free-Tier & Hardware Constraints

- **CPU-only local compute:** No GPU training, no CUDA-only dependencies, no large local LLMs.
- **Zero unapproved spend:** Only free-tier APIs (Google Gemini Free Tier, Groq Free Tier) and open-source tools.
- **Rate-limit resilience:** Persistent caching, token/request pacing, bounded exponential backoff, and resumable batch execution.
- **Model pinning:** Never silently swap models on error or quota exhaustion; pause/fail cleanly with a resumable checkpoint.

## 7. Non-Negotiable Integrity Rules

1. Never hardcode papers, questions, answers, evidence, scores, or experiment results.
2. Never fabricate API responses, human annotations, or test results.
3. Mocks are allowed **only** in isolated automated tests under `tests/`.
4. Never display simulated data in the production dashboard.
5. Never leak gold evidence or reference answers into retrieval or answer generation.
6. Never commit `.env`, API keys, `.venv`, raw datasets, model weights, or generated artifacts to Git.
7. Never transition between development phases without explicit user approval.
