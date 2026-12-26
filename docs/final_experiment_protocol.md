# BenchQA — Phase 7 Final Experimental Protocol (Design Only — Not Executed)

> **Status:** Design complete; **zero `frozen_eval` experiments have been executed.**  
> **Provisional development baseline:** `fixed_size v1.1.0` + `all-MiniLM-L6-v2` + dense FAISS
> `IndexFlatIP` + `within_paper` + **`Top-K = 8`** + `qa_grounded_v1` + `max_input_context_tokens=4096`.

## 1. Frozen Evaluation Split Metadata (`qasper_en_180_v1`)

Read-only aggregate counts (no answers or evidence inspected for tuning):
- **Papers:** `144` unique papers (zero overlap with `36` `dev` papers).
- **Questions:** `470` total (`400` primary retrieval-eligible).
- **By primary answer type:** `extractive: 268` (`266` eligible), `abstractive: 90` (`77` eligible),
  `yes_no: 72` (`57` eligible), `unanswerable: 40` (`0` primary retrieval-eligible; evaluated for
  abstention separately).
- **Manifest content SHA-256:** `06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`.

## 2. Controlled Retrieval-Only Matrix (All `400` Eligible `frozen_eval` Questions)

Every study changes **one experimental factor at a time** while holding all other variables at the
provisional baseline (`within_paper`, `Top-K = 8` for Studies A–C):

| Study | Varied Factor | Factor Levels | Locked Controls |
| --- | --- | --- | --- |
| **A — Chunking** | `chunking_strategy` | `fixed_size v1.1.0`, `section_aware v1.1.0`, `semantic v1.1.0` | `all-MiniLM-L6-v2`, dense FAISS, `K=8` |
| **B — Retrieval** | `retrieval_method` | `bm25`, `dense` *(dup of A-fixed)*, `hybrid` (RRF `k=60`) | `fixed_size v1.1.0`, `all-MiniLM-L6-v2`, `K=8` |
| **C — Embedding** | `embedding_model` | `all-MiniLM-L6-v2` *(dup of A-fixed)*, `BAAI/bge-small-en-v1.5`, `thenlper/gte-small` | `fixed_size v1.1.0`, dense FAISS, `K=8` |
| **D — Top-K** | `top_k` | `3`, `5`, `8` *(dup of A-fixed)*, `10` | `fixed_size v1.1.0`, `all-MiniLM-L6-v2`, dense FAISS |

### Exact Deduplicated Configuration Count
- **Unique `(chunker, embedding, retriever)` index configurations:** **`7`**
  1. `(fixed_size, minilm_l6_v2, dense)` — **Baseline shared by A, B, C, D**
  2. `(section_aware, minilm_l6_v2, dense)` — Study A
  3. `(semantic, minilm_l6_v2, dense)` — Study A
  4. `(fixed_size, minilm_l6_v2, bm25)` — Study B
  5. `(fixed_size, minilm_l6_v2, hybrid_rrf)` — Study B
  6. `(fixed_size, bge_small_en_v1_5, dense)` — Study C
  7. `(fixed_size, gte_small, dense)` — Study C
- **Evaluation rows:** `7` unique configs at `K=8` + `3` extra Top-K cutoffs (`K=3, 5, 10`) on the
  baseline = **`10` unique study rows** (zero duplicate indexing or re-embedding!). Using the same
  cached top-10 rankings also permits reporting `K ∈ {3, 5, 8, 10}` across all `7` configs at zero
  extra search cost (`28` total cells).

### Matched-Context-Token-Budget Comparison
Because `fixed_size`, `section_aware`, and `semantic` produce different chunk lengths, Study A
will **additionally** report a secondary **equal token-budget cutoff** (`budget ∈ {1024, 2048, 3072}`
reference tokens, packing whole chunks in rank order without truncation) alongside fixed Top-K so
retrieval gains are separated from raw context-length advantages.

### Retrieval Metrics (Offline, `$0.00`)
- Standard paragraph-ID `Recall@K` and `MRR@K` (`n=400` primary eligible).
- Character-coverage-weighted `Recall@K` and thresholded coverage (`>= 0.50`).
- Context token counts (common MiniLM reference tokenizer + model-specific counts).
- Paper-clustered paired bootstrap 95% CIs (`2000` resamples, `seed=42`).

## 3. Pre-Registered 96-Question `frozen_eval` Generation & Judging Protocol (Balanced Plan)

Generated deterministically from metadata **before** running any `frozen_eval` retrieval,
generation, or judging (`seed = 42`, manifest saved at
`artifacts/phase7_plan/frozen_eval_96_subset_manifest.json`):

- **Manifest SHA-256 (locked):** `2f70800fd1b5696eb19f16a06d2d1cf1ddf6178eeb885b28dea7ac60ca875fcf`
- **Sample size & paper independence:** **`96` questions across `96` unique papers**
  (`max_questions_per_paper = 1`, zero intra-paper clustering!).
- **Stratification:** `extractive: 36`, `abstractive: 24`, `yes_no: 20`, `unanswerable: 16`
  (`80` primary-eval-eligible answerable + `16` unanswerable).
- **Three paired retrieval configurations (same `96` questions for all three):**
  1. **`BM25`** (`fixed_size v1.1.0`, `rank-bm25`, `k1=1.5`, `b=0.75`, `K=8`) — **lexical only; does NOT use embeddings.**
  2. **`Dense FAISS`** (`fixed_size v1.1.0`, `all-MiniLM-L6-v2`, `IndexFlatIP`, `K=8`) — provisional baseline.
  3. **`Hybrid RRF`** (`fixed_size v1.1.0`, `BM25 + MiniLM dense`, `rrf_k=60`, `K=8`).
- **Locked generator & judge:** `gemini-3.5-flash-lite` (`qa_grounded_v1`, `temperature=0.0`,
  `thinking_level=MINIMAL`, `max_output_tokens=512`, `max_input_context_tokens=4096`) and
  `openai/gpt-oss-120b` (**`faithfulness_judge_v1` retained unless genuine human validation
  demonstrates need for modification**; strict `v1.1.0` validator applied).
- **Pre-registered primary metrics:**
  - Retrieval: `Recall@8` (paragraph-ID union), `MRR@8`, character-coverage-weighted `Recall@8`.
  - End-to-end QA: `supported_answer_coverage` (all `96` items), `faithfulness_substantive_valid_only`
    (`0–2` raw and `0–1` normalized), `answerable_abstention_rate` (`n=80`),
    `unanswerable_abstention_rate` (`n=16`), `citation_completeness_rate` (substantive answers).
- **Pre-registered secondary metrics:** `Exact Match`, `Token F1` (overall & per type),
  supplementary normalized `yes_no` accuracy, `abstention_appropriateness_valid_only`, context
  tokens, latency, and `valid_evaluation_completeness_rate`.
- **Statistical methods:** Paired bootstrap 95% confidence intervals (`2,000` resamples, `seed=42`;
  paper-level = question-level for the `96`-paper subset since `1` question/paper; paper-clustered
  for the `400`-question retrieval study), paired improved/regressed/unchanged counts, and
  explicit reporting of degenerate/undefined cases.
- **Invalid/missing handling:** Exclude `invalid_semantic`, `invalid_schema`, `failed`,
  `quota_stopped`, and `skipped_budget` from valid faithfulness and abstention-appropriateness
  denominators; never silently rewrite raw outputs or treat failed requests as wrong answers.
- **Pre-registered configuration-selection rules (locked prior to execution):**
  1. Primary tie-break hierarchy: (a) highest `valid_supported_answer_coverage` across all `96`
     items, provided substantive `unsupported_rate <= 0.05` and substantive
     `citation_completeness_rate >= 0.90`; (b) higher `unanswerable_abstention_rate`; (c) higher
     `Recall@8` / `Token F1`; (d) lower mean context tokens / latency.
  2. Do **not** alter these selection rules or subset IDs after viewing `frozen_eval` results.
  3. **Human-validation gate:** Do **not** execute `frozen_eval` generation/judging until genuine
     independent human annotations validate the judge on `dev`. Never tune and validate a judge on
     the same human annotations.
