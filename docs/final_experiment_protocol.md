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

## 3. Fixed Stratified `frozen_eval` Generation & Judging Protocol

To evaluate genuine LLM answers and faithfulness within free-tier quotas, draw **one deterministic
stratified subset** from `frozen_eval` **before viewing any `frozen_eval` retrieval results**
(`seed = 42`, balanced across answer types, preferring `primary_eval_eligible` for answerable
items and sampling at most 1–2 questions per paper where possible to maximize paper-level
independence).

- **Locked generator & judge:** `gemini-3.5-flash-lite` (`temperature=0.0`, `thinking_level=MINIMAL`,
  `max_output_tokens=512`, `max_input_context_tokens=4096`) and `openai/gpt-oss-120b` (strict
  `v1.1.0` validator + final human-validated prompt version `v1` or `v2`).
- **Eligibility & unanswerable handling:** Include ~15% `unanswerable` questions so abstention
  specificity is measured alongside answerable recall/faithfulness. Unanswerable items remain
  excluded from EM/F1 (`defined=False`) and evaluated strictly for abstention behavior.
- **Paired design:** Every selected retrieval configuration receives the **exact same question IDs**.
- **Invalid/missing handling:** Exclude `invalid_semantic`, `invalid_schema`, `failed`,
  `quota_stopped`, and `skipped_budget` from valid faithfulness/abstention denominators; report
  all states and completeness rates explicitly.
- **Human-validation gate:** Run `frozen_eval` generation + judging **only after** genuine
  independent human annotations validate the judge on `dev`. Do **not** tune prompts or reuse
  `frozen_eval` annotations for judge tuning.
