# BenchQA — Phase 7C Offline Execution Checklist (Balanced Plan)

> **Status:** **Offline preparation COMPLETE — EXECUTION BLOCKED** pending (a) genuine independent human annotations & judge selection (Phase 7B), (b) live account quota verification, and (c) explicit user approval.  
> **Zero live API calls** have been executed for Phase 7C. **Paid billing is strictly prohibited (`\$0.00`).**

---

## 1. Locked Pre-Registered Configuration (Unchanged)

| Parameter | Locked Value |
| --- | --- |
| Benchmark | `qasper_en_180_v1` (`06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`) |
| Question subset manifest | `artifacts/phase7_plan/frozen_eval_96_subset_manifest.json` |
| Subset manifest SHA-256 | `2f70800fd1b5696eb19f16a06d2d1cf1ddf6178eeb885b28dea7ac60ca875fcf` |
| Questions / unique papers | **`96` questions across `96` unique papers** (`max_questions_per_paper = 1`) |
| Stratification | `extractive: 36`, `abstractive: 24`, `yes_no: 20`, `unanswerable: 16` (`80` eligible + `16` unanswerable) |
| Chunking | `fixed_size v1.1.0` (`ff430234...`) |
| Top-K | **`K = 8`** |
| Retrieval configurations | (1) `fixed_size__minilm_l6_v2__bm25` (no embeddings), (2) `fixed_size__minilm_l6_v2__dense`, (3) `fixed_size__minilm_l6_v2__hybrid_rrf` (`k = 60`) |
| Generator | `gemini-3.5-flash-lite`, `qa_grounded_v1`, `temperature=0.0`, `thinking_level=MINIMAL`, `max_output_tokens=512`, `max_input_context_tokens=4096` |
| Judge | `openai/gpt-oss-120b`, **`faithfulness_judge_v1` retained provisionally** (strict `v1.1.0` validator applied; do **not** run `v2` without separate approval) |
| Total planned evaluations | **`288` generations + `288` faithfulness judgments** |

---

## 2. Offline Artifact & Context Readiness Verification (Verified 2026-12-26)

| Config ID | Source JSONL (`artifacts/frozen_retrieval_phase7a/per_question/`) | Matched Qs | Mean Ctx. Tok. | Min / Max Ctx. Tok. | Total Ctx. Tok. | Packing Exclusions (`>4096`) | Cross-Paper Violations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_size__minilm_l6_v2__bm25` | `fixed_size__minilm_l6_v2__bm25_per_question.jsonl` | 96 / 96 | 2,023.2 | 1,859 / 2,048 | 194,225 | 0 | 0 |
| `fixed_size__minilm_l6_v2__dense` | `fixed_size__minilm_l6_v2__dense_per_question.jsonl` | 96 / 96 | 2,008.7 | 1,827 / 2,048 | 192,837 | 0 | 0 |
| `fixed_size__minilm_l6_v2__hybrid_rrf` | `fixed_size__minilm_l6_v2__hybrid_rrf_per_question.jsonl` | 96 / 96 | 2,020.8 | 1,851 / 2,048 | 193,998 | 0 | 0 |

### Critical Budget Correction — Exact Context Overlap Check
- **Unique ordered contexts across `96 × 3 = 288` evaluations:** **`288`** (`0` exact ordered overlaps: `bm25==dense: 0`, `bm25==hybrid: 0`, `dense==hybrid: 0`, `all_three: 0`).
- **Unique unordered 8-chunk sets:** `276` (`12` pairs contain the same 8 chunks in different rank orders — because prompt order can influence LLM grounding, **do not collapse** differently ordered contexts under the same cache key!).
- **Impact:** Plan for **`288` unique live Gemini calls** and **`288` unique live Groq calls** (replacing the earlier rough `5–15%` cache-reuse assumption).

---

## 3. Revised Provider-Specific Request & Token Budgets

Based on verified `581,060` supplied context tokens across the `288` items plus historical Phase 6.2 `K=8` prompt/output overhead (`~650` prompt overhead + `~109` output tok/item for Gemini; `~860` prompt+answer overhead + `~290` output tok/item for Groq):

| Metric | Google Gemini (`gemini-3.5-flash-lite`) | Groq (`openai/gpt-oss-120b`) |
| --- | :---: | :---: |
| **Unique live items required** | **`288`** (`0%` ordered-context reuse) | **`288`** (`0%` ordered-context reuse) |
| **Retry allowance (historical)** | `+15%` → **`~332` max calls** *(Phase 6.2 `503`: `~8%`)* | `+10%` → **`~317` max calls** *(Phase 6.2 conn: `~2%`)* |
| **Est. input tokens (`288` items)** | `~768,000` (`581K` ctx + `~187K` prompt) | `~829,000` (`581K` ctx + `~248K` prompt+ans) |
| **Est. output tokens (`288` items)** | `~31,400` (`~109` tok/item) | `~83,500` (`~290` tok/item) |
| **Est. total tokens (`288` items)** | **`~799,400`** | **`~912,500`** |
| **Account-verified vs. estimated quotas** | Model availability verified live; **account-specific RPM/TPM/RPD NOT yet verified** *(check AI Studio → Rate Limits)* | Model active verified live; **typical free tier ~`8K` TPM / ~`200K` TPD estimated** *(verify in Groq Console → Limits)* |
| **Binding daily constraint** | RPM / RPD (client pacing: `5 RPM`) | **TPD (~`180K` safe guard → `~55–57` calls/day) & TPM (`7K`)** |
| **Est. execution days (with retries)** | **`~2–4` UTC days** *(depends on live RPD)* | **`~6` UTC days** (`288 / 55 = 5.24` days + retries) |
| **Cost** | **`\$0.00` (free tier only)** | **`\$0.00` (free tier only)** |

---

## 4. Deterministic Scheduling, Checkpointing & Pre-Execution Gates

- **Ordering:** Execute deterministically in config order (`dense` → `bm25` → `hybrid_rrf`), sorted by `(paper_id, question_id)`, one wave per UTC day sized safely below verified provider quotas.
- **Caching & resumability:** Every live response persists immediately in SQLite `generation_cache` and `judge_cache` (keyed by exact prompt hash, model ID, parameters, and ordered `context_content_hash`), plus `api_usage_ledger`. Interrupting or hitting a quota cap stops cleanly with zero lost progress.
- **Pre-execution gates (ALL must pass before any live call):**
  1. [ ] *(Schema import PASSED `96/96` in `v2`; `v3` statistical corrections applied & self-reported independence recorded; still pending:)* Resolve the provenance checklist for identical `annotator_01` / `annotator_02` records (or plan a fresh `K=8` independent human audit sample post-run).
  2. [ ] Human–human and human–judge agreement reviewed; final judge prompt locked (`faithfulness_judge_v1` retained unless human validation justifies separate calibration of `v2`).
  3. [ ] Current live account-specific RPM/TPM/RPD/TPD quotas verified in Google AI Studio and Groq Console (free tier, billing disabled).
  4. [ ] Current `.env` credentials confirmed valid (never logged or printed).
  5. [ ] Explicit user approval granted for the Phase 7C request & retry budgets (`max 332` Gemini attempts, `max 317` Groq attempts).
  6. [ ] Benchmark SHA-256 (`06da352d...`) and 96-Q subset manifest SHA-256 (`2f70800f...`) re-verified immediately prior to Wave 1.
  7. [ ] Strict anti-leakage verified: zero gold answers, gold evidence, or answer-type labels passed to retrievers, generator, or judge.
