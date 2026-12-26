# BenchQA — Phase 7B.1: Fresh `K=8` Development Judge Validation Protocol

> **Status:** **OFFLINE PREPARATION COMPLETE — ZERO LIVE API CALLS (`\$0.00`).**  
> **Current judge status:** `faithfulness_judge_v1` (`openai/gpt-oss-120b`, strict validator `v1.1.0`) retained **provisionally with documented limitations**.  
> **Sample manifest:** `artifacts/phase7b1_k8_val_plan/dev_k8_24_fresh_manifest.json`  
> **Manifest SHA-256:** `46856952bdb3f7ae2f385000a9340c02ccd467e4a3637bd2dc00372d7f8ef80c`  
> **Execution gate:** Requires explicit user approval + live account quota verification before running any API call.

---

## 1. Proposed Fresh `K=8` Development Sample (Zero Overlap with Old Pilot or `frozen_eval`)

- **Pool:** `124` total `dev` questions across `36` papers (`24` used in old pilot across `18` papers; `100` unused across `34` papers; `92` unused `is_primary_eval_eligible` or `unanswerable`).
- **Sampling (`seed = 42`, rarest types first, `max 1 Q/paper`, preferring papers disjoint from old pilot):**
  - **`extractive`: `9`**
  - **`abstractive`: `6`**
  - **`yes_no`: `6`**
  - **`unanswerable`: `3`** *(cap disclosure: only `3` unique-paper unused `unanswerable` questions exist in `dev`; `4` total across `3` papers)*
- **Total:** **`24` questions across `24` unique papers** (`18` papers completely unseen in the old pilot + `6` different questions from old-pilot papers).
- **Overlap checks:** `0` with previous 24-Q pilot, `0` with `frozen_eval`.
- **Locked pipeline config:** `fixed_size v1.1.0` (`ff430234...`), `all-MiniLM-L6-v2` exact `FAISS IndexFlatIP`, `within_paper`, **`K = 8`**, `max_input_context_tokens = 4096`, `drop_tail_chunks`, `qa_grounded_v1` (`gemini-3.5-flash-lite`, `temperature=0.0`, `thinking_level=MINIMAL`, `max_output_tokens=512`), `faithfulness_judge_v1` (`openai/gpt-oss-120b`, validator `v1.1.0`).
- **Offline retrieval & cache availability:**
  - `24/24` papers already have persisted `MiniLM` `fixed_size` FAISS indexes on disk (`cache/indexes/faiss/fixed_size_ff430234_aebc5328` and `cache/indexes/faiss_models/sentence-transformers_all-MiniLM-L6-v2_1110a243_ff430234_375a2092`) — zero re-chunking/re-indexing needed.
  - Existing `generation_cache` hits: **`0 / 24`** (fresh questions + `K=8`).
  - Existing `judge_cache` hits: **`0 / 24`**.

---

## 2. Independent Human Validation Workflow (Protected XLSX Specification)

> **Evaluator independence requirement:** Recruit **two new independent human evaluators** who have **not** viewed the previous `v1`/`v2`/`v3` disagreement analysis, automated judge verdicts, or gold reference answers.

### Workbook Design (2 Separate Files: `annotator_01.xlsx`, `annotator_02.xlsx`)
*Implementation note: `openpyxl` is **not** currently installed in `.venv`. Request approval to install `openpyxl` (lightweight pure-Python, CPU-only) only after the pilot answers are generated, prior to exporting the XLSX workbooks.*

- **Tab 1 — `Instructions` (Read-Only):** Concise faithfulness rubric (`2` = supported, `1` = partially_supported, `0` = unsupported, blank = abstained), explicit separation of **claim faithfulness vs. generator citation-ID validity**, explicit abstention-appropriateness examples (including verifying *all* supplied excerpts before marking an abstention appropriate), and strict independence rules.
- **Tab 2 — `Blind_Worksheet` (Sheet-Protected, Only Input Columns Unlocked):**
  - **Locked read-only Columns A–H (exact strings, excluded from edits):** `annotation_item_id`, `display_order` (independently shuffled per annotator with separate seeds or locked order), `question_id`, `question_text`, `supplied_evidence_text`, `generated_answer`, `cited_chunk_ids`, `abstained` (formatted as text `@` so Excel never mutates `true`/`false` to `TRUE`/`FALSE`).
  - **Unlocked editable Columns I–N with Excel Data Validation Dropdowns:**
    - `annotator_id` (pre-locked per file: `annotator_01` / `annotator_02`).
    - `human_verdict`: dropdown list `"supported,partially_supported,unsupported,abstained"` (strict lowercase snake_case).
    - `human_faithfulness_score`: dropdown list `"2,1,0,"` (must match verdict; **blank** if `abstained`).
    - `unsupported_claims`: free text (optional; required only when `partially_supported` or `unsupported`).
    - `abstention_appropriate`: dropdown list `"true,false,"` (**required** if `abstained`; **blank** otherwise).
    - `annotator_comments`: free text (must be authored independently in each evaluator's own words — zero shared templates).
  - **Excluded fields (hard anti-leakage):** Zero reference answers, zero gold evidence IDs, zero retrieval metrics, zero EM/F1, zero automated judge verdicts/rationales, zero prior human labels.
  - **Strict XLSX-to-CSV conversion contract:** Export `Blind_Worksheet` sheet verbatim to UTF-8 CSV (no formula evaluation, preserving lowercase text booleans and blank cells), then pass through `benchqa import-annotations --strict` AND automated pairwise independence checks (flagging exact comment similarity or identical free-text strings).

---

## 3. Pre-Registered Statistical Evaluation Protocol & Judge Acceptance Policy

*(Locked **prior** to running the `K=8` pilot — do **not** adjust thresholds after viewing results.)*

### Required Metrics (Reported Separately for Substantive Faithfulness vs. Abstention Appropriateness)
- Exact percent agreement + 95% bootstrap CI (`2,000` resamples, `seed=42`).
- Cohen's κ *(returns `defined=False, value=None` when both evaluators observe only 1 shared class)*.
- Linear & quadratic weighted Cohen's κ (ordinal substantive scores `0, 1, 2`).
- Confusion matrix (`rows = ref`, `cols = pred`, `[unsupported, partially_supported, supported]`).
- Per-class precision, recall, F1 *(for `support > 0, tp == 0`, F1 = **`0.0`** even when `predicted == 0`)*.
- Macro F1 with explicit `macro_f1_classes_included`, `macro_f1_classes_excluded`, and definition.
- Binary agreement (`supported` vs. `not_fully_supported`) + Cohen's κ.
- Abstention-appropriateness exact agreement & Cohen's κ (separate denominator).
- **Mandatory uncertainty disclosure:** With `n = 24` total (`~12–18` substantive items expected), 95% CIs are wide (`±0.15–0.25`); findings remain directional, not definitive proof of benchmark-wide reliability.

### Proposed Judge Acceptance Policy (For Project Owner & Faculty Mentor Review)
| Outcome Tier | Pre-Registered Criteria (Against Adjudicated Consensus or Avg. Independent Human) | Action |
| --- | --- | --- |
| **Accept (`faithfulness_judge_v1`)** | Valid independent HH exact agreement ≥ `0.80` (binary κ ≥ `0.60` if non-degenerate); HJ substantive exact ≥ `0.80`, binary κ ≥ `0.60` (or ≥ `0.75` binary exact with explicit class-collapse disclosure), Macro F1 ≥ `0.60` (where ≥2 classes exist), abstention-app. exact ≥ `0.80`. | Proceed to Phase 7C with `faithfulness_judge_v1` and documented sample-size limits. |
| **Conditional / Limited Accept** | HH exact ≥ `0.75`; HJ binary exact `0.70–0.79` OR `partially_supported` missed (`F1 = 0.0`) while binary κ ≥ `0.40` and abstention exact ≥ `0.75`. | Proceed to Phase 7C reporting **binary `supported` vs. `not_fully_supported`** as primary faithfulness alongside 3-class secondary, disclosing partial-support weakness. |
| **Reject / Refine Required** | HJ binary exact `< 0.70`, OR binary κ `< 0.40` (when non-degenerate), OR systematic missed `unsupported` hallucinations (`unsupported` recall `< 0.50` on `support ≥ 3`). | Pause Phase 7C; calibrate a separate judge prompt (`v2`) on a **disjoint** set and re-validate on held-out items. |

---

## 4. Pilot API Budget & Account-Specific Quota Verification Instructions

### Estimated New Requests for Fresh `K=8` Development Pilot (`0` Cache Hits)
- **Google Gemini (`gemini-3.5-flash-lite`, `qa_grounded_v1`):** `24` unique items → **`max 30` live attempts** (+25% retry headroom for transient `503`), `~64,100` input + `~2,600` output ≈ **`~66,700` tokens** (`~1` UTC day).
- **Groq (`openai/gpt-oss-120b`, `faithfulness_judge_v1`):** `24` unique items → **`max 30` live attempts** (+25% retry headroom), `~69,200` input + `~7,000` output ≈ **`~76,200` tokens** (`~1` UTC day under estimated `~200K` TPD).
- **Estimated cost:** **`\$0.00` (free tier only; billing disabled).**

### Exact Account Quota Verification Instructions (Project Owner Action Required)
Do **not** assume published documentation limits equal your account's live limits:
1. **Google Gemini (Google AI Studio):**
   - Sign in at `https://aistudio.google.com/rate-limit` (or AI Studio → *Dashboard* → *Rate Limits / Usage*).
   - Verify for **`gemini-3.5-flash-lite`**: live **RPM**, **TPM**, **RPD**, active free-tier status, and confirm **Billing = Not enabled / Free tier**.
2. **Groq (Groq Console):**
   - Sign in at `https://console.groq.com/settings/limits` and `https://console.groq.com/settings/billing`.
   - Verify for **`openai/gpt-oss-120b`**: live **RPM**, **RPD**, **TPM**, **TPD**, active model availability, and confirm **Free tier / $0 spend limit (no paid billing enabled)**.
3. Share only the verified **numeric quota caps and billing-off confirmation** (never paste API keys!).

---

## 5. Updated Phase 7C Full Experiment Budget & Realistic Execution Estimate

Using verified `581,060` supplied context tokens across `96 × 3 = 288` unique ordered `K=8` evaluations (`0%` ordered-context reuse; see [phase7c_execution_checklist.md](phase7c_execution_checklist.md)):

| Metric | Google Gemini (`gemini-3.5-flash-lite`) | Groq (`openai/gpt-oss-120b`) |
| --- | :---: | :---: |
| **Unique live calls** | `288` (`0` cache hits across configs) | `288` (`0` cache hits across configs) |
| **Retry allowance** | `+15%` → **`~332` max attempts** | `+10%` → **`~317` max attempts** |
| **Est. total tokens (`288` items)** | `~799,400` (`~768K` in + `~31.4K` out) | `~912,500` (`~829K` in + `~83.5K` out) |
| **Binding limit** | RPM / RPD (client pacing: `5 RPM`) | **TPD** (`~180K` safe guard → `~55` calls/day) |
| **Est. execution days** | **`~2–4` UTC days** *(verify live RPD)* | **`~6` UTC days** (`288 / 55 = 5.24` + retries) |
| **External API expenditure** | **`\$0.00`** | **`\$0.00`** |

*(Note: Combined total if running the `24`-Q `K=8` dev pilot **plus** Phase 7C = `312` unique Gemini + `312` unique Groq calls; `max 362` Gemini + `max 347` Groq attempts across `~7` UTC days total on free tier.)*
