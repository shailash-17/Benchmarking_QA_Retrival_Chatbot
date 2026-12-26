# BenchQA — Phase 7 API Budget Plans (Estimates Only — Not Executed)

> **Important:** Estimates below are derived from **actual measured Phase 5/6/6.1/6.2 token usage**
> (not guesses). Actual account quotas vary dynamically; verify live limits in Google AI Studio and
> Groq Console before execution. **Paid billing is strictly prohibited (`$0.00`).**

## 1. Measured Per-Item Historical Averages

| Configuration (`K=8` baseline) | Gemini Mean In / Out (Total) | Groq Judge Mean In / Out (Total) |
| --- | :---: | :---: |
| `G3-K8` (`qa_grounded_v1`, `K=8`) | `2,670` / `109` (`2,779` tokens) | `2,883` / `290` (`3,173` tokens) |
| `G0-K5` (`qa_grounded_v1`, `K=5`) | `1,786` / `83` (`1,869` tokens) | `2,080` / `266` (`2,346` tokens) |
| Retry allowance factor | `+10–15%` (observed: `~8%` Gemini `503`, `~2%` Groq conn.) | `+10%` |

## 2. Three Free-Tier Execution Plans (`frozen_eval`, `seed = 42`)

| Dimension | Minimum-Budget Plan | Recommended Balanced Plan | Expanded Research Plan |
| --- | :---: | :---: | :---: |
| **Stratified `frozen_eval` questions** | **`60`** (`18` ext, `18` abs, `15` yn, `9` unans) | **`96`** (`36` ext, `24` abs, `20` yn, `16` unans) | **`160`** (`64` ext, `40` abs, `32` yn, `24` unans) |
| **Retrieval configs compared** | **`2`** (`dense K=8` vs. `hybrid K=8`) | **`3`** (`dense K=8`, `hybrid K=8`, best Study A/C winner) | **`4`** (`BM25 K=8`, `dense K=8`, `hybrid K=8`, best Study A/C winner) |
| **Unique generation items** | `120` | `288` | `640` |
| **Unique judge items** | `120` | `288` | `640` |
| **Expected cache reuse** | `~5–10%` (identical contexts) | `~5–15%` | `~5–15%` |
| **Gemini calls (incl. `+15%` retry)** | `~138` attempts | `~332` attempts | `~736` attempts |
| **Groq calls (incl. `+10%` retry)** | `~132` attempts | `~317` attempts | `~704` attempts |
| **Estimated Gemini total tokens** | `~335K` | `~800K` | `~1.78M` |
| **Estimated Groq total tokens** | `~381K` | `~914K` | `~2.03M` |
| **Est. quota days (`~180K` Groq TPD)** | **`~3` UTC days** | **`~5–6` UTC days** | **`~12` UTC days** |
| **Est. local CPU retrieval runtime** | `~4–6 min` (all `400` eval Qs) | `~4–6 min` | `~4–6 min` |
| **Est. storage (chunks + emb + FAISS + DB)** | `~250–350 MB` | `~300–400 MB` | `~350–500 MB` |
| **External API expenditure** | **`$0.00`** | **`$0.00`** | **`$0.00`** |

## 3. Quota Safety Notes
- Groq free-tier **TPD (`~200K`)** — not RPD — is the binding constraint for `openai/gpt-oss-120b` at
  `K=8` (`~3,173` tokens/judge call → `~55` calls/day safely under `180K` local TPD guard).
- All plans are fully resumable via SQLite `generation_cache`, `judge_cache`, and `api_usage_ledger`.
- **Recommended choice:** **Balanced Plan (`96` questions × `3` configs = `288` pairs, `~5–6` UTC days)**
  gives substantially tighter paper-clustered bootstrap CIs than `60` items while staying realistic
  on free-tier daily quotas.
- Retrieval-only Studies A–D run **100% locally on CPU** across all `400` eligible `frozen_eval`
  questions (`$0.00`, ~`15–20` min total including embedding `144` eval papers once per model).
