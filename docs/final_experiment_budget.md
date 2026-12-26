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

## 3. Selected Balanced Plan (`96` Qs × `3` Configs = `288` Pairs) — Provider-Specific Breakdown

Configurations: `BM25` (no embeddings), `Dense FAISS (MiniLM)`, `Hybrid RRF (k=60, MiniLM)`, all
`fixed_size v1.1.0`, `K=8`, `qa_grounded_v1`, `faithfulness_judge_v1` (pending human validation).

| Metric | Google Gemini (`gemini-3.5-flash-lite`) | Groq (`openai/gpt-oss-120b`) |
| --- | :---: | :---: |
| **Unique items (before cache reuse)** | `288` | `288` |
| **Expected identical-context cache reuse** | `~5–15%` (`~245–274` live) | `~5–15%` (`~245–274` live) |
| **Observed retry allowance** | `+15%` (Phase 6.2 `503`: `~8%`) → `~332` max calls | `+10%` (Phase 6.2 conn: `~2%`) → `~317` max calls |
| **Est. input tokens (288 items)** | `~768,960` (`2,670`/item) | `~830,304` (`2,883`/item) |
| **Est. output tokens (288 items)** | `~31,392` (`109`/item) | `~83,520` (`290`/item) |
| **Est. total tokens (288 items)** | `~800,352` | `~913,824` |
| **Verified live vs. estimated quotas** | *Model availability verified live; RPM/RPD/TPM dynamic in AI Studio (`https://aistudio.google.com/rate-limit`)* | *Model active verified live; typical free tier ~`8K` TPM / ~`200K` TPD (verify in Groq Console → Limits)* |
| **Binding pacing constraint** | RPM / RPD (client pacing: `5 RPM`) | **TPD (`~180K` local guard / `~55` calls/day) & TPM (`7K`)** |
| **Estimated execution days** | `~2–4` UTC days *(verify RPD in AI Studio)* | **`~5–6` UTC days** (`~55` calls/day @ `3,173` tok/call) |
| **External API expenditure** | **`$0.00`** | **`$0.00`** |

## 4. Quota Safety Notes
- All runs remain 100% resumable via SQLite `generation_cache`, `judge_cache`, and `api_usage_ledger`.
- **Paid billing is strictly prohibited (`$0.00`).**
- Retrieval-only Studies A–D run **100% locally on CPU** across all `400` eligible `frozen_eval`
  questions (`$0.00`, ~`15–20` min total including embedding `144` eval papers once per model).
