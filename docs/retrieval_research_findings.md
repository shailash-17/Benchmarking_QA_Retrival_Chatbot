# BenchQA — Frozen Retrieval Research Findings (Phase 7A & 7A.1)

> **Status:** Complete (CPU-only, offline, **\$0.00** external API spend).  
> **Benchmark:** `qasper_en_180_v1` frozen evaluation split (`144` papers, `470` total questions: **`400` primary retrieval-eligible** + **`70` retained undefined**, never treated as zero).  
> **Manifest SHA-256:** `06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`  
> **Locked baseline:** `fixed_size v1.1.0` + `sentence-transformers/all-MiniLM-L6-v2` + exact `FAISS IndexFlatIP` + `within_paper` scope + `K = 8`.  
> **Statistical method:** Paired paper-clustered bootstrap 95% confidence intervals (`2,000` resamples, `seed = 42`, `144` papers, `400` questions).  
> **Multiple-comparison disclosure:** All confidence intervals are **unadjusted marginal 95% intervals** (no Bonferroni/Holm family-wise correction applied). Findings near interval boundaries should be interpreted cautiously.

---

## 1. Pre-Registered Phase 7A vs. Post-Execution Phase 7A.1 Amendment

To maintain strict research integrity, this report explicitly separates:

1. **Pre-registered Phase 7A results** (`artifacts/frozen_retrieval_phase7a/`, commit `0d3d3af`):
   - All **10** primary single-factor controlled study configurations (Studies A–D).
   - All **28** extended configuration × Top-K (`K ∈ {3, 5, 8, 10}`) combinations.
   - Original `matched_token_budget` comparison (which used ranked lists capped at `top_10`).
2. **Post-execution methodological amendment — Phase 7A.1** (`artifacts/frozen_retrieval_phase7a1_matched_budget/`, commit `70a0bee`):
   - **Disclosed limitation:** Capping candidate lists at `top_10` caused shorter chunking strategies (`section_aware`, `semantic`) to exhaust all 10 chunks before reaching the `2048` and `3072` nominal token budgets (`57.73%` and `53.27%` mean utilization at `3072`).
   - **Correction (candidate-depth truncation only):** Recomputed full within-paper exact FAISS rankings (`depth = len(paper_chunks)`) reusing identical pinned MiniLM embeddings, FAISS indexes, tie-breaking, reference tokenizer, and whole-chunk packing rules. **470/470** questions × all **3** strategies reproduced the original `top_10` prefix with **`0` mismatches**.
   - **Not pre-registered:** Phase 7A.1 is reported transparently as a post-execution amendment; original Phase 7A artifacts remain unmodified.
   - **Pre-registered Phase 7C lock unchanged:** The locked `96`-question Balanced generation plan (`BM25`, `Dense FAISS`, `Hybrid RRF` with `fixed_size v1.1.0`, `K = 8`) is **not** altered by Phase 7A.1.

---

## 2. Study A — Chunking Comparison (`MiniLM`, `Dense FAISS`, Fixed `K = 8`)

*Pre-registered primary analysis (`n = 400`, `144` papers).*

| Strategy | Chunks (Eval) | Mean / Median Chunk Tok. | Mean Ctx. Tok. @ `K=8` | Recall@8 | MRR@8 | Char-Wtd Cov@8 | Hit@50% Cov@8 | Recall Δ vs. `fixed_size` [95% CI] | MRR Δ vs. `fixed_size` [95% CI] | Cov Δ vs. `fixed_size` [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `fixed_size` *(baseline)* | 3,352 | 251.2 / 256.0 | 2,001.6 | **0.8379** | **0.5324** | **0.7526** | **0.7598** | — | — | — |
| `section_aware` | 4,224 | 175.6 / 181.0 | 1,411.9 | 0.6782 | 0.4227 | 0.6734 | 0.6782 | `-0.1597 [-0.1996, -0.1211]` | `-0.1097 [-0.1465, -0.0736]` | `-0.0792 [-0.1157, -0.0419]` |
| `semantic` | 4,896 | 151.0 / 116.5 | 1,307.2 | 0.7318 | 0.4494 | 0.6153 | 0.6289 | `-0.1061 [-0.1440, -0.0721]` | `-0.0829 [-0.1221, -0.0418]` | `-0.1373 [-0.1735, -0.1003]` |

- **Chunk-size confounding at fixed `K=8`:** At `K=8`, `fixed_size` significantly beats both `section_aware` and `semantic` on Recall@8, MRR@8, and char-weighted coverage (all 95% CIs strictly below zero). However, `fixed_size` supplies **2,001.6 tokens/query** vs. **1,411.9** (`-29.5%`) for `section_aware` and **1,307.2** (`-34.7%`) for `semantic`. Comparing strategies at equal `K` strongly confounds chunking quality with raw context budget.

---

## 3. Matched-Context-Token-Budget Comparison (Original vs. Corrected Amendment)

*All metrics on `n = 400` primary eligible questions, `144` papers, MiniLM reference tokenizer, whole-chunk packing (no truncation).*

### 3.1 Original (`top_10`-Capped, Phase 7A) vs. Corrected (Full-Depth, Phase 7A.1)

| Strategy | Budget | Orig. Recall (`top_10`) | **Corr. Recall (Full)** | Orig. Cov (`top_10`) | **Corr. Cov (Full)** | Orig. Util. | **Corr. Util.** | Corr. Chunks | Exh. / Budget-Stop / Insuff. Papers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_size` | 1024 | 0.6310 | 0.6310 | 0.5215 | 0.5215 | 97.51% | 97.51% | 4.00 | 0 / 400 / 0 |
| `section_aware` | 1024 | 0.5806 | 0.5833 | 0.5738 | **0.5768** | 94.79% | 97.54% | 6.50 | 0 / 400 / 0 |
| `semantic` | 1024 | 0.6446 | **0.6539** | 0.5347 | 0.5453 | 94.34% | 98.50% | 7.62 | 0 / 400 / 0 |
| `fixed_size` | 2048 | 0.8379 | 0.8379 | 0.7526 | 0.7526 | 97.74% | 97.74% | 8.00 | 2 / 398 / 2 |
| `section_aware` | 2048 | 0.7418 | 0.7949 | 0.7381 | **0.7917** | 84.76% | 98.43% | 12.07 | 13 / 387 / 6 |
| `semantic` | 2048 | 0.7741 | **0.8491** | 0.6714 | 0.7581 | 76.84% | 98.88% | 13.50 | 13 / 387 / 6 |
| `fixed_size` | 3072 | 0.8873 | 0.9266 | 0.8169 | 0.8602 | 81.23% | 96.29% | 11.81 | 45 / 355 / 17 |
| `section_aware` | 3072 | 0.7471 | 0.9091 | 0.7433 | **0.9059** | 57.73% | 95.84% | 17.25 | 60 / 340 / 24 |
| `semantic` | 3072 | 0.7778 | **0.9537** | 0.6796 | 0.8979 | 53.27% | 96.18% | 19.30 | 60 / 340 / 24 |

### 3.2 Corrected Paired Bootstrap 95% CIs (Phase 7A.1 Amendment)

| Budget | Pair (`A − B`) | Supplied-Context Recall Δ [95% CI] | Char-Weighted Coverage Δ [95% CI] |
| ---: | --- | --- | --- |
| 1024 | `section_aware − fixed_size` | `-0.0477 [-0.0916, -0.0066]` | `+0.0554 [+0.0172, +0.0926]` |
| 1024 | `semantic − fixed_size` | `+0.0229 [-0.0244, +0.0684]` *(CI spans 0)* | `+0.0238 [-0.0160, +0.0635]` *(CI spans 0)* |
| 1024 | `semantic − section_aware` | `+0.0706 [+0.0309, +0.1138]` | `-0.0316 [-0.0704, +0.0100]` *(CI spans 0)* |
| 2048 | `section_aware − fixed_size` | `-0.0430 [-0.0782, -0.0100]` | `+0.0391 [+0.0069, +0.0706]` |
| 2048 | `semantic − fixed_size` | `+0.0111 [-0.0186, +0.0403]` *(CI spans 0)* | `+0.0055 [-0.0240, +0.0386]` *(CI spans 0)* |
| 2048 | `semantic − section_aware` | `+0.0542 [+0.0273, +0.0841]` | `-0.0337 [-0.0629, -0.0013]` |
| 3072 | `section_aware − fixed_size` | `-0.0175 [-0.0438, +0.0073]` *(CI spans 0)* | `+0.0457 [+0.0215, +0.0706]` |
| 3072 | `semantic − fixed_size` | `+0.0271 [+0.0078, +0.0459]` | `+0.0377 [+0.0150, +0.0613]` |
| 3072 | `semantic − section_aware` | `+0.0446 [+0.0193, +0.0712]` | `-0.0080 [-0.0285, +0.0122]` *(CI spans 0)* |

### 3.3 Why Each Strategy Leads on Its Respective Metric

- **`fixed_size` leads at fixed `K=8`:** Simply because each chunk is ~251 tokens (`2,001.6` tokens supplied at `K=8` vs. `1,411.9` and `1,307.2`), delivering 42–53% more raw context per slot.
- **`semantic` leads observed matched-budget paragraph Recall (`0.6539` / `0.8491` / `0.9537`):** Finer-grained, topic-coherent units (mean `151.0` tokens, median `116.5`) let the retriever pack **`1.64–1.91×` more distinct chunks** into the same token budget (`7.62` / `13.50` / `19.30` chunks), increasing the probability of hitting at least part of each gold paragraph. At `1024` and `2048`, the difference over `fixed_size` is **not** statistically significant (CIs include zero); at `3072`, the unadjusted 95% CI excludes zero (`+0.0271 [+0.0078, +0.0459]`).
- **`section_aware` leads observed matched-budget char-weighted coverage (`0.5768` / `0.7917` / `0.9059`):** Respecting natural section and paragraph boundaries avoids fragmenting gold paragraphs across disconnected chunks; once a relevant section chunk is retrieved, it tends to cover a higher fraction of the gold paragraph's characters. Unadjusted 95% CIs vs. `fixed_size` are strictly positive at all three budgets (`+0.0554`, `+0.0391`, `+0.0457`).

---

## 4. Study B — Retrieval Algorithm Comparison (`fixed_size v1.1.0`, `K = 8`)

*Pre-registered primary analysis (`n = 400`, `144` papers).*

| Method | Embeddings | Mean Ctx. Tok. | Recall@8 | MRR@8 | Char-Wtd Cov@8 | Latency (ms/Q) | Recall Δ vs. `dense` [95% CI] | MRR Δ vs. `dense` [95% CI] | Cov Δ vs. `dense` [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `bm25` | None | 2,019.1 | 0.7778 | 0.4081 | 0.6881 | 0.2561 | `-0.0601 [-0.1062, -0.0123]` | `-0.1243 [-0.1694, -0.0803]` | `-0.0645 [-0.1123, -0.0167]` |
| `dense` *(baseline)* | MiniLM | 2,001.6 | 0.8379 | **0.5324** | 0.7526 | **0.1995** | — | — | — |
| `hybrid_rrf` (`k=60`) | MiniLM | 2,016.1 | **0.8512** | 0.5225 | **0.7670** | 1.1267 | `+0.0133 [-0.0184, +0.0446]` *(CI spans 0)* | `-0.0099 [-0.0432, +0.0231]` *(CI spans 0)* | `+0.0145 [-0.0182, +0.0467]` *(CI spans 0)* |

- `BM25` performs **significantly worse** than `MiniLM Dense FAISS` across all three metrics (unadjusted 95% CIs strictly negative), especially on ranking precision (`MRR@8`: `-0.1243`).
- `Hybrid RRF` achieves the highest observed `Recall@8` (**`0.8512`**) and coverage (**`0.7670`**), and reaches **`0.9087`** Recall at `K=10` (extended table), but its differences vs. `Dense FAISS` at `K=8` are **not statistically significant** (all three CIs span zero).

---

## 5. Study C — Embedding Model Comparison (`fixed_size v1.1.0`, `Dense FAISS`, `K = 8`)

*Pre-registered primary analysis (`n = 400`, `144` papers). All three models produce 384-d L2-normalized vectors.*

| Model | Windowed Chunks / 3,352 | Recall@8 | MRR@8 | Char-Wtd Cov@8 | Doc Embed Time (s) | Recall Δ vs. `minilm` [95% CI] | MRR Δ vs. `minilm` [95% CI] | Cov Δ vs. `minilm` [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `minilm_l6_v2` *(baseline)* | 3,204 (95.6%) | **0.8379** | **0.5324** | **0.7526** | **607.5** | — | — | — |
| `bge_small_en_v1_5` | 0 (0.0%) | 0.8334 | 0.5222 | 0.7485 | 2,334.8 | `-0.0045 [-0.0405, +0.0321]` *(CI spans 0)* | `-0.0102 [-0.0475, +0.0289]` *(CI spans 0)* | `-0.0041 [-0.0396, +0.0328]` *(CI spans 0)* |
| `gte_small` | 0 (0.0%) | 0.8109 | 0.4801 | 0.7241 | 1,019.3 | `-0.0271 [-0.0618, +0.0071]` *(CI spans 0)* | **`-0.0522 [-0.0900, -0.0177]`** | `-0.0285 [-0.0623, +0.0046]` *(CI spans 0)* |

- `BGE-small` is **statistically indistinguishable** from `MiniLM` (all CIs span zero) while requiring **`3.84×` longer CPU embedding time** (`2,334.8s` vs. `607.5s`). However, note that `BGE-small` required zero token windowing (512-token context) and scored highest on `abstractive` questions (`0.8597` Recall@8 vs. `0.7874` for `MiniLM`, see `answer_type_breakdowns_k8.json`).
- `GTE-small` trails `MiniLM` significantly on **`MRR@8`** (`-0.0522 [-0.0900, -0.0177]`); its Recall@8 and coverage CIs span zero.

---

## 6. Study D — Top-K Comparison (`fixed_size v1.1.0`, `MiniLM`, `Dense FAISS`)

*Pre-registered primary analysis (`n = 400`, `144` papers).*

| `K` | Mean Ctx. Tok. | Mean Chunks | Recall@K | MRR@K | Char-Wtd Cov@K | Hit@50% Cov@K | Marginal Recall Gain / +1k Tok. |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 748.5 | 3.00 | 0.5538 | 0.4838 | 0.4511 | 0.4744 | — |
| 5 | 1,248.6 | 5.00 | 0.6768 | 0.5121 | 0.5705 | 0.5875 | `+0.246` |
| 8 *(baseline)* | 2,001.6 | 8.00 | 0.8379 | 0.5324 | 0.7526 | 0.7598 | `+0.214` |
| 10 | 2,495.3 | 9.96 | **0.8873** | **0.5363** | **0.8169** | **0.8241** | `+0.100` |

- Moving `K: 3 → 5 → 8` produces large recall and coverage gains (`+0.2841` Recall@K, `+0.3015` coverage). Moving `K: 8 → 10` adds `+0.0494` Recall@K for `+493.7` tokens/query (`+0.0039` MRR@K), approaching diminishing returns while increasing downstream LLM token consumption by ~25%.
- Across the extended **28** configuration × `K` matrix (`extended_28_comparison.csv`), the highest observed Recall@10 is **`fixed_size + MiniLM + hybrid_rrf` at `K=10` (`0.9087`)**, followed by **`fixed_size + MiniLM + dense` at `K=10` (`0.8873`)** and **`bge_small` at `K=10` (`0.8859`)**.

---

## 7. Computational Costs & Cache Reproducibility

- **Hardware & safety:** CPU-only (`2` threads, batch size `16`), sequential model loading, zero GPU/CUDA packages, **\$0.00** API spend.
- **Phase 7A chunking (`144` papers, `100%` char & paragraph coverage, `0` errors/warnings):**
  - `fixed_size`: `30.48s` (`3,352` chunks) | `section_aware`: `22.77s` (`4,224` chunks) | `semantic`: `687.56s` (`4,896` chunks).
- **Phase 7A embeddings & indexing:**
  - `BM25` build: **`0.93s`** (`0` embeddings).
  - `MiniLM` doc embeds: `fixed_size` `607.5s` (`3,204/3,352` windowed), `section_aware` `429.5s` (`399/4,224` windowed), `semantic` `578.1s` (`965/4,896` windowed); queries `13.4s`.
  - `BGE-small` doc embeds: `2,334.8s` (`0` windowed); queries `11.8s`.
  - `GTE-small` doc embeds: `1,019.3s` (`0` windowed); queries `9.6s`.
  - Each FAISS index build (`144` papers): `0.54–0.58s`.
  - Total Phase 7A wall clock: **`5,047.76s` (`1h 24m 08s`)**, peak RSS **`479.98 MB`**.
- **Phase 7A.1 amendment & deep validation:**
  - Initial run: `~70s`, peak RSS `437.87 MB`; replay: **`48.4s`**, peak RSS `405.35 MB` (`3/3` cache hits, byte-identical SHA-256 hashes).
  - Deep index validation (`720` FAISS + `144` BM25): **`1.27s` CLI** (`0` errors).
- **Storage footprint (eval):** `chunking_eval_v1_1/` `22.46 MB`, `embeddings_eval/` `31.94 MB`, `indexes_eval/` `29.52 MB`, `retrieval_eval/` `2.25 MB`, `frozen_retrieval_phase7a/` `5.11 MB`, `frozen_retrieval_phase7a1_matched_budget/` `2.43 MB` (**`93.71 MB`** total).
- **Cache reproducibility:** Phase 7A replay hit `7/7` caches in `54.64s` with exact match; Phase 7A.1 replay hit `3/3` caches in `48.4s` with exact SHA-256 match (`corrected_csv` `1e8eae2f94e618b0bf2f62efcff938ef7812d4e1a0bfcdf82120e3dad150f2ff`, `corrected_bootstrap_json` `022ebdcfb662ce3c6c3da9c5ee87f1d111939aa93f9ce7296fd7b620b8c48421`).

---

## 8. Practical Configuration Recommendations & Research Limitations

### Recommendations (Evidence-Based, Retrieval Stage Only)
1. **Do NOT select chunkers using fixed `K` alone.** Always compare chunking strategies under **matched token budgets** with full candidate depth.
2. **Tight CPU compute / zero-model baseline:** `BM25` (`0.93s` build, no embeddings), accepting a `-0.060` Recall@8 and `-0.124` MRR@8 penalty vs. `MiniLM` dense.
3. **Best CPU speed-to-retrieval default (`K=8` fixed-slot):** `fixed_size v1.1.0` + `MiniLM` + `Dense FAISS` (`0.8379` Recall@8, `0.5324` MRR@8, `0.20 ms/Q` search).
4. **Equal-token-budget deployment (when prompt budget is fixed rather than chunk count):**
   - Prioritize **`semantic`** chunking when **hitting at least one chunk from each gold paragraph** matters most (`0.9537` Recall @ `3072` tokens; requires ~`11.5 min` eval chunking).
   - Prioritize **`section_aware`** chunking when **preserving complete, contiguous gold paragraph text** matters most (`0.9059` char-weighted coverage @ `3072` tokens; `22.8s` chunking).
5. **Pre-registered Phase 7C end-to-end test:** Retain the locked `BM25` vs. `Dense FAISS` vs. `Hybrid RRF` (`fixed_size v1.1.0`, `K=8`) comparison on the `96`-question subset so end-to-end faithfulness tests whether retrieval differences translate into answer accuracy and groundedness.

### Research Limitations
1. **Unadjusted multiple comparisons:** Marginals 95% CIs are not corrected for family-wise error across 6 primary + 9 amended pairwise comparisons.
2. **MiniLM windowing (`256`-token limit):** `95.6%` of `fixed_size` eval chunks required token-safe windowing + token-weighted mean pooling (unlike `BGE-small`/`GTE-small`, which have 512-token windows).
3. **Single dataset & scope:** Results cover English NLP papers in QASPER under `within_paper` retrieval; cross-paper retrieval and non-NLP domains may behave differently.
4. **70 undefined retrieval items:** Questions without paragraph-level gold evidence (e.g., unanswerable, figure/table-only) are tracked separately and excluded from Recall/MRR denominators.
5. **Insufficient total paper content at high budgets:** At `3072` tokens, `17`–`24` papers contain fewer than `3072` total tokens across the entire paper, capping maximum achievable utilization at `~96%`.
6. **Retrieval metrics ≠ QA faithfulness:** High paragraph Recall does not guarantee concise, accurate, or faithful generated answers; Phase 7C (pending human validation) measures that gap directly.
