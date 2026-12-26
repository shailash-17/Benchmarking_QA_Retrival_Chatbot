# BenchQA — Supervised Independent Human Audit Design (Zero New API Calls)

> **Status:** **Design Ready for Faculty Review — NOT YET EXECUTED.**  
> **Zero new API calls (`\$0.00`). Zero `frozen_eval` questions. Zero fabricated answers or labels.**  
> **Purpose:** Replace unverified remote spreadsheet rounds with a **short, live-supervised, blind independent audit** drawing exclusively from the **`110` already-cached `dev` judgments** in SQLite (`data/benchqa.db`).

---

## 1. Available Cached `dev` Pool (`110` Unique Cached Judgments, Zero API Calls)

| Source Cohort (`dev` Only) | `supported` | `partially_supported` | `unsupported` | `abstained` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `G0_K5` (`qa_grounded_v1`, `K=5`) | 11 | 0 | 0 | 13 | 24 |
| `G1_K5` (`qa_concise_v2`, `K=5`) | 10 | 0 | 4 | 10 | 24 |
| `G3_K8` (`qa_grounded_v1`, `K=8`) | 14 | 0 | 0 | 10 | 24 |
| `G3_K10` (`qa_grounded_v1`, `K=10`) | 13 | 1 | 2 *(audit slips)* | 8 | 24 |
| `P7B2_K8` (`qa_grounded_v1`, `K=8`) | 14 | 2 | 0 | 8 | 24 |
| **Unique cached `cache_key` total** | **62** | **3** | **6** *(4 subst. + 2 slips)* | **39** | **110** |

---

## 2. Recommended Stratified Supervised Audit Sample (`n = 24` Items, `0` API Calls)

To ensure every faithfulness and abstention decision boundary is genuinely exercised without fabricating items:

| Stratum (Selected Offline Only; **Blind** to Raters) | Count | Source Pool |
| --- | ---: | --- |
| Judge-flagged substantive `unsupported` | **4** | All `4` `G1_K5` substantive `unsupported` items |
| Judge-flagged `partially_supported` | **3** | All `3` unique (`1` `G3_K10` + `2` `P7B2_K8`) |
| Audited abstention-labeling slips (`71e4ba4e`, `73e83c54`) | **2** | `G3_K10` (`abstained=true`, raw judge error check) |
| Substantive `supported` (stratified across `K=8`/`K=10`/`K=5`) | **9** | Prefer `G3_K8` + `P7B2_K8` + `G0_K5` (`seed=42`) |
| Abstained (`abstained=true`) | **6** | Stratified across `G3_K8` + `P7B2_K8` + `G0_K5` (`seed=42`) |
| **Total** | **24** | **`0` frozen eval items, `0` new API calls** |

*(Preserves all prior annotations untouched; exports fresh randomized blind IDs `SUP_...` with zero judge verdicts, prior human comments, or cohort tags.)*

---

## 3. Selection Bias & Scope Limitations (Mandatory Disclosure)
1. **Intentional enrichment (challenge-set bias):** Over-sampling rare `partially_supported` (`3/24 = 12.5%` vs. `3/110 = 2.7%` pool) and `unsupported` (`4/24 = 16.7%` vs. `4/110 = 3.6%`) items enables measuring recall/precision and avoids constant-class κ collapse, **but** makes raw exact agreement **non-representative** of the natural `dev` or `frozen_eval` distribution. Always report stratified confusion matrices and class-conditional metrics separately from overall proportions.
2. **Mixed retrieval/prompt provenance:** Includes `K=5` (`G1` concise), `K=8`, and `K=10` cached answers to obtain negative/boundary examples.

---

## 4. Practical Supervised Procedure (For Faculty Review, ~60–75 min)
1. **Recruit 2 independent evaluators** (e.g., faculty mentor + lab peer) who have **not** inspected `judge_results.jsonl`, prior comments, or disagreement reports.
2. **Separate timed session:** Place evaluators in separate rooms or separate scheduled video calls with screens shared to the session supervisor (no AI tools, no external papers, no shared docs).
3. **10-minute calibration on 3 non-overlapping toy examples** (drawn from `docs/annotation_guidelines.md`, covering: exact support, partial support w/ missing clause, and inappropriate abstention where evidence exists in a later chunk).
4. **45–50-minute blind labeling** (each evaluator reads every supplied excerpt, assigns verdict/score/abstention appropriateness, and speaks or types 1 sentence in their own words).
5. **Lock & timestamp immediately** on completion before any discussion or unblinding; save raw files byte-identically and compute `v3` corrected agreement metrics (reporting independent labels prior to optional adjudication).
