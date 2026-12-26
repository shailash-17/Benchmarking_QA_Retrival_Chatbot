# BenchQA — `K=8` Human Validation Findings (`Phase 7B.3`)

> **Separate from historical `K=5` reports:** Prior `G0`, `G1`, and `v1`/`v2`/`v3` audits remain preserved untouched under `docs/human_validation_findings.md` and `artifacts/human_validation_results_v{1,2,3}/`.  
> **New `K=8` artifacts:** `artifacts/human_validation_k8_results_v1/`  
> **Recommendation:** **`D. INCONCLUSIVE`** *(faculty mentor review `pending`; Phase 7C NOT automatically authorized).*  
> **Zero new live API calls (`\$0.00`). Zero submitted human labels modified.**

---

## 1. Submitted Workbooks & Strict Import

| Annotator | File | Size (B) | SHA-256 (Prefix) | Protected | Leaks | Strict Import | Distribution |
| --- | --- | ---: | --- | :---: | :---: | :---: | --- |
| `annotator_01` | `annotator_01_filled.xlsx` | 84,550 | `d7504d078646cf21` | `True` | `[]` | `24/24` (`0` err) | `supported: 16`, `abstained: 8` |
| `annotator_02` | `annotator_02_filled.xlsx` | 84,743 | `9267430baa326c1e` | `True` | `[]` | `24/24` (`0` err) | `supported: 16`, `abstained: 8` |

## 2. Independence & Provenance Anomaly
- Aligned by `annotation_item_id` (independently shuffled display order).
- `exact_verdict_matches`: `24/24` | `exact_score_matches`: `24/24` | `abstention_app_matches`: `8/8`.
- **`exact_comment_matches`: `24/24` (`normalized`: `24/24`, mean & max similarity: `1.0000`).**
- No evaluator independence declarations were provided or invented; automated checks cannot conclusively establish or refute independence.

## 3. Agreement Summary (Corrected `v3` Statistics)
- **Human–Human (`n=16` subst., `n=8` abst.):** exact `1.0000`; Cohen's κ / LWK / QWK / binary κ / abstention κ all **`null` (`defined=False`, `single_observed_class_both_evaluators` / zero denominator)**.
- **Human–Judge (`annotator_01` & `annotator_02` identical; `consensus_subset` = `24/24`, `0` HH disagreements excluded):**
  - Substantive (`n=16`): exact **`0.8750`** (`14/16`, 95% CI `[0.6875, 1.0000]`), binary exact **`0.8750`** (`14/16`), κ / LWK / QWK / binary κ = **`0.0000`** *(constant human reference `supported = 16/16`)*.
  - Confusion matrix (`rows=H, cols=J`, `[unsup, part, supp]`): `[[0, 0, 0], [0, 0, 0], [0, 2, 14]]`.
  - Per-class P / R / F1: `unsupported`: `null / null / null` (`sup=0`), `partially_supported`: `0.0000 / null / null` (`sup=0, pred=2`), `supported`: `1.0000 / 0.8750 / 0.9333` (`sup=16, pred=14`). Macro F1 = `0.9333` *(`1` defined reference-supported class only: `supported`; `unsupported` & `partially_supported` excluded due to `support=0`)*.
  - **Separately Labeled Sensitivity Analysis — Union-of-Observed-Classes Macro F1 (`macro_f1_sensitivity.json`):** Over the union of observed reference & predicted classes (`{"supported", "partially_supported"}`, `2` classes), assigning `F1 = 0.0000` to `partially_supported` (`tp=0, fp=2, fn=0`) yields **Union Macro F1 = `0.4667`** (`(0.9333 + 0.0000) / 2`, Δ = `-0.4666`). This sensitivity metric does **not** replace the historical reference-supported Macro F1 or pre-registered acceptance policy. *(For `G0` and `G1`, union equals reference-supported classes, so Macro F1 remains `0.4762` and `0.3968`, respectively.)*
  - Abstention appropriateness (`n=8`): exact **`0.7500`** (`6/8`), κ = **`0.0000`** *(constant human reference `True = 8/8`)*.

## 4. Disagreement Evidence Check (`4 / 24` Items)
1. **`HVK8_4DD5DFF55D` (abstained):** Evidence contains `present disease`, `medications`, `allergies`, `past disease` — **evidence supports judge** (`aa=False`).
2. **`HVK8_746A4C3BDC` (abstained):** Evidence contains `cross-covariance`, `connectivity`, `electrodes` — **evidence supports judge** (`aa=False`).
3. **`HVK8_F2C90E34A0` (substantive):** Evidence contains `BERT`, `re-implemented`, NOT `off-the-shelf`; answer claimed *"rather than using off-the-shelf NLP systems"* — **evidence supports judge** (`partially_supported`).
4. **`HVK8_2ADAD59587` (substantive):** Answer's CoQA F1 claim is factually supported (`CoQA: True`, `76.6: True`); judge penalized completeness/relevance (*"other datasets"* unanswered) — **rubric boundary edge case**.

## 5. Pre-Registered Acceptance Policy Outcome
- **Recommendation:** **`D. INCONCLUSIVE`** (details in `artifacts/human_validation_k8_results_v1/acceptance_policy_evaluation.json`).
- **Practical path forward for owner/mentor decision:** Because repeated provenance anomalies and constant human reference classes make a fifth small `dev` pilot low-yield, discuss with the faculty mentor whether to (a) authorize **Phase 7C** retaining `faithfulness_judge_v1` **explicitly as an unvalidated/provisional automated judge with documented limitations** (citing raw evidence checks), OR (b) conduct a **live supervised / separate-rater** validation sample with explicit provenance verification first.
