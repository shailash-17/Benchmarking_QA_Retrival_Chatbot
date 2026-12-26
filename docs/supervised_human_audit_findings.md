# BenchQA — Phase 7B.4: Supervised Human Audit Findings (`v1`)

> **Final Judge Reliability Classification:** **`D. INCONCLUSIVE`** *(AND multiple pre-registered substantive Reject thresholds were triggered on the enriched challenge set.)*  
> **Provenance Status:** **`PROVENANCE_ANOMALY_FLAGGED`** (`24/24` byte-identical free-text comments, `2/2` identical `unsupported_claims`, `supervisor_initials = "N/A"`).  
> **Faculty Mentor Review:** **`pending`** | **Phase 7C Auto-Authorized:** **`false`**  
> **New API Calls / Expenditure:** **`0` / `$0.00`**

---

## 1. Submitted Workbooks & Strict Validation

| Evaluator | Filename | Size (bytes) | SHA-256 | Schema Errors / Warnings |
| --- | --- | ---: | --- | --- |
| `evaluator_01` | `supervised_evaluator_01_filled.xlsx` | `81,893` | `a4a708d2319bdaf34855ad809fe10c4c322379e8ce57c8c49cebab554a5d8869` | `0 / 0` |
| `evaluator_02` | `supervised_evaluator_02_filled.xlsx` | `81,981` | `9772ffab6c909ea8dd5e25479d461d78abbe7e0ceae9c735646212e7e9ba040e` | `0 / 0` |

- Byte-identical backups preserved under `artifacts/supervised_human_audit_results_v1/raw_backups/`.
- All `3` sheets present (`Independence_Declaration`, `Instructions_and_Calibration`, `Blind_Worksheet`); all `24` unique `SUP_` items (`24` unique `question_id`s, `18` unique `dev` papers, `0` `frozen_eval` overlap) passed strict validation (`48/48` valid human annotations).
- Original blank `.xlsx` files were renamed in place during submission; all protected columns (`A–I`) were verified byte-identically against immutable cached `dev` generation/chunk artifacts and `private/supervised_item_map_private.jsonl`.

## 2. Independence & Provenance Audit

- **Declarations:** Both evaluators marked **`7/7 YES`** and `date_completed = 2026-12-26`, **both entered `supervisor_initials = "N/A"`**, and both had identical `additional_notes`: `"Evaluated strictly against supplied_evidence_text in Blind_Worksheet."`
- **Pairwise text duplication:**
  - Exact free-text comment matches: **`24 / 24`** (normalized `24 / 24`, mean sequence similarity **`1.0000`**, mean token Jaccard **`1.0000`**).
  - `unsupported_claims` exact matches: **`2 / 2`** (mean similarity **`1.0000`**).
  - Display orders differed between the two workbooks as exported.
- **Provenance finding:** **`PROVENANCE_ANOMALY_FLAGGED`**. Neither identical comments nor signed declarations alone conclusively prove or disprove independence without verified live session supervision records; because `supervisor_initials` is `"N/A"` and free text is byte-identical across all 24 items, independence **cannot** be treated as established.

## 3. Human–Human Agreement (`n = 16` Substantive, `n = 8` Abstained)

| Metric | Value | Notes |
| --- | ---: | --- |
| Substantive exact agreement | **`1.0000`** (`16/16`) | Paper-clustered 95% CI `[1.0000, 1.0000]` (`13` papers) |
| Cohen's κ / Linear κ / Quad. κ | **`1.0000 / 1.0000 / 1.0000`** | Reflects identical submissions (flag: provenance anomaly) |
| Binary exact / κ | **`1.0000 / 1.0000`** | `supported: 14`, `partially_supported: 1`, `unsupported: 1` |
| Abstention exact / κ | **`1.0000`** (`8/8`) / `undefined` | Single-class `True: 8/8` |

## 4. Human–Judge Agreement (`faithfulness_judge_v1` Valid Pool: `n = 22`)

*(Both audited abstention slips `SUP_4B14770622` / `73e83c54` and `SUP_9AB5447188` / `71e4ba4e` are **excluded** from valid agreement metrics and analyzed separately below. Because `evaluator_01` and `evaluator_02` submitted identical labels, E1, E2, and Consensus metrics are identical; `0` items excluded for HH disagreement.)*

| Metric | Value | 95% Paper-Clustered CI |
| --- | ---: | --- |
| Substantive exact agreement (`n = 16`, `13` papers) | **`0.6250`** (`10/16`) | `[0.3750, 0.8667]` |
| Substantive Cohen's κ | **`0.2195`** | — |
| Linear / Quadratic Weighted κ (`score` `0–2`) | **`0.3191 / 0.3962`** | — |
| Binary (`supported` vs `not_fully_supported`) exact | **`0.6875`** (`11/16`) | `[0.4706, 0.8750]` |
| Binary Cohen's κ | **`0.3103`** | — |
| Reference-supported Macro F1 (`3` classes) | **`0.3942`** | — |
| Union-of-observed-classes Macro F1 sensitivity | **`0.3942`** (`Δ = 0.0000`) | — |
| Abstention-appropriateness exact (`n = 6`, `4` papers) | **`0.8333`** (`5/6`) | `[0.2500, 1.0000]` |
| Abstention-appropriateness Cohen's κ | **`0.0000`** | Single human class (`True: 6/6`) |

### Confusion Matrix (`rows = human consensus`, `cols = judge`, `n = 16`)
| Human \ Judge | `unsupported` | `partially_supported` | `supported` | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unsupported` | **`1`** | `0` | `0` | `1` | `0.2500` | `1.0000` | `0.4000` |
| `partially_supported` | `1` | **`0`** | `0` | `1` | `0.0000` | `0.0000` | `0.0000` |
| `supported` | `2` | `3` | **`9`** | `14` | `1.0000` | `0.6429` | `0.7826` |

## 5. Stratified Challenge-Set Results (Selection Bias Disclosed)

> **Mandatory Disclosure:** This challenge set intentionally oversamples rare `partially_supported` (`3/24 = 12.5%` vs `2.7%` pool) and substantive `unsupported` (`4/24 = 16.7%` vs `3.6%` pool) items plus `2` audited slips. Do **not** generalize raw exact agreement to natural `dev` or `frozen_eval` frequencies.

| Stratum | `n` | Human Label Dist. | Judge Raw Dist. | HH Match | HJ Valid Match |
| --- | ---: | --- | --- | ---: | ---: |
| `judge_unsupported_substantive` | `4` | `supported: 2, partial: 1, unsup: 1` | `unsupported: 4` | `4/4` | **`1/4`** |
| `judge_partially_supported` | `3` | `supported: 3` | `partially_supported: 3` | `3/3` | **`0/3`** |
| `audited_abstention_slip` | `2` | `True: 2` | `False: 2` (verdict `unsupported`, score `0`) | `2/2` | `0/0` (excluded) |
| `judge_supported_substantive` | `9` | `supported: 9` | `supported: 9` | `9/9` | **`9/9`** |
| `abstained_control` | `6` | `True: 6` | `True: 5, False: 1` | `6/6` | **`5/6`** |

## 6. Disagreement Analysis Summary (`9` Flagged Items)
*(Automated qualitative notes below are analysis only — NOT additional independent human judgments.)*
- **`2` semantic-consistency failures (excluded):** `SUP_4B14770622` (`73e83c54`) & `SUP_9AB5447188` (`71e4ba4e`) — generator abstained, raw judge emitted `verdict="unsupported", score=0, abstention_appropriate=False`. Both humans marked `True` (appropriate abstention).
- **`3` `judge_partially_supported` vs human `supported`:** `SUP_97A165606B` (ROUGE + human eval), `SUP_A10D48490A` (BERT transfer learning), `SUP_B85AD789EA` (SDNet CoQA `+1.6%` F1) — likely judge over-strictness / rubric nuance between paraphrase vs literal clause completeness.
- **`3` `judge_unsupported_substantive` vs human `supported`/`partially_supported`:** `SUP_0449EC164F` (`"Yes"`, human `partially_supported`), `SUP_593AB76409` (`"No"`, human `supported`), `SUP_BE1C24BC8C` (`"No"`, human `supported`) — all three are concise `G1_K5` Yes/No answers where judge penalized terse yes/no responses harder than humans did.
- **`1` `abstained_control` disagreement:** `SUP_650F7D94F1` (`8602160e`) — humans marked appropriate abstention (`True`), judge marked `False`.

Full item-level table: `artifacts/supervised_human_audit_results_v1/disagreement_report.csv`.

## 7. Pre-Registered Acceptance Policy Evaluation (Thresholds Unchanged)

| Criterion (`docs/phase7b1_k8_validation_protocol.md`) | Observed | Status |
| --- | ---: | --- |
| HH substantive exact `>= 0.80` / `>= 0.75` | `1.0000` (CI `[1.0, 1.0]`) | `PASS` *(provenance-flagged)* |
| HH binary κ `>= 0.60` | `1.0000` | `PASS` *(provenance-flagged)* |
| HJ consensus substantive exact `>= 0.80` | **`0.6250`** (CI `[0.375, 0.867]`) | **`FAIL`** |
| HJ consensus binary exact `>= 0.70` (Reject `< 0.70`) | **`0.6875`** (CI `[0.471, 0.875]`) | **`FAIL` (Reject trigger)** |
| HJ consensus binary κ `>= 0.60` / `>= 0.40` (Reject `< 0.40`) | **`0.3103`** | **`FAIL` (Reject trigger)** |
| HJ consensus Macro F1 `>= 0.60` (`>=2` classes) | **`0.3942`** (`3` classes) | **`FAIL`** |
| HJ `unsupported` recall `>= 0.50` (`support >= 3`) | `1.0000` (`support = 1`) | `NOT_EVALUABLE` |
| HJ consensus abstention-app exact `>= 0.80` | `0.8333` (CI `[0.25, 1.0]`) | `PASS` |
| Independent provenance clean & supervised | `PROVENANCE_ANOMALY_FLAGGED`, `supervisor = N/A` | **`INCONCLUSIVE_PROVENANCE`** |

- **Official Classification:** **`D. INCONCLUSIVE`** (blocked by unresolved provenance anomaly — **and** note that even if labels were accepted at face value, **`C. REJECTED — REFINEMENT REQUIRED`** would trigger due to binary exact `0.6875 < 0.70` and binary κ `0.3103 < 0.40` on the enriched challenge set, driven by judge false-positives / over-strictness on concise Yes/No and `partially_supported` items rather than missed hallucinations).
- **Phase 7C Readiness:** **NOT automatically authorized.** Recommend **faculty mentor review** to inspect the `9` disagreement rows in `disagreement_report.csv`, verify whether live supervised independent labeling will be scheduled, and decide whether to proceed with `faithfulness_judge_v1` (provisional) or calibrate a `v2` judge on a disjoint development sample.
