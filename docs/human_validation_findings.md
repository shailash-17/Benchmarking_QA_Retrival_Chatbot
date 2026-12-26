# BenchQA — Human Validation Findings & Audit Report (`v3` Final Review + `v1`/`v2` History)

> **Official Validation Status:** **SELF-REPORTED INDEPENDENT — UNRESOLVED PROVENANCE ANOMALY (NOT CONCLUSIVELY ESTABLISHED).**  
> **Schema Import Status (`v2`):** **PASSED (`96 / 96` imported strictly, `0` errors).**  
> **Corrected Statistical Review (`v3`):** **`artifacts/human_validation_results_v3/`** *(all `v1` and `v2` historical directories preserved untouched).*  
> **Zero human judgments altered. Zero live API calls (`\$0.00`). Judge `v2` NOT executed. Phase 7C NOT executed.**

---

## 0. `v3` Final Review — Independence Declaration, Provenance Checklist & Statistical Corrections

### 0.1 Self-Reported Independence vs. Observed Facts vs. Verified Facts
- **Self-reported (project owner contacted both annotators separately):** Both `annotator_01` and `annotator_02` stated they did not share information with each other while completing their worksheets.
- **Observed facts (verified byte-level):** Across all `24` G0 rows and `24` G1 rows, the **only** differing column between `annotator_01` and `annotator_02` is `annotator_id` (`0/24` label diffs, `24/24` exact free-text comment matches — including both newly edited `v2` comments and all 4 `unsupported_claims` strings).
- **Independently verified facts:** Schema compliance (`96/96` imported cleanly, `0` errors), immutable Columns A–H integrity, and raw evidence presence for the 4 abstention disagreements. **Annotator independence is NOT conclusively established.**

### 0.2 Remaining Provenance Confirmation Checklist (Unresolved — Zero Invented Explanations)
1. Did each annotator personally read every supplied scientific evidence excerpt?
2. Did each annotator independently assign every verdict and faithfulness score?
3. Did each annotator independently type every free-text comment and `unsupported_claims` entry?
4. Did each annotator refrain from consulting the other annotator's completed worksheets (including `v1`/`v2` revisions)?
5. Did each annotator refrain from consulting automated judge verdicts, rationales, or API outputs?
6. Did each annotator refrain from using AI tools to draft judgments or comments?
7. Were any shared comment templates, drafting scripts, or common source files used by both annotators?

### 0.3 `v3` Statistical Bug Fixes (`src/benchqa/validation/agreement.py` + Regression Tests)
- **`cohens_kappa()`:** Now checks `len(set(y_a) | set(y_b)) < 2` even when explicit multi-class `labels=` is passed, returning `defined=False, value=None, reason="single_observed_class_both_evaluators"` (exact agreement stays reported separately).
- **`confusion_matrix_and_classification()`:** Now sets **`f1 = 0.0`** whenever `support > 0` and `tp == 0` **even when `predicted == 0` (`precision = None`)**, preventing completely missed reference-supported classes from being silently dropped from `macro_f1`. Explicitly reports `macro_f1_classes_included`, `macro_f1_classes_excluded`, and `macro_f1_definition`.

### 0.4 Corrected `v3` vs. Historical `v2` Human–Judge Metrics

| Dataset | Metric | `v2` (Historical Buggy) | **`v3` (Corrected)** | Change / Explanation |
| --- | --- | ---: | ---: | --- |
| **G0** (`n=11` subst.) | `partially_supported` F1 (`sup=1, pred=0`) | `null` *(dropped!)* | **`0.0000`** | Included in Macro F1 |
| **G0** (`n=11` subst.) | **Macro F1** | `0.9524` *(1 class)* | **`0.4762`** *(`2` classes: `partially_supported`, `supported`; `unsupported` excl.)* | **`-0.4762`** |
| **G1** (`n=14` subst.) | `partially_supported` F1 (`sup=1, pred=0`) | `null` *(dropped!)* | **`0.0000`** | Included in Macro F1 |
| **G1** (`n=14` subst.) | **Macro F1** | `0.5952` *(2 classes)* | **`0.3968`** *(`3` classes: `unsupported`, `partially_supported`, `supported`)* | **`-0.1984`** |
| **G0** (`n=13` abst.) | HH abstention κ | `null` (`defined=False`) | `null` (`reason: single_observed_class_both_evaluators`) | Exact agreement `1.0000` reported separately |
| **G1** (`n=10` abst.) | HH abstention κ | `null` (`defined=False`) | `null` (`reason: single_observed_class_both_evaluators`) | Exact agreement `1.0000` reported separately |

### 0.5 Updated Final Judge Assessment (`v3`)
- **Recommendation (Hybrid Option 2 + Option 3):** **Retain `faithfulness_judge_v1` provisionally with explicit limitations** (do **not** approve it unqualifiedly and do **not** execute `faithfulness_judge_v2`), **while recommending a fresh small `K=8` independent human-validation audit sample** (plus provenance checklist resolution) before making strong validated claims about judge reliability.
- Key reasons: G0 exact `90.91%` vs. `κ=0.0` (single predicted class) and corrected Macro F1 **`0.4762`**; G1 exact `71.43%` vs. `κ=0.2821` / QWK `0.3259` and corrected Macro F1 **`0.3968`**; zero `partially_supported` judge predictions; small `K=5` validation sample vs. final `K=8`; severe class imbalance; and unresolved identical annotator submissions.

---

## 1. Latest `v2` Resubmitted Files (Byte-Identical Backups Saved)

| Dataset | Annotator | Filename | Size (B) | Modified (Local) | SHA-256 (Prefix) | Backup Match |
| --- | --- | --- | ---: | --- | --- | :---: |
| G0 | `annotator_01` | `g0_pilot_annotator_01_filled-v3.csv` | 156,282 | `2026-12-26T15:47:25` | `4c9ddf9618b06e39` | `True` |
| G0 | `annotator_02` | `g0_pilot_annotator_02_filled-v3.csv` | 156,282 | `2026-12-26T15:47:39` | `803dbf19f707b4dc` | `True` |
| G1 | `annotator_01` | `g1_challenge_annotator_01_filled-v2.csv` | 155,368 | `2026-12-26T15:48:29` | `65c7ff7bafde3c8b` | `True` |
| G1 | `annotator_02` | `g1_challenge_annotator_02_filled-v2.csv` | 155,368 | `2026-12-26T15:48:43` | `e4bf97f301fac422` | `True` |

*(Full 64-char SHA-256 hashes recorded in `artifacts/human_validation_results_v2/file_manifest.json`.)*

---

## 2. Changes Compared with Previous Rejected `v1` Submissions

| File | Changed Cells | Columns Updated |
| --- | ---: | --- |
| G0 (`a01`/`a02`) `filled-v3.csv` | `110` / file | `abstained` (24: lowercase), `human_verdict` (24: snake_case), `abstention_appropriate` (24: `true`/blank), `unsupported_claims` (24: free text / blank), `human_faithfulness_score` (13: blank on abstentions), `annotator_comments` (1: `HV_9BD0BDD5DE` shortened) |
| G1 (`a01`/`a02`) `filled-v2.csv` | `107` / file | `abstained` (24: lowercase), `human_verdict` (24: snake_case), `abstention_appropriate` (24: `true`/blank), `unsupported_claims` (24: free text / blank), `human_faithfulness_score` (10: blank on abstentions), `annotator_comments` (1: `HVG1_5DD4044E13` removed *"requested/"*) |

- **Semantic label changes vs. `v1`:** **`0`** — every verdict, substantive score, and abstention-appropriateness judgment remained identical to `v1` (`labels_semantically_identical_to_v1: true`).
- **Normalization required:** **None (`0` cells modified)** — all four files already matched the strict schema verbatim.

---

## 3. Strict Import & Annotator Independence Audit

- **Strict import (`import_human_annotations(..., strict=True)`):** **`96 / 96` imported (`0` errors, `0` skipped, `0` duplicates)**, separated under `artifacts/human_validation_results_v2/imported/G0/` and `artifacts/human_validation_results_v2/imported/G1/`.
- **Independence audit (`annotator_independence_audit.json`):**

| Dataset | Rows | Differing Columns | Verdict / Score / Abst. / Unsup. Diffs | Exact Comment Matches | Mean Comment Similarity | Status |
| --- | ---: | --- | :---: | :---: | ---: | --- |
| G0 | 24 | **`["annotator_id"]`** | `0 / 0 / 0 / 0` | **`24 / 24`** | **`1.0000`** | **QUESTIONABLE — GATE BLOCKED** |
| G1 | 24 | **`["annotator_id"]`** | `0 / 0 / 0 / 0` | **`24 / 24`** | **`1.0000`** | **QUESTIONABLE — GATE BLOCKED** |

> Even the newly edited comment strings (`HV_9BD0BDD5DE`, `HVG1_5DD4044E13`) and all free-text `unsupported_claims` descriptions are character-for-character identical between `annotator_01` and `annotator_02`. Do **not** assume independent double-annotation or certify `κ = 1.0000` without explicit confirmation from both evaluators (or a genuinely independent second-annotator pass).

---

## 4. Agreement Metrics (`v2` Strict-Imported; Flagged for Independence Limitation)

### 4.1 Human–Human Agreement *(FLAGGED: Questionable Independence)*
- **G0 (`n=11` substantive, `n=13` abstained):** exact `1.0000`, `κ = 1.0000`, LWK/QWK `1.0000`, abstention exact `1.0000` / `κ = 1.0000`.
- **G1 (`n=14` substantive, `n=10` abstained):** exact `1.0000`, `κ = 1.0000`, LWK/QWK `1.0000`, abstention exact `1.0000` / `κ = 1.0000`.

### 4.2 Human vs. `faithfulness_judge_v1` *(Annotator 01 & Annotator 02 yield identical metrics)*

| Metric | G0 Pilot (`n = 11` subst., `n = 13` abst.) | G1 Challenge (`n = 14` subst., `n = 10` abst.) |
| --- | :---: | :---: |
| Substantive exact agreement | **`0.9091`** (`10/11`, 95% CI `[0.7273, 1.0000]`) | **`0.7143`** (`10/14`, 95% CI `[0.4286, 0.9286]`) |
| Substantive Cohen's κ | `0.0000` *(single pred. class `supported`)* | **`0.2821`** |
| Linear / Quadratic Weighted κ | `0.0000` / `0.0000` | **`0.3099`** / **`0.3259`** |
| Binary (`supported` vs. `not_fully_supported`) | `0.9091`, `κ = 0.0000` | **`0.7857`** (`11/14`, CI `[0.5714, 1.0000]`), **`κ = 0.4324`** |
| Confusion Matrix (`rows=H, cols=J`, `[unsup, part, supp]`) | `[[0, 0, 0], [0, 0, 1], [0, 0, 10]]` | `[[1, 0, 1], [1, 0, 0], [2, 0, 9]]` |
| `unsupported` P / R / F1 (sup / pred) | `null / null / null` (`0 / 0`) | `0.2500 / 0.5000 / 0.3333` (`2 / 4`) |
| `partially_supported` P / R / F1 (sup / pred) | `null / 0.0000 / null` (`1 / 0`) | `null / 0.0000 / null` (`1 / 0`) |
| `supported` P / R / F1 (sup / pred) | `0.9091 / 1.0000 / 0.9524` (`10 / 11`) | `0.9000 / 0.8182 / 0.8571` (`11 / 10`) |
| Macro F1 (`defined classes`) | `0.9524` *(`1` defined class)* | `0.5952` *(`2` defined classes)* |
| Abstention appropriateness exact / κ | `0.7692` (`10/13`) / `0.0000` *(H all `True`)* | `0.8000` (`8/10`) / `0.0000` *(H all `True`)* |

*(Reminder: G1 is a challenge set — do NOT treat it as representative of the full benchmark.)*

---

## 5. Judge Reliability Assessment & Final Recommendation

- **Recommendation:** **Option 2 — Retain `faithfulness_judge_v1` with documented limitations, pending resolution of the annotator-independence blocker.** Do **not** execute `faithfulness_judge_v2`.
- **Strengths verified against raw supplied evidence:** Caught real evidence in **4 of 5 abstention disagreements** (`HV_8B1D03DAA8`/`HVG1_8B1D03DAA8` list `EXTENDED_Gender` & `EXTENDED_Dialect`; `HV_54F898DD8F` lists `Ritter` & `UMBC`; `HVG1_5DD4044E13` contains ROUGE `57.5`). Correctly distinguished factual support from malformed generator citation IDs on `HVG1_67E8DC6568`.
- **Observed weaknesses:** Missed 1 partial-support claim in G0 (`HV_9BD0BDD5DE`: *"entailment"* missing), made **zero** `partially_supported` predictions across both sets (binary tendency), and disagreed on 2 G1 strictness/reading cases (`HVG1_10F7BC1DDF`, `HVG1_D037D8F3A8`).
- **Key limitations:** **`K=5`** contexts (not final **`K=8`**), small samples (`n=11` / `n=14` substantive), severe class imbalance (`supported` dominates), G1 challenge-set bias, and **unverified annotator independence**.

---

## 6. Historical `v1` Audit Summary (Preserved)

Previous `v1` submission audit (`artifacts/human_validation_results_v1/`) rejected all 4 raw CSVs under strict validation (`14` errors/file G0, `11` errors/file G1) due to Excel `True`/`False`, Title Case `'Partially supported'`, `score='0'` on abstentions, and `abstention_appropriate='0'` on non-abstained rows, and flagged identical `annotator_01` vs. `annotator_02` files. All `v1` backups and diagnostic JSONs remain preserved unmodified.
