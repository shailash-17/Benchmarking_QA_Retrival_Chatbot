# BenchQA — Phase 7C-C (Option C) Protocol: Objective End-to-End Evaluation

> **Amendment Classification:** **Prospective Methodological Amendment (Pre-Execution)** — formally adopted **before** any frozen generation results are produced or observed.  
> **Selected Option:** **Option C** (Frozen Retrieval + Objective Answer-Quality Evaluation — **no automated faithfulness judging**).  
> **Faculty Approval Status:** **`PENDING`** *(no fabricated approval; Stage 2 live execution is hard-blocked until documented approval + explicit owner authorization are provided).*  
> **Stage 1 Live API Spend:** **`$0.00`** (`0` Gemini calls, `0` Groq calls).

---

## 1. Original Research Objectives
Evaluate how chunking strategy, sparse/dense/hybrid retrieval, embedding model, and Top-K affect (a) evidence retrieval, (b) objective answer quality, and (c) answer faithfulness validated against independent human annotations on a frozen 150–200 paper English NLP QASPER benchmark.

## 2. Completed Retrieval Benchmarking Objectives (Unchanged)
- Frozen benchmark `qasper_en_180_v1` (`06da352d…`, `180` papers, `594` Qs, `n = 400` primary retrieval-eligible eval Qs, `864` validated CPU indexes).
- Phase 7A (`10` primary configs, `28` config × K rows) + Phase 7A.1 (authoritative matched-token-budget amendment at `1024/2048/3072`).

## 3. Historical Faithfulness Evaluation Experiments (Preserved)
All prior development experiments (`G0 K=5`, `G1 K=5`, `G3 K=8/K=10`, `P7B2 K=8`), `110` cached judge responses, prompt versions (`v1` `a74d8435…`, `v2` `0ae4ff7b…`, `v3` `648f8954…`), and validation reports (`K=5 v1–v3`, `K=8 v1`, `Supervised v1`) are preserved untouched.

## 4. Human Annotation Independence Limitations
Across all four historical validation rounds (`K=5 G0/G1`, `K=8`, `Supervised v1`), both evaluator submissions contained **`24/24` byte-identical free-text comments** (`mean_seq_sim = 1.0000`), and `Supervised v1` recorded `supervisor_initials = "N/A"`. Independent human ground truth has **not** been established.

## 5. Judge Reliability Findings
`faithfulness_judge_v1` remains **`INCONCLUSIVE` (provisional)**:
- In `Supervised v1` (`n = 16` valid substantive, excluding `2` abstention slips), face-value agreement triggered Reject thresholds (substantive exact `0.6250`, binary exact `0.6875`, binary κ `0.3103`, Macro F1 `0.3942`).
- Rationale inspection revealed faithfulness-vs-completeness confusion (`2` items), abstention semantic slips (`2` items), terse Yes/No nuance (`3` items), and `2` items where the judge cited real text contradicting unverified human comments.

## 6. Rationale for Selecting Option C
Without independently validated judge reliability, claiming validated automated faithfulness scores on the frozen evaluation set would be scientifically indefensible. Option C delivers a rigorous, reproducible retrieval + objective QA + abstention + citation-integrity study using **zero** unvalidated automated judging.

## 7. Revised Final Evaluation Metrics (`frozen_eval`, `96` Qs × `3` Configs)
- **Retrieval:** Recall@8, MRR@8, char-weighted evidence coverage, context tokens (`within_paper`, `fixed_size v1.1.0`, `K=8`: BM25, MiniLM Dense, Hybrid RRF).
- **Answer Quality:** Normalized Exact Match, Token F1, Yes/No accuracy, answer-type-specific EM/F1 (multi-reference max scoring preserved).
- **Abstention Behavior:** Answerable abstention rate, unanswerable abstention rate, overall abstention rate, substantive coverage (gold answerability ≠ context sufficiency).
- **Citation Integrity:** Citation ID validity, citation completeness, invalid/missing counts, `>=1` valid citation (does **not** establish factual entailment).
- **Efficiency:** Input/output/total tokens, historical live vs cache latency, search-only latency, retries, spend.
- **Faithfulness Metrics:** Explicitly **`NOT_EVALUATED`** (`null`, never `0`).

## 8. Deferred / Removed Objectives
Automated substantive faithfulness, supported-answer coverage, judge-based abstention appropriateness, and human-validated faithfulness claims on `frozen_eval` are **deferred** to future work with live-supervised independent annotators.

## 9. Scientific Limitations
1. Objective EM/Token F1 penalize valid paraphrases and cannot detect subtle hallucinations.
2. High retrieval recall does not prove factual answer correctness.
3. Citation validity proves only chunk membership in the prompt, not claim entailment.
4. Multiple comparisons across `C1/C2/C3` are unadjusted; intervals spanning zero do not support superiority claims.
5. `96`-question subset yields moderately wide CIs (`±8–12 pp`).

## 10. Required Approvals Before Stage 2
1. **Faculty mentor approval JSON** (`faculty_approval_status: "APPROVED"`, `selected_option: "Option_C"`, `approved_by` populated). **Current status: `PENDING`.**
2. **Project-owner live quota re-verification** in Google AI Studio (`gemini-3.5-flash-lite`, free tier, billing disabled, `<= 10 RPM`, `<= 200K TPM`, `<= 450 RPD`, max `332` attempts incl. retries).
3. **Explicit `--authorize-live` flag** supplied by the project owner.

## 11. Exact Implemented CLI Commands
```powershell
# 1. Offline preflight (Stage 1 — zero API calls; writes 7 prep manifests)
.venv\Scripts\benchqa.exe phase7c-option-c --mode preflight

# 2. Offline dry run (verifies cache hits/misses without calling Gemini)
.venv\Scripts\benchqa.exe phase7c-option-c --mode dry-run

# 3. Authorized Stage 2 live run (BLOCKED without BOTH flags below)
.venv\Scripts\benchqa.exe phase7c-option-c --mode run --authorize-live --faculty-approval-file path\to\faculty_approval.json --max-attempts 332 --rpd-limit 450

# 4. Integrity verification
.venv\Scripts\benchqa.exe validate-benchmark
.venv\Scripts\benchqa.exe validate-indexes --eval-deep
```

## 12. Dashboard Integration Plan (Post-Execution)
When Stage 2 completes, extend `GET /api/experiments/phase7c` to serve `artifacts/frozen_generation_phase7c_option_c/` while leaving `benchqa_dashboard_v1.json` (Phase 8A) untouched. Display EM, Token F1, answer-type breakdown, abstention rates, citation integrity, 7-category gap chart, paired CIs, token/latency stats, and **explicit `NOT EVALUATED` badges** (never `0%`) for all faithfulness metrics, keeping historical `dev` judge audits visually separated.
