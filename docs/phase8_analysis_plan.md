# BenchQA — Phase 8 Research Analysis Plan (Immediate vs. Pending)

> **Principle:** Strictly separate **completed frozen retrieval findings** (`Phase 7A` + `7A.1`, ready NOW with zero API calls) from **pending end-to-end QA & faithfulness findings** (blocked until `Phase 7C` completes).

---

## Part A — Ready IMMEDIATELY (From Verified Frozen Retrieval Artifacts, `$0.00`)

All inputs exist on disk under `artifacts/frozen_retrieval_phase7a/` and `artifacts/frozen_retrieval_phase7a1_matched_budget/` (`n = 400` primary eligible questions / `144` papers + `70` retained undefined items):

1. **Chunking strategy comparison (`Study A`, fixed `K=8`):** Table + bar chart with 95% paper-clustered bootstrap CIs (`fixed_size` `0.8379` vs. `semantic` `0.7318` vs. `section_aware` `0.6782`) + mean context tokens (`2,001.6` vs. `1,307.2` vs. `1,411.9`).
2. **Matched-token-budget amendment (`Phase 7A.1`, `1024`/`2048`/`3072` tokens):** Before-vs-after `top_10`-cap truncation diagnostic, actual utilization curves (`~96–99%`), candidate exhaustion counts, and reversal plots (`semantic` leads Recall `0.9537` @ `3072`; `section_aware` leads char-weighted coverage `0.9059` @ `3072`).
3. **Retrieval algorithm comparison (`Study B`, `K=8`):** `BM25` (`0.7778` R, `0.4081` MRR) vs. `MiniLM Dense` (`0.8379` R, `0.5324` MRR) vs. `Hybrid RRF` (`0.8512` R, `0.5225` MRR, CI spans zero vs. Dense).
4. **Embedding model comparison (`Study C`, `K=8`):** `MiniLM` (`0.8379` R, `607.5s`, `95.6%` windowed) vs. `BGE-small` (`0.8334` R, `2,334.8s`, `0%` windowed) vs. `GTE-small` (`0.8109` R, `0.4801` MRR sig. lower, `1,019.3s`).
5. **Top-K trade-off curves (`Study D` + `28`-config extended grid):** Recall@K, MRR@K, coverage@K, and marginal Recall gain per `+1K` context tokens (`K=3,5,8,10`).
6. **Latency, compute & index-size efficiency Pareto plots:** Chunking time, doc embed time, search latency (`0.15–1.13 ms/Q`), peak RSS (`480 MB`), disk cache footprint (`93.7 MB`).
7. **Answer-type & per-paper distribution breakdowns:** `extractive (266)`, `abstractive (77)`, `yes_no (57)` (`answer_type_breakdowns_k8.json`).
8. **Publication-ready narrative & limitations:** Unadjusted multiple comparisons, MiniLM windowing, `70` undefined retrieval questions, `17–24` short papers at `3072` tokens.

*Recommended reusable module:* `src/benchqa/analysis/retrieval_summary.py` generating structured JSON + Markdown/CSV tables consumed directly by FastAPI (Phase 9) and React (Phase 10).

---

## Part B — Pending (Requires Phase 7C Completion + Final Judge Status)

- End-to-end `BM25` vs. `Dense FAISS` vs. `Hybrid RRF` QA accuracy (`Exact Match`, `Token F1`, normalized `yes_no`).
- Retrieval-to-answer correctness & faithfulness gap analysis across all `96` unique papers.
- Provisional automated judge faithfulness (`supported`, `partially_supported`, `unsupported`, `abstained`, `abstention_appropriateness`, citation validity/completeness).
- Final configuration ranking using the pre-registered tie-break hierarchy (`docs/final_experiment_protocol.md`).
- Supervised human-judge agreement update (if Task 2 supervised audit is executed).
