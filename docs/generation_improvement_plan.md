# BenchQA — Development-Only Generation-Quality Improvement Plan

> **Status:** **G1 & G3 (`K=5`, `K=8`, `K=10`) complete (`dev` only).** G1b, G2, G4, G5 NOT executed.  
> **Baseline preserved:** `qa_grounded_v1` (`artifacts/generation_pilot_dev/`, `gemini-3.5-flash-lite`, `fixed_size v1.1.0`, `minilm_l6_v2`, dense FAISS `K=5`, `max_input_context_tokens=4096`).

## 0b. Phase 6.2 Measured G3 Results (`qa_grounded_v1`, `K=5` vs. `K=8` vs. `K=10`, `n = 24` `dev`)

| Metric | G0 (`K=5`) | G3-K8 (`K=8`) | G3-K10 (`K=10`) |
| --- | :---: | :---: | :---: |
| Raw & Supplied Recall@K (`n=20`) | `0.6000` | `0.8500` | `0.9500` |
| MRR@K (`n=20`) | `0.4642` | `0.4951` | `0.5062` |
| Mean context tokens (`0` packing drops) | `1,781.5` | `2,663.8` | `3,220.3` |
| Exact Match (`n=20`) | `0.0000` | `0.0000` | `0.0000` |
| Token F1 (`n=20`) | `0.1275` | `0.1700` | `0.1776` |
| Answerable abstention (`n=20`) | `10/20` (`50%`) | `8/20` (`40%`) | `7/20` (`35%`) |
| Unanswerable abstention (`n=4`) | `3/4` (`75%`) | `2/4` (`50%`) | `3/4` (`75%`) |
| Citation completeness (substantive) | `11/11` (`100%`) | `13/14` (`92.86%`) | `13/14` (`92.86%`) |
| Substantive judge faithfulness (`0–2` / `0–1`) | `2.0000` / `1.0000` (`n=11`) | `2.0000` / `1.0000` (`n=14`) | `1.9286` / `0.9643` (`n=14`) |
| Supported coverage (all `24`) | `11/24` (`45.83%`) | `14/24` (`58.33%`) | `13/24` (`54.17%`) |
| Partially supported / Unsupported (substantive) | `0` / `0` | `0` / `0` | `1` / `0` *(2 abst. invalid_semantic excluded)* |
| Valid abstention appropriateness | `10/13` (`76.9%`) | `5/10` (`50.0%`) | `6/8` (`75.0%`)* |

*\*Under strict Phase 6.3 `v1.1.0` validation, `71e4ba4e` and `73e83c54` are excluded as `invalid_semantic` (`22/24` valid evaluation completeness). See [judge_reliability_audit.md](judge_reliability_audit.md) and [final_experiment_protocol.md](final_experiment_protocol.md).*

## 0. Completed G1 Measured Results (`qa_grounded_v1` vs. `qa_concise_v2`, `n = 24` `dev`)

| Metric | G0 (`qa_grounded_v1`) | G1 (`qa_concise_v2`) | Δ (G1 − G0) |
| --- | :---: | :---: | :---: |
| Exact Match (`n=20`) | `0.0000` | `0.1000` | `+0.1000` (95% CI `[0.0000, +0.2632]`) |
| Token F1 (`n=20`) | `0.1275` | `0.2493` | `+0.1217` (95% CI `[-0.0175, +0.3089]`) |
| Mean answer words (substantive) | `42.82` (`n=11`) | `20.00` (`n=14`) | `-21.50` paired (`n=10`, CI `[-28.67, -15.40]`) |
| Answerable abstention (`n=20`) | `10/20` (`50%`) | `7/20` (`35%`) | `-15 pp` |
| Unanswerable abstention (`n=4`) | `3/4` (`75%`) | `3/4` (`75%`) | `0 pp` |
| Citation validity (substantive) | `11/11` (`100%`) | `12/14` (`85.71%`) | `-14.29 pp` |
| Judge faithfulness (substantive) | `2.0000` (`11/11`) | `1.4286` (`10/14` sup, `4/14` unsup) | `-0.4000` paired (`n=10`) |
| Supported coverage (all `24`) | `11/24` (`45.83%`) | `10/24` (`41.67%`) | `-4.17 pp` |

**Key takeaway:** Concise formatting halved verbosity and doubled lexical F1, **but** pushed the model to emit forced bare `"No"` answers / unsupported claims on `4` items and cite invalid chunk IDs on `2` items. Do **not** blindly optimize EM/F1 without faithfulness & citation checks. Human validation remains **PENDING**.

## 1. Motivation from Phase 5 Pilot Observations

On the 24-question `dev` pilot (`20` answerable, `4` unanswerable), the `qa_grounded_v1` baseline achieved:

- **Exact Match:** `0.0000` (`n=20`)
- **Token F1:** `0.1275` (`extractive`: `0.2802` n=7, `abstractive`: `0.0670` n=7, `yes_no`: `0.0200` n=6)
- **Answerable abstention:** `10/20` (`50%`) — notably, `5` of these `10` abstentions occurred even when `Recall@5 >= 0.50` (`retrieved_but_abstained`)
- **Unanswerable abstention:** `3/4` (`75%`)
- **Citation validity:** `24/24` (`100%` overall; `11/11` non-abstained, `13/13` abstained)

Low lexical EM/F1 does **not** automatically indicate unfaithfulness (verbose sentences or paraphrases penalize SQuAD-style EM/F1 heavily), and high answerable abstention (`50%`) directly suppresses both EM and F1.

## 2. Single-Factor Controlled Development Matrix

Each experiment changes **exactly one factor** while locking the remaining configuration (`corpus`, `dev` pilot question IDs, `seed=42`, generator `gemini-3.5-flash-lite`, `temperature=0.0`, `max_output_tokens=512`). Never tune on `frozen_eval`.

| Exp ID | Varied Factor | Levels | Locked Controls | Hypothesis & Metrics |
| --- | --- | --- | --- | --- |
| **G1** | Prompt formatting (`prompt_version`) | `qa_grounded_v1` (baseline) vs. `qa_concise_v2` (explicit short span/yes-no formatting without adding external knowledge) | `fixed_size v1.1.0`, `minilm_l6_v2`, dense `K=5`, `4096` ctx | Raise EM/F1 on `yes_no` & `extractive` while preserving faithfulness & abstention precision |
| **G2** | Abstention calibration (`prompt_version`) | `qa_concise_v2` vs. `qa_calibrated_abst_v3` (instruct to answer when excerpt provides partial/direct evidence rather than abstaining over-cautiously) | Same as G1 | Reduce `retrieved_but_abstained` without hurting unanswerable abstention rate |
| **G3** | Retrieval depth (`top_k`) | `K=5` vs. `K=8` vs. `K=10` | Winning prompt from G1/G2, `fixed_size v1.1.0`, `minilm_l6_v2`, dense FAISS | Improve evidence coverage for missed answerable questions; track token-cost trade-off |
| **G4** | Retrieval method | `dense` (FAISS) vs. `hybrid` (RRF, `k=60`) | Same chunker, embedding, `K`, prompt | Test lexical recall boost for acronyms/numbers/dataset names |
| **G5** | Equal context-token budget | `max_input_context_tokens=2048` vs. `3072` vs. `4096` | Same chunker, retriever, prompt | Separate chunk-count effects from raw evidence-token budget effects |

## 3. Evaluation & Gate Before `frozen_eval`

For every development arm, measure and report:
1. Retrieval: `Recall@K`, `MRR@K`, character-coverage-weighted `Recall@K`, `supplied_context_gold_coverage`.
2. Answer quality: `EM`, `Token F1` (overall and per answer type), answerable vs. unanswerable abstention rates.
3. Grounding: Citation validity (non-abstained vs. abstained denominators separately) + independent Groq judge faithfulness (`mean_score_0_to_2`, verdict distribution, abstention appropriateness) — **only after** human–judge agreement is verified.
4. Cost & latency: exact provider token usage, request counts, and separate live vs. cached latency.

**Mandatory rule:** Freeze the winning configuration strictly on `dev` before executing any experiment on the 144-paper `frozen_eval` split. Obtain explicit user approval before running additional Gemini/Groq API batches.
