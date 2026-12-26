# BenchQA — Faculty Mentor Review Brief (`Phase 7B.5`)

> **Purpose:** Concise decision brief summarizing completed scientific work, unresolved human-validation & judge-reliability limitations, refined candidate rubric, and three research completion pathways prior to authorizing **Phase 7C** (`frozen_eval` end-to-end generation & judging).  
> **Current Spend:** **`$0.00`** (free tier only) | **Live AI calls in Phase 7B.5:** **`0`** | **Default judge status:** **`INCONCLUSIVE` (provisional)**

---

## 1. Research Objective & Completed Work
BenchQA benchmarks retrieval-augmented scientific-paper QA on a frozen, reproducible **180-paper English NLP QASPER benchmark** (`qasper_en_180_v1`, SHA-256 `06da352d…`, `36` dev / `144` frozen eval papers, `594` Qs, `770` annotations, `n = 400` primary retrieval-eligible eval Qs, `864` validated CPU indexes).

**Completed & Verified Milestones (`main` @ `c8d6a7b`):**
- **Module 1 (Phases 1–6.3):** Dataset ingestion, frozen split, `3` chunking strategies (`v1.1.0`), `3` CPU embedding models (`all-MiniLM-L6-v2`, `bge-small-en-v1.5`, `gte-small`), BM25/FAISS/Hybrid RRF retrieval, Gemini `gemini-3.5-flash-lite` generation (`qa_grounded_v1`), independent Groq `openai/gpt-oss-120b` judge (`faithfulness_judge_v1`), strict semantic validator (`v1.1.0`), SQLite caching (`119` gen / `110` judge).
- **Module 2 Retrieval Benchmark (Phases 7A & 7A.1):** Complete frozen eval (`n = 400`, `144` papers, `2,000`-resample paper-clustered bootstrap CIs).
- **Module 3 Analysis & Platform (Phases 8A–10.2):** Reproducible offline analysis pipeline (`12` native SVG charts, `benchqa_dashboard_v1.json`), FastAPI backend (`v0.9.0`, `17` endpoints), React + Vite + Tailwind + Recharts dashboard (`v0.10.0`, `8` Chrome-verified views, `0` npm vulnerabilities across prod & dev).

## 2. Headline Frozen Retrieval Findings (`n = 400`, `144` Papers)
- **Fixed `K = 8` (Phase 7A):** `Hybrid RRF` (`0.8512` R@8) ≈ `MiniLM Dense` (`0.8379` R@8, `Δ = +1.33 pp`, CI `[-1.84, +4.46]`, **spans zero** — not statistically superior) > `BM25` (`0.7778` R@8, `Δ = -6.01 pp`, CI `[-10.62, -1.23]`). `BGE-small` matched `MiniLM` (`-0.45 pp`); `GTE-small` trailed MRR@8 (`-5.22 pp`).
- **Matched Token Budget Amendment (Phase 7A.1, post-execution amendment removing `top_10` truncation):** Equal chunk count confounded fixed-`K` results because `fixed_size` chunks delivered `~42–53%` more tokens than shorter strategies. Once equalized at `1024 / 2048 / 3072` tokens:
  - **`semantic` leads paragraph Recall:** `0.6539 / 0.8491 / 0.9537`
  - **`section_aware` leads char-weighted coverage:** `0.5768 / 0.7917 / 0.9059`

## 3. Human Validation History & Recurring Provenance Anomaly
| Round (`dev` only) | `n` (subst. / abst.) | Exact Comment Match | Subst. Exact HJ | Binary κ / Macro F1 | Outcome |
| --- | :---: | :---: | :---: | :---: | --- |
| `K=5 G0 v3` | `11 / 13` | `24/24` identical | `0.9091` | `0.0 / 0.4762` | Self-reported indep.; unverified |
| `K=5 G1 challenge v3` | `14 / 10` | `24/24` identical | `0.7143` | `0.4324 / 0.3968` | Challenge-set bias; unverified |
| `K=8 fresh v1` (7B.3) | `16 / 8` | `24/24` identical | `0.8750` | `0.0 / 0.9333` *(union `0.4667`)* | **`INCONCLUSIVE`** (1 human class) |
| `Supervised v1` (7B.4) | `16 / 6` valid *(+2 slips)* | **`24/24` identical** | **`0.6250`** | **`0.3103 / 0.3942`** | **`D. INCONCLUSIVE`** *(Reject triggers)* |

**Recurring provenance limitation:** Across *all four* rounds, both evaluator submissions contained `24/24` byte-identical free-text comments (`mean_seq_sim = 1.0000`). In Phase 7B.4, both declarations checked `7/7 YES` while entering `supervisor_initials = "N/A"`. Accordingly, human independence has **not** been established, and Phase 7B.4 labels cannot be treated as unquestionable ground truth.

## 4. Actual Judge Failure Modes Found in Phase 7B.4 (`9` Flagged Items)
Reviewing the cached judge rationales directly (without inventing new human labels) reveals **four concrete, fixable failure modes**:
1. **Faithfulness vs. completeness/relevance confusion (`2` items):** On `SUP_97A165606B` (ROUGE + human eval) and `SUP_B85AD789EA` (SDNet CoQA `+1.6%` F1), the judge explicitly admitted the stated facts were **supported** by the excerpts, yet downgraded them to `partially_supported` because the answer omitted other possible details/clauses.
2. **Abstention semantic-consistency slips (`2` items, excluded):** On `SUP_4B14770622` (`73e83c54`) and `SUP_9AB5447188` (`71e4ba4e`), the judge argued abstaining was inappropriate, yet emitted `verdict="unsupported", score=0` instead of `verdict="abstained", score=null`.
3. **Terse Yes/No & closed- vs open-world negation nuance (`2–3` items):** `SUP_0449EC164F` (compound Yes/No: coreference supported, entailment absent), `SUP_593AB76409` (`"No"` on Twitter-only dataset), and `SUP_A10D48490A` (implicit contrast on fine-tuning BERT vs off-the-shelf NLP).
4. **Evidence-verification disagreements where judge cited real text (`2` items):** On `SUP_BE1C24BC8C` (judge quoted downstream-task mentions contradicting `"No"`) and `SUP_650F7D94F1` (judge named 3 specific datasets in the excerpts), the cached judge cited verifiable excerpt evidence that contradicted the submitted human comments — underscoring why **truly live-supervised adjudication** is needed.

## 5. Refined Judge Prompt Candidates (Offline — Not Executed)
- **`faithfulness_judge_v1`** *(active default, hash `a74d8435…`)*: preserved unchanged.
- **`faithfulness_judge_v2`** *(prior abstention-fix candidate, hash `0ae4ff7b…`)*: preserved unchanged; enforces `abstained: true → verdict="abstained", score=null`, but does **not** address completeness confusion or short Yes/No calibration.
- **`faithfulness_judge_v3`** *(new offline candidate, `faithfulness_rubric_v2`, hash `648f8954…`)*: adds explicit separation of **faithfulness vs completeness/relevance/correctness**, accepts supported paraphrases, prevents brevity penalties on short Yes/No answers, defines compound Yes/No partial entailment, defines material factual claims, distinguishes explicit contradictions from silence, and retains `v2` abstention isolation, verbatim chunk-ID checks, strict JSON schema, and zero gold leakage.

## 6. Disjoint Validation Feasibility (`dev` Pool Only)
- Out of `124` `dev` questions, `48` have been used in prior pilots, leaving **`76` completely unused `dev` questions across `28` papers** (`0` overlap with `frozen_eval`):
  - `extractive: 65`, `yes_no: 7`, `abstractive: 3`, `unanswerable: 1` (`67` primary retrieval-eligible).
- **Constraint:** Because only `1` unused `unanswerable` and `3` unused `abstractive` questions remain in `dev`, a *purely disjoint* fresh validation pilot cannot balance all 4 answer types evenly (e.g., max `13` extractive / `7` yes-no / `3` abstractive / `1` unanswerable = `24` Qs). Disclose this skew explicitly if Option A is chosen.

## 7. Three Research Completion Pathways (Decision Matrix)

| Dimension | **Option A: Validate Refined Judge (`v3`) First** | **Option B: Proceed with Provisional `v1` Judge** | **Option C: Objective QA + Retrieval Only** |
| --- | --- | --- | --- |
| **Scientific Validity** | **Highest** (addresses rubric flaws + verifies independence) | **Moderate / Exploratory** (known judge biases disclosed) | **High for retrieval & EM/F1**; no automated faithfulness claim |
| **Human Effort** | `2` truly independent, live-supervised raters (`~75 min`) | Faculty approval memo + disclosure only | Minimal (faculty review of final report) |
| **Est. New API Calls** | `~24` Gemini + `~24` Groq (pilot) **+** `288` + `288` (7C) = **`~312` each** (+10–15% retries) | **`288` Gemini + `288` Groq** (`0` extra pilot) | **`288` Gemini + `0` Groq** |
| **Est. Free-Tier Days** | `~7–8` UTC days (Groq TPD binding: `~55/day`) | `~6` UTC days (Groq TPD binding) | `~2–4` UTC days (`Gemini` only) |
| **Cost** | **`$0.00`** | **`$0.00`** | **`$0.00`** |
| **Final Report Impact** | Strongest defensible end-to-end RAG benchmark | Reports exploratory faithfulness w/ explicit caveats | Complete retrieval + EM/F1 + abstention study; faithfulness deferred |
| **Remaining Limitations** | Disjoint `dev` pool lacks `unanswerable`/`abstractive` balance (`n=24` wide CIs) | `v1` completeness confusion + unverified human validation | No automated hallucination scoring |
| **Approvals Needed** | Faculty approval of `v3` rubric + live-supervised raters + `~312` call budget | Written faculty approval to treat `v1` as exploratory | Project-owner + faculty sign-off on scoped report |

## 8. Specific Decisions Required from Faculty Mentor
1. **Select completion pathway:** **Option A**, **Option B**, or **Option C**?
2. **If Option A:** Confirm two live-supervised independent human evaluators (with recorded supervisor initials & non-shared workspaces), approve `faithfulness_judge_v3` rubric wording, and confirm whether to amend `unanswerable` sampling for the disjoint `dev` pool.
3. **Authorize Phase 7C execution scope & budget:** Confirm `96` frozen Qs × `3` retrieval configs (`288` calls, `$0.00` free tier) only *after* pathway approval.
4. **Confirm public-release framing:** Confirm disclosure wording for the historical `INCONCLUSIVE` validation rounds and the Phase 7A.1 post-execution matched-budget amendment.
