# BenchQA Evaluation Protocol (Phase 1)

This document defines the exact Phase 1 retrieval and answer quality metrics implemented in
[metrics.py](../src/benchqa/evaluation/metrics.py) and evidence-mapping rules implemented in
[builder.py](../src/benchqa/corpus/builder.py).

## 1. Core Distinction: Answer Agreement vs. Faithfulness

- **Evidence Recall@K & MRR** measure whether the retriever surfaces the gold supporting paragraphs
  annotated in QASPER.
- **Exact Match (EM) & Token-level F1** measure surface lexical agreement between a candidate answer
  and human-authored reference answers.
- **Faithfulness** (whether a generated answer's claims are actually grounded in the retrieved
  context) is **NOT** measured by QASPER reference answers, EM, or F1. It will be evaluated in
  Phase 2 via an independent LLM-as-judge validated against genuine human annotations.

## 2. Text Normalization

Before computing EM or Token F1, strings pass through `normalize_text`:

1. Convert to lowercase.
2. Remove ASCII punctuation (`string.punctuation`).
3. Remove English articles (`a`, `an`, `the`) as whole words.
4. Collapse consecutive whitespace to a single space and strip leading/trailing spaces.

## 3. Evidence-to-Paragraph Mapping (QASPER)

Every canonical paper preserves:
- Abstract paragraph ID: `<paper_id>::abs::0`
- Body paragraph IDs: `<paper_id>::s<section_index>::p<paragraph_index>`

Each annotated `evidence` and `highlighted_evidence` string is mapped deterministically in order:

1. `matched_non_paragraph_marker` — matches QASPER figure/table markers (e.g., `FLOAT SELECTED:`).
   Retains `matched_paragraph_ids = []` so float references are accounted for honestly.
2. `matched_exact` — unique stripped exact match against a paragraph.
3. `matched_normalized` — unique exact match after lowercasing, punctuation stripping, and
   whitespace normalization.
4. `matched_substring` — unique substring match (guarded to normalized length >= 15 chars).
5. `matched_normalized` (token containment fallback) — unique paragraph whose token set contains
   >= 80% of the evidence tokens (requires >= 5 evidence tokens).
6. `matched_section_header` — exact normalized match against a section title (not a paragraph).
   Retains `matched_paragraph_ids = []`.
7. `ambiguous` — multiple equally strong paragraph matches (all candidates recorded).
8. `unmatched` — no match found (recorded explicitly for auditability).

## 4. Evidence Retrieval Metrics

Let `G` be the set of unique gold paragraph IDs derived from `evidence` (not `highlighted_evidence`)
across a question's annotations, and let `top_k` be the top-`K` retrieved chunks ordered by
`(rank, chunk_id)`.

- **Evidence Recall@K:**
  $$\text{Recall@K} = \frac{\left|\left(\bigcup_{c \in \text{top}_K} \text{paragraphs}(c)\right) \cap G\right|}{|G|}$$
  Set union guarantees overlapping chunks **never double-count** a gold paragraph.
- **Mean Reciprocal Rank (MRR):**
  Find the smallest 1-indexed position $r$ (within `top_k` when `k` is set) such that
  $\text{paragraphs}(c_r) \cap G \neq \emptyset$. Return $1/r$, or $0$ if no hit occurs.
- **Undefined case:** If `G` is empty (e.g., unanswerable questions or float-only/section-header
  evidence), both metrics return `MetricResult(value=None, defined=False, reason="no_gold_evidence")`
  and are counted separately by `aggregate_metrics`.

## 5. Answer Quality Metrics

- **Exact Match (EM):** `1.0` if `normalize_text(prediction) == normalize_text(ref)` for any valid
  reference candidate across human annotations, else `0.0`.
- **Token-level F1:** Multiset (bag-of-words) overlap F1 maximized across all valid human reference
  candidates:
  $$P = \frac{|T_p \cap T_r|}{|T_p|}, \quad R = \frac{|T_p \cap T_r|}{|T_r|}, \quad F_1 = \frac{2PR}{P+R}$$
- **Multiple human annotations:** Multi-span extractive answers within a single annotation are
  joined with spaces; EM and Token F1 take the **maximum** score across annotators (matching
  standard QASPER/SQuAD evaluation).
- **Unanswerable questions:** Evaluated separately for abstention behavior; `exact_match` and
  `token_f1` return `MetricResult(value=None, defined=False, reason="unanswerable_question")`.

## 6. Partial-Paragraph Evidence Coverage Extension (Phase 2)

Phase 1 binary paragraph-ID `Recall@K` and `MRR` in `src/benchqa/evaluation/metrics.py` remain
**unchanged**. Because a chunk containing a tiny fragment of a long paragraph should not
automatically be conflated with retrieving the whole gold paragraph, Phase 2 adds a separate
diagnostic helper `compute_paragraph_evidence_coverage` in
[validation.py](../src/benchqa/chunking/validation.py).

For every gold paragraph $p \in G$, it merges the character intervals
`[para_char_start, para_char_end)` from all retrieved chunks' `source_spans` and reports the
union fraction of paragraph characters actually covered ($\in [0, 1]$). Phase 3 development
retrieval evaluations report **both** standard paragraph-ID `Recall@K`/`MRR@K` and
coverage-weighted / coverage-threshold (`>= 0.50`) `Recall@K` side by side, alongside context
token counts to account for differing chunk lengths across Top-K comparisons.

## 7. Token-Safe Embedding Windowing Policy (Phase 3)

Because `sentence-transformers/all-MiniLM-L6-v2` has `max_seq_length = 256` (including special
tokens) while `section_aware` and `semantic` chunks can reach up to `384` tokens, inputs exceeding
the model's content budget (`max_seq_length - 2 - prefix_tokens`) are split into overlapping
character-offset windows (`window_overlap_tokens = 32`), embedded individually on CPU, combined via
**token-weighted mean pooling**, and L2-normalized.

Limitations of pooled window embeddings: cross-window token attention is not modeled, and tokens
inside overlap zones contribute proportionally to each window they appear in. Every source token
is guaranteed to be represented in at least one window (`all_tokens_covered == True`).

## 8. Multi-Embedding Statistical Comparison Protocol (Phase 4)

To compare embedding models fairly on identical `fixed_size` `v1.1.0` chunks (`within_paper`,
FAISS CPU `IndexFlatIP`):

- **Model-intrinsic preprocessing:** Each model uses its verified tokenizer, `max_seq_length`,
  native pooling (`mean_tokens` vs. `cls_token`), and official query/document instruction prefixes
  (`configs/embedding_models.yaml`). `native_pooling` is explicitly distinguished from cross-window
  aggregation (`token_weighted_mean`).
- **CPU precision:** Checkpoints stored in `float16` (e.g., `thenlper/gte-small`) are losslessly
  upcast to `float32` on CPU (`~7.6×` faster inference vs. emulated CPU FP16, `max_diff ≈ 1.6e-4`).
- **Cluster bootstrap confidence intervals:** Because multiple questions belong to the same paper,
  pairwise model comparisons (`model_b - model_a`) resample **papers** with replacement
  (`bootstrap_resamples = 2000`, `confidence_level = 0.95`, `seed = 42`) and report question-level
  `improved / unchanged / worsened` counts alongside the 95% CI.
- **Context token reporting:** Retrieved context token counts use the common reference tokenizer
  (`all-MiniLM-L6-v2` from chunking); model-specific total input tokens are reported separately.
- **Latency separation:** Search-only FAISS latency is reported separately from batch-amortized
  end-to-end latency (`query_embed_ms + search_only_ms`).

## 9. Answer Generation Pilot Evaluation Protocol (Phase 5)

Phase 5 evaluates genuine Google Gemini (`gemini-3.5-flash-lite`) responses on a stratified
24-question `dev` pilot (`20` answerable + `4` unanswerable, `seed=42`, `minilm_l6_v2` +
`fixed_size` `v1.1.0` + dense FAISS `K=5`):

- **Structured output contract:** `{answer: string, abstained: bool, cited_chunk_ids: string[]}`
  validated strictly by Pydantic (`extra="forbid"`). Canonical abstention text:
  `"Insufficient evidence in the provided excerpts."`.
- **Context packing (`drop_tail_chunks`):** Whole chunks packed in ascending rank order up to
  `max_input_context_tokens = 4096` (including system prompt, question, and XML delimiters); no
  silent chunk truncation. `included_chunk_ids` and `excluded_chunk_ids` are logged per question.
- **Metrics & honest boundaries:**
  - `Exact Match` and `Token F1` follow Section 5 definitions (maximized across human annotations;
    undefined on unanswerable questions). Lexical EM/F1 have known limitations on abstractive
    answers where paraphrases can be semantically correct with lower overlap.
  - **Abstention rates** are reported separately for answerable and unanswerable questions.
  - **Citation validity rate** checks whether every cited `chunk_id` belongs to supplied context
    (and non-abstained answers cite at least one valid chunk).
  - **Failed API requests** are kept strictly distinct from incorrect model answers.
  - **Important:** Neither EM, Token F1, nor valid chunk citations measure faithfulness or absence
    of hallucination. Independent faithfulness judging (Groq) and genuine human validation are
    implemented in Phase 6 (Section 10).

## 10. Independent Faithfulness Judge & Blind Human Validation (Phase 6)

Phase 6 evaluates the exact 24 cached Phase 5 `dev` answers using an independent provider/model
family (`groq`, `openai/gpt-oss-120b`, `faithfulness_judge_v1`, `faithfulness_rubric_v1`):

- **Strict input boundary (`JudgeInput`):** Contains ONLY `question_id`, `paper_id`,
  `question_text`, exact `supplied_chunks` passed to the generator (NOT newly retrieved chunks),
  `generated_answer`, `cited_chunk_ids`, and `abstained`. Reference answers, gold evidence,
  retrieval metrics, EM, F1, and human labels are forbidden (`extra="forbid"`).
- **Rubric (`faithfulness_rubric_v1`):**
  - `supported` (`score = 2`): Every material factual claim is supported by supplied excerpts.
  - `partially_supported` (`score = 1`): Some material claims supported; others unsupported or
    contradicted.
  - `unsupported` (`score = 0`): Main material factual claims unsupported or contradicted.
  - `abstained` (`score = null`): Generator abstained; factual faithfulness is not applicable.
    `abstention_appropriate` (`true`/`false`) is evaluated separately.
- **Blind human validation & agreement:**
  - Deterministic shuffled CSV/JSON worksheets (`seed=42`) expose ZERO judge verdicts, gold
    answers, gold evidence, retrieval/EM/F1 scores, or other annotators' verdicts.
  - Independent annotator records are preserved untouched; adjudicated consensus is stored
    separately.
  - Agreement metrics report exact % agreement, Cohen's $\kappa$, linear/quadratic weighted
    $\kappa$ (for ordinal `{0, 1, 2}`), confusion matrix, per-class P/R/F1, macro F1, binary
    (`supported` vs. `not_fully_supported` = `partially_supported` ∪ `unsupported`) agreement,
    and separate abstention-appropriateness agreement. Degenerate denominators return
    `defined=False, value=None` rather than fabricated values.
  - Small development pilots (`n <= 24`) do not establish general judge reliability.

## 11. Supplementary Normalized Yes/No Diagnostic (Phase 6.1)

Official Phase 1 `Exact Match` and `Token F1` (Section 5) remain **unchanged**. For exploratory
diagnostics on `yes_no` questions whose human reference annotations unambiguously agree on `yes`
or `no`, `src/benchqa/experiments/g1_comparison.py` additionally reports *separately*:

- **Exact yes/no accuracy:** normalized output stripped of trailing `.`/`!` equals the reference
  `yes` or `no` token.
- **Leading yes/no accuracy:** first regex word token (`^\s*(yes|no)\b`, case-insensitive) matches
  the reference `yes` or `no` token.

Ambiguous cross-annotator `yes`/`no` references are skipped and counted explicitly. Abstentions
remain distinct from wrong answers via both all-`yes_no` and substantive-only denominators.

## 12. Phase 6.2 Reporting Clarifications & Environment Workaround

- **Live vs. historical token accounting:** Both generation and judge summaries separate
  `live_*_tokens_in_run` (0 on cache hits) from `historical_*_tokens_for_responses/results`
  (original provider tokens across included entries).
- **Citation-ID validity vs. citation completeness:** Original `all_citations_valid` checks that
  every emitted `chunk_id` exists in supplied context (preserved unchanged for comparability).
  `non_abstained_citation_completeness_rate` additionally requires that a substantive answer emit
  **at least one** valid supplied `chunk_id` (`len(valid_cited_chunk_ids) >= 1` and zero invalid
  IDs).
- **G1 bootstrap CI precision:** `ΔEM = +0.1000` (95% CI `[0.0000, +0.2632]`) **touches zero**;
  `ΔToken F1 = +0.1217` (95% CI `[-0.0175, +0.3089]`) **spans negative and positive values**.
- **Windows `_swigfaiss` DLL init workaround (`0xc0000008`):** On Windows, importing `faiss` in a
  chained command immediately after heavy Python/PyTorch subprocesses can intermittently raise
  `STATUS_INVALID_HANDLE` (`0xc0000008`). Run `.venv\Scripts\python.exe -m pytest -v` standalone
  (or avoid concurrent heavy Python processes) — no dependency reinstallation is needed.

## 13. Strict Judge Semantic Validation (`v1.1.0`) & Agreement Rules (Phase 6.3)

- `abstained = true` requires `verdict = "abstained"`, `score = null`, and boolean
  `abstention_appropriate`.
- `abstained = false` requires `verdict ∈ {"supported", "partially_supported", "unsupported"}`,
  exact matching score `{2, 1, 0}`, and `abstention_appropriate = null`.
- All `supporting_chunk_ids` must exist verbatim in supplied context.
- Records failing semantic consistency receive `evaluation_state = "invalid_semantic"` and are
  **excluded** from validated verdict distributions, faithfulness means, and
  abstention-appropriateness denominators — never silently rewritten.
- **Agreement methodology:** Report exact % agreement, Cohen's $\kappa$, linear/quadratic weighted
  $\kappa$, confusion matrices, per-class P/R/F1, macro F1, binary (`supported` vs.
  `not_fully_supported`), and separate abstention-appropriateness agreement. Degenerate classes
  return `defined = False, value = None`. Keep the G0 pilot (`HV_...`) distinct from the G1
  challenge set (`HVG1_...`); do **not** claim the challenge set is representative of the full
  benchmark, and never reuse judge-tuning annotations for final independent validation.
