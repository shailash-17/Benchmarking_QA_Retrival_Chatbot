# BenchQA — Judge Reliability Audit (`v1.1.0`)

> **Status:** Offline audit complete (zero live API calls). Original raw judge artifacts and SQLite
> `judge_cache` entries were **preserved untouched**.

## 1. Root-Cause Findings: G3-K10 Inconsistent Abstentions

Two G3-K10 records (`71e4ba4e`, `73e83c54`) failed semantic consistency validation while still
appearing in the raw verdict distribution:

- **Input state (both records):** Generator emitted `abstained = true`,
  `"Insufficient evidence in the provided excerpts."`, `cited_chunk_ids = []`.
- **Judge raw output (both records):** `verdict = "unsupported"`, `score = 0`,
  `abstention_appropriate = false`.
- **Why it happened:** The judge treated the literal abstention sentence as an unsupported factual
  claim rather than separating abstention classification (`verdict = "abstained", score = null`)
  from abstention appropriateness (`abstention_appropriate = false`).
- **Why it stayed in raw counts (`v1.0.0`):** `validate_judge_response` flagged
  `abstention_status_consistent = false`, but `JudgeService` still persisted `status = "success"`,
  and `summarize_judge_results` counted `verdict_counts[sj.verdict]` unconditionally.
- **No silent rewriting:** Original raw verdicts are preserved verbatim and **not** replaced from
  rationales. Under strict `v1.1.0` validation, both records are flagged
  `evaluation_state = "invalid_semantic"` and excluded from valid verdict and
  abstention-appropriateness denominators.

## 2. Evaluation State Taxonomy (`v1.1.0`)

| State | Meaning | Included in Valid Metrics? |
| --- | --- | :---: |
| `valid` | Parsed JSON, schema valid, semantically consistent, all cited chunk IDs supplied | Yes |
| `invalid_semantic` | Parsed JSON, schema valid, fails verdict/score/abstention/chunk-ID consistency | **No** (reported separately) |
| `invalid_schema` | HTTP 200 returned malformed JSON or schema violation | **No** |
| `failed` | Provider/network/auth error after bounded retries | **No** |
| `quota_stopped` | Stopped cleanly before call due to RPD/TPD limit | **No** |
| `skipped_budget` | Stopped cleanly due to approved run request budget | **No** |
| `missing` | No evaluation record exists | **No** |

## 3. Historical Re-Validation Summary (All 4 Runs)

Generated offline into `artifacts/judge_reliability_audit_v1_1/audit_summary.json`:

| Arm | Gen Abst. | Raw Verdicts (`S/P/U/A`) | Valid Verdicts (`S/P/U/A`) | Invalid | Valid Compl. | Subst. Faithfulness (`0–2` / `0–1`) | Abst. App. (Raw → Valid-Only) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `G0_K5` | `13` | `11/0/0/13` | `11/0/0/13` | `0` | `24/24 (100%)` | `2.0000` / `1.0000` (`n=11`) | `10/13 (76.9%)` → `10/13 (76.9%)` |
| `G1_concise` | `10` | `10/0/4/10` | `10/0/4/10` | `0` | `24/24 (100%)` | `1.4286` / `0.7143` (`n=14`) | `8/10 (80.0%)` → `8/10 (80.0%)` |
| `G3_K8` | `10` | `14/0/0/10` | `14/0/0/10` | `0` | `24/24 (100%)` | `2.0000` / `1.0000` (`n=14`) | `5/10 (50.0%)` → `5/10 (50.0%)` |
| **`G3_K10`** | **`10`** | `13/1/2/8` | **`13/1/0/8`** | **`2`** | **`22/24 (91.7%)`** | `1.9286` / `0.9643` (`n=14`) | `6/10 (60.0%)` → **`6/8 (75.0%)`** |

Only **`G3_K10` abstention appropriateness** and **validated verdict distribution** change under
stricter validation. Substantive faithfulness means remain identical because `faithfulness_non_abstained`
already filtered strictly on `not ji.abstained`.

## 4. Candidate Prompt `faithfulness_judge_v2` (Prepared, NOT Executed)

- `faithfulness_judge_v1` hash: `a74d843549e3fa234707a7812a8543da8d9e402c18a9fc1043c1d223c8985ee6` *(preserved verbatim)*
- `faithfulness_judge_v2` hash: `0ae4ff7bea265500ccd4ce4ee5f0d04691ede3cb306e5f335464011c76503130` *(NOT executed)*
- **Exact change:** Inserts a `STRICT SEPARATION OF FAITHFULNESS VS. ABSTENTION APPROPRIATENESS`
  block instructing the judge to check `abstained:` first, **never** treat an abstention statement
  as an unsupported claim, always output `verdict="abstained", score=null` when `abstained=true`,
  and always output `abstention_appropriate=null` when `abstained=false`. Substantive rubric
  definitions remain identical.
- **No reliability claim:** Do **not** claim `v2` improves reliability until evaluated on an
  independent development validation sample.

## 5. Cache Compatibility

`JudgeValidation` adds backward-compatible defaults (`validation_version="1.1.0"`,
`is_semantically_valid=True`, `evaluation_state="valid"`) so all `86` existing `judge_cache`
entries deserialize cleanly without migration or rewriting. Offline strict checks re-run
`validate_judge_response` directly against the preserved `structured_judgment` payloads.
