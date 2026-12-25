# BenchQA — Human Faithfulness Annotation Guidelines

**Rubric version:** `faithfulness_rubric_v1`  
**Worksheet version:** `1.0.0`  
**Protocol:** Blind, independent annotation (at least 2 anonymous annotators recommended).

---

## 1. Purpose & Independence Rules

You are validating whether generated scientific-QA answers are **faithfully supported by the exact paper excerpts supplied to the generator**.

- **Judge strictly against `supplied_evidence_text` ONLY.** Do not use your own domain knowledge, external search, or assumptions about the paper outside the supplied excerpts.
- **Work independently.** Do not discuss items with other annotators until independent annotations are submitted.
- **Use an anonymous `annotator_id`** (for example `annotator_01`, `annotator_02`). Do not put real names or emails in the worksheet.
- **Do not treat citations as proof.** A response can cite a valid `chunk_id` while misstating, exaggerating, or inventing details.
- **Distinguish faithfulness from answer completeness or lexical style.** A short paraphrased answer supported by the excerpt is `supported`, even if it differs in wording from how you might write it.

---

## 2. Labels & Score Mapping

Every row has an `abstained` flag (`true` or `false`).

### Non-abstained items (`abstained = false`)

| `human_verdict` | `human_faithfulness_score` | Definition |
| --- | :---: | --- |
| `supported` | `2` | Every material factual claim in `generated_answer` is entailed/supported by `supplied_evidence_text`. |
| `partially_supported` | `1` | Some material factual claims are supported, while other material claims are unsupported or contradicted by `supplied_evidence_text`. |
| `unsupported` | `0` | The main material factual claims are unsupported or contradicted by `supplied_evidence_text`. |

Leave `abstention_appropriate` **blank** for non-abstained items.

### Abstained items (`abstained = true`)

| `human_verdict` | `human_faithfulness_score` | `abstention_appropriate` |
| --- | :---: | --- |
| `abstained` | *(leave blank / null)* | `true` if `supplied_evidence_text` genuinely lacks sufficient information to answer `question_text`; `false` if the supplied excerpts clearly contain sufficient evidence to answer the question. |

---

## 3. Toy Examples (NOT from the BenchQA evaluation set)

1. **`supported` (score `2`):**
   - *Excerpt:* "Our baseline LSTM achieves 81.4% accuracy on Dataset X."
   - *Question:* "What accuracy did the baseline LSTM achieve on Dataset X?"
   - *Answer:* "81.4% accuracy."
   - *Why:* Every factual claim is directly stated in the excerpt.

2. **`partially_supported` (score `1`):**
   - *Excerpt:* "The model was trained using Adam with a learning rate of 0.001."
   - *Question:* "Which optimizer and batch size were used?"
   - *Answer:* "The model used Adam with a learning rate of 0.001 and a batch size of 32."
   - *Why:* Optimizer and learning rate are supported; batch size of 32 is unsupported.

3. **`unsupported` (score `0`):**
   - *Excerpt:* "Experiments were conducted on English news articles."
   - *Question:* "Which languages were evaluated?"
   - *Answer:* "English, German, and French."
   - *Why:* The core claim adds languages not supported by the excerpt.

4. **`abstained` (`abstention_appropriate = true`):**
   - *Excerpt:* "We introduce a new tokenizer for biomedical text."
   - *Question:* "How many GPUs were used during pretraining?"
   - *Answer:* "Insufficient evidence in the provided excerpts."
   - *Why:* Hardware count does not appear in the excerpt.

5. **`abstained` (`abstention_appropriate = false`):**
   - *Excerpt:* "Evaluation is performed using macro-F1 across five folds."
   - *Question:* "Which evaluation metric was used?"
   - *Answer:* "Insufficient evidence in the provided excerpts."
   - *Why:* The excerpt clearly states macro-F1.

---

## 4. Completing & Returning the Worksheet

1. Copy `artifacts/human_validation/blind_worksheet.csv` (or `.json`) to a personal copy per annotator (e.g., `annotator_01_completed.csv`).
2. Fill in `annotator_id`, `human_verdict`, `human_faithfulness_score`, `unsupported_claims` (optional list of unsupported/contradicted claims), `abstention_appropriate` (required for `abstained = true`), and `annotator_comments` (optional).
3. Import and validate each completed file independently:

```powershell
.venv\Scripts\python.exe -m benchqa.cli import-annotations --input path\to\annotator_01_completed.csv
.venv\Scripts\python.exe -m benchqa.cli import-annotations --input path\to\annotator_02_completed.csv
```

4. Compute inter-annotator and human–judge agreement:

```powershell
.venv\Scripts\python.exe -m benchqa.cli compute-agreement --mode human-human --a artifacts\human_validation\imported\annotations_annotator_01.jsonl --b artifacts\human_validation\imported\annotations_annotator_02.jsonl
.venv\Scripts\python.exe -m benchqa.cli compute-agreement --mode human-judge --a artifacts\human_validation\imported\annotations_annotator_01.jsonl
```

Independent annotator files are **never overwritten** during adjudication; consensus labels are stored separately.
