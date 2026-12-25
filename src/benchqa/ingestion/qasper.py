"""Real `allenai/qasper` Parquet loader, schema inspector, and normalizer.

Verified live schema from `allenai/qasper` (`refs/convert/parquet`, revision
`06806e4608976fc2fac0a090ac425d5b2b29caf4`):
- Splits: `train` (888), `validation` (281), `test` (416)
- Top-level fields: `id`, `title`, `abstract`, `full_text`, `qas`, `figures_and_tables`
- `full_text`: `{"section_name": list[str], "paragraphs": list[list[str]]}`
- `qas`: parallel lists (`question`, `question_id`, `nlp_background`, `topic_background`,
  `paper_read`, `search_query`, `question_writer`, `answers`)
- `answers[i]`: `{"answer": list[dict], "annotation_id": list[str], "worker_id": list[str]}`
- Each answer dict: `unanswerable`, `extractive_spans`, `yes_no`, `free_form_answer`,
  `evidence`, `highlighted_evidence`
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

from benchqa.config import canonical_json, sha256_file, sha256_text
from benchqa.schemas import (
    AnswerAnnotation,
    AnswerType,
    ExclusionRecord,
    NormalizedQARecord,
    PaperRecord,
    ParagraphRecord,
    SectionRecord,
)

DEFAULT_REPO_ID = "allenai/qasper"
DEFAULT_PARQUET_REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
ALL_SPLITS = ("train", "validation", "test")


def ensure_qasper_parquet_files(
    raw_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_PARQUET_REVISION,
    splits: Sequence[str] = ALL_SPLITS,
) -> dict[str, Path]:
    """Download pinned QASPER Parquet files only if absent locally; return split -> path map."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    split_paths: dict[str, Path] = {}
    for split in splits:
        rel_path = f"qasper/{split}/0000.parquet"
        local_path = raw_dir / rel_path
        if local_path.is_file() and local_path.stat().st_size > 0:
            split_paths[split] = local_path
            continue
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            revision=revision,
            local_dir=str(raw_dir),
        )
        split_paths[split] = Path(downloaded)
    return split_paths


def load_qasper_splits(
    raw_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_PARQUET_REVISION,
    splits: Sequence[str] = ("train", "validation"),
) -> tuple[DatasetDict, dict[str, Path]]:
    """Load requested QASPER Parquet splits via Hugging Face `datasets`."""
    split_paths = ensure_qasper_parquet_files(
        raw_dir=raw_dir,
        repo_id=repo_id,
        revision=revision,
        splits=splits,
    )
    data_files = {split: str(path) for split, path in split_paths.items()}
    dataset = load_dataset("parquet", data_files=data_files)
    return dataset, split_paths


def inspect_qasper_dataset(
    raw_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_PARQUET_REVISION,
    splits: Sequence[str] = ALL_SPLITS,
) -> dict[str, object]:
    """Inspect real QASPER Parquet splits, schemas, record counts, and file hashes."""
    dataset, split_paths = load_qasper_splits(
        raw_dir=raw_dir,
        repo_id=repo_id,
        revision=revision,
        splits=splits,
    )
    split_summary: dict[str, object] = {}
    for split_name, ds in dataset.items():
        path = split_paths[split_name]
        total_q = sum(len(row["qas"]["question"]) for row in ds if row.get("qas"))
        split_summary[split_name] = {
            "paper_count": len(ds),
            "question_count": total_q,
            "parquet_file": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "columns": list(ds.column_names),
        }

    return {
        "repo_id": repo_id,
        "revision": revision,
        "features": {k: str(v) for k, v in next(iter(dataset.values())).features.items()},
        "splits": split_summary,
    }


def classify_answer_type(raw_answer: dict[str, Any]) -> AnswerType:
    """Determine the canonical answer type strictly from QASPER annotation fields."""
    if bool(raw_answer.get("unanswerable")):
        return "unanswerable"
    if raw_answer.get("yes_no") is not None:
        return "yes_no"
    spans = [
        s for s in (raw_answer.get("extractive_spans") or []) if isinstance(s, str) and s.strip()
    ]
    if spans:
        return "extractive"
    free_form = raw_answer.get("free_form_answer")
    if isinstance(free_form, str) and free_form.strip():
        return "abstractive"
    return "unknown"


def normalize_qasper_paper(
    raw_record: dict[str, Any],
    source_split: str,
) -> tuple[PaperRecord | None, list[NormalizedQARecord], list[ExclusionRecord]]:
    """Normalize a single raw QASPER paper record into canonical typed schemas.

    Preserves all human annotations and explicitly emits `ExclusionRecord` entries
    for malformed/incomplete structures instead of silently dropping records.
    """
    exclusions: list[ExclusionRecord] = []
    paper_id_raw = raw_record.get("id")
    if not isinstance(paper_id_raw, str) or not paper_id_raw.strip():
        exclusions.append(
            ExclusionRecord(
                entity_type="record",
                entity_id="<missing_id>",
                source_split=source_split,
                reason="missing_paper_id",
                detail="Raw record has empty or non-string `id` field.",
            )
        )
        return None, [], exclusions

    paper_id = paper_id_raw.strip()
    title = (
        (raw_record.get("title") or "").strip() if isinstance(raw_record.get("title"), str) else ""
    )
    abstract = (
        (raw_record.get("abstract") or "").strip()
        if isinstance(raw_record.get("abstract"), str)
        else ""
    )

    raw_hash = sha256_text(canonical_json(raw_record))

    paragraphs: list[ParagraphRecord] = []
    sections: list[SectionRecord] = []

    if abstract:
        paragraphs.append(
            ParagraphRecord(
                paragraph_id=f"{paper_id}::abs::0",
                paper_id=paper_id,
                section_index=-1,
                section_name="Abstract",
                paragraph_index=0,
                text=abstract,
                is_abstract=True,
            )
        )

    full_text = raw_record.get("full_text")
    if not isinstance(full_text, dict):
        exclusions.append(
            ExclusionRecord(
                entity_type="paper",
                entity_id=paper_id,
                source_split=source_split,
                reason="malformed_full_text",
                detail="Expected dict for `full_text`.",
            )
        )
        return None, [], exclusions

    section_names = full_text.get("section_name") or []
    section_paras = full_text.get("paragraphs") or []
    if len(section_names) != len(section_paras):
        exclusions.append(
            ExclusionRecord(
                entity_type="paper",
                entity_id=paper_id,
                source_split=source_split,
                reason="section_paragraph_length_mismatch",
                detail=(
                    f"len(section_name)={len(section_names)} != "
                    f"len(paragraphs)={len(section_paras)}"
                ),
            )
        )
        return None, [], exclusions

    for s_idx, (raw_sname, raw_plist) in enumerate(zip(section_names, section_paras, strict=True)):
        section_name = raw_sname.strip() if isinstance(raw_sname, str) else ""
        if not section_name:
            section_name = f"Untitled Section {s_idx}"
        child_pids: list[str] = []
        if not isinstance(raw_plist, list):
            exclusions.append(
                ExclusionRecord(
                    entity_type="record",
                    entity_id=f"{paper_id}::s{s_idx}",
                    source_split=source_split,
                    reason="malformed_section_paragraphs",
                    detail=f"Expected list for section {s_idx} paragraphs.",
                )
            )
            continue
        for p_idx, raw_ptext in enumerate(raw_plist):
            if not isinstance(raw_ptext, str) or not raw_ptext.strip():
                continue
            pid = f"{paper_id}::s{s_idx}::p{p_idx}"
            paragraphs.append(
                ParagraphRecord(
                    paragraph_id=pid,
                    paper_id=paper_id,
                    section_index=s_idx,
                    section_name=section_name,
                    paragraph_index=p_idx,
                    text=raw_ptext,
                    is_abstract=False,
                )
            )
            child_pids.append(pid)
        sections.append(
            SectionRecord(
                section_index=s_idx,
                section_name=section_name,
                paragraph_ids=child_pids,
            )
        )

    paper = PaperRecord(
        paper_id=paper_id,
        source_split=source_split,
        title=title,
        abstract=abstract,
        sections=sections,
        paragraphs=paragraphs,
        raw_record_sha256=raw_hash,
    )

    qa_records: list[NormalizedQARecord] = []
    qas = raw_record.get("qas")
    if not isinstance(qas, dict):
        exclusions.append(
            ExclusionRecord(
                entity_type="paper",
                entity_id=paper_id,
                source_split=source_split,
                reason="malformed_qas",
                detail="Expected dict for `qas`.",
            )
        )
        return paper, [], exclusions

    questions = qas.get("question") or []
    question_ids = qas.get("question_id") or []
    answers_list = qas.get("answers") or []
    if not (len(questions) == len(question_ids) == len(answers_list)):
        exclusions.append(
            ExclusionRecord(
                entity_type="paper",
                entity_id=paper_id,
                source_split=source_split,
                reason="qas_parallel_length_mismatch",
                detail=(
                    f"questions={len(questions)}, question_ids={len(question_ids)}, "
                    f"answers={len(answers_list)}"
                ),
            )
        )
        return paper, [], exclusions

    def _safe_list_item(field: str, idx: int) -> str | None:
        arr = qas.get(field)
        if isinstance(arr, list) and idx < len(arr) and isinstance(arr[idx], str):
            return arr[idx]
        return None

    for q_idx in range(len(questions)):
        raw_q = questions[q_idx]
        raw_qid = question_ids[q_idx]
        raw_ans_group = answers_list[q_idx]

        if not isinstance(raw_qid, str) or not raw_qid.strip():
            exclusions.append(
                ExclusionRecord(
                    entity_type="question",
                    entity_id=f"{paper_id}::q{q_idx}",
                    source_split=source_split,
                    reason="missing_question_id",
                    detail="Question has empty or non-string `question_id`.",
                )
            )
            continue
        if not isinstance(raw_q, str) or not raw_q.strip():
            exclusions.append(
                ExclusionRecord(
                    entity_type="question",
                    entity_id=raw_qid.strip(),
                    source_split=source_split,
                    reason="missing_question_text",
                    detail="Question has empty or non-string text.",
                )
            )
            continue

        ans_dicts = (raw_ans_group.get("answer") or []) if isinstance(raw_ans_group, dict) else []
        ann_ids = (
            (raw_ans_group.get("annotation_id") or []) if isinstance(raw_ans_group, dict) else []
        )
        worker_ids = (
            (raw_ans_group.get("worker_id") or []) if isinstance(raw_ans_group, dict) else []
        )

        annotations: list[AnswerAnnotation] = []
        for a_idx, raw_ans in enumerate(ans_dicts):
            if not isinstance(raw_ans, dict):
                exclusions.append(
                    ExclusionRecord(
                        entity_type="record",
                        entity_id=f"{raw_qid.strip()}::a{a_idx}",
                        source_split=source_split,
                        reason="malformed_answer_annotation",
                        detail="Expected dict inside `answers.answer` list.",
                    )
                )
                continue
            a_type = classify_answer_type(raw_ans)
            annotations.append(
                AnswerAnnotation(
                    annotation_index=a_idx,
                    annotation_id=ann_ids[a_idx] if a_idx < len(ann_ids) else None,
                    worker_id=worker_ids[a_idx] if a_idx < len(worker_ids) else None,
                    answer_type=a_type,
                    unanswerable=bool(raw_ans.get("unanswerable")),
                    yes_no=raw_ans.get("yes_no"),
                    extractive_spans=[
                        s for s in (raw_ans.get("extractive_spans") or []) if isinstance(s, str)
                    ],
                    free_form_answer=(
                        raw_ans["free_form_answer"]
                        if isinstance(raw_ans.get("free_form_answer"), str)
                        else ""
                    ),
                    evidence=[s for s in (raw_ans.get("evidence") or []) if isinstance(s, str)],
                    highlighted_evidence=[
                        s for s in (raw_ans.get("highlighted_evidence") or []) if isinstance(s, str)
                    ],
                )
            )

        if not annotations:
            exclusions.append(
                ExclusionRecord(
                    entity_type="question",
                    entity_id=raw_qid.strip(),
                    source_split=source_split,
                    reason="no_answer_annotations",
                    detail="Question had zero parseable answer annotations.",
                )
            )
            continue

        qa_records.append(
            NormalizedQARecord(
                question_id=raw_qid.strip(),
                paper_id=paper_id,
                source_split=source_split,
                question_text=raw_q.strip(),
                annotations=annotations,
                nlp_background=_safe_list_item("nlp_background", q_idx),
                topic_background=_safe_list_item("topic_background", q_idx),
                paper_read=_safe_list_item("paper_read", q_idx),
                search_query=_safe_list_item("search_query", q_idx),
                question_writer=_safe_list_item("question_writer", q_idx),
            )
        )

    return paper, qa_records, exclusions


def ingest_qasper_splits(
    raw_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_PARQUET_REVISION,
    splits: Sequence[str] = ("train", "validation"),
    limit_per_split: int | None = None,
) -> tuple[list[PaperRecord], list[NormalizedQARecord], list[ExclusionRecord], dict[str, int]]:
    """Load and normalize requested QASPER splits into canonical typed models."""
    dataset, _split_paths = load_qasper_splits(
        raw_dir=raw_dir,
        repo_id=repo_id,
        revision=revision,
        splits=splits,
    )
    papers: list[PaperRecord] = []
    qa_records: list[NormalizedQARecord] = []
    exclusions: list[ExclusionRecord] = []
    source_counts: dict[str, int] = {}

    for split_name in splits:
        ds = dataset[split_name]
        source_counts[split_name] = len(ds)
        max_rows = min(len(ds), limit_per_split) if limit_per_split is not None else len(ds)
        for idx in range(max_rows):
            paper, qas, excs = normalize_qasper_paper(ds[idx], source_split=split_name)
            exclusions.extend(excs)
            if paper is not None:
                papers.append(paper)
            qa_records.extend(qas)

    return papers, qa_records, exclusions, source_counts


def save_json(path: Path, payload: object) -> None:
    """Write pretty UTF-8 JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
