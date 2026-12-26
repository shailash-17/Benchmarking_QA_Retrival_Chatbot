"""Deterministic blind human-annotation worksheet exporter (CSV & JSON).

Guarantees strictly blind worksheets:
- Never reads or writes judge verdicts, gold reference answers, gold evidence labels,
  retrieval scores, EM, F1, or other annotators' verdicts.
- Randomizes item order deterministically using `seed` (default 42).
"""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import canonical_json, sha256_file, sha256_text
from benchqa.evaluation.judge_schemas import JudgeInput
from benchqa.validation.schemas import BlindAnnotationItem, BlindEvidenceExcerpt

CSV_COLUMNS: tuple[str, ...] = (
    "annotation_item_id",
    "display_order",
    "question_id",
    "question_text",
    "supplied_evidence_text",
    "generated_answer",
    "cited_chunk_ids",
    "abstained",
    "annotator_id",
    "human_verdict",
    "human_faithfulness_score",
    "unsupported_claims",
    "abstention_appropriate",
    "annotator_comments",
)


def _format_evidence_text(judge_input: JudgeInput) -> str:
    parts = [
        f"[Rank {c.rank} | chunk_id={c.chunk_id}]\n{c.text}"
        for c in judge_input.supplied_chunks
    ]
    return "\n\n---\n\n".join(parts)


def build_blind_worksheet_items(
    judge_inputs: Sequence[JudgeInput],
    seed: int = 42,
    id_prefix: str = "HV",
) -> list[BlindAnnotationItem]:
    """Deterministically shuffle pilot items into blind annotation records."""
    ordered = sorted(judge_inputs, key=lambda x: x.question_id)
    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)

    items: list[BlindAnnotationItem] = []
    for display_idx, ji in enumerate(shuffled, start=1):
        stable_id = f"{id_prefix}_{sha256_text(ji.question_id)[:10].upper()}"
        items.append(
            BlindAnnotationItem(
                annotation_item_id=stable_id,
                display_order=display_idx,
                question_id=ji.question_id,
                question_text=ji.question_text,
                supplied_evidence_text=_format_evidence_text(ji),
                supplied_evidence_excerpts=[
                    BlindEvidenceExcerpt(rank=c.rank, chunk_id=c.chunk_id, text=c.text)
                    for c in ji.supplied_chunks
                ],
                generated_answer=ji.generated_answer,
                cited_chunk_ids=list(ji.cited_chunk_ids),
                abstained=ji.abstained,
            )
        )
    return items


def export_blind_worksheets(
    judge_inputs: Sequence[JudgeInput],
    output_dir: Path,
    seed: int = 42,
    id_prefix: str = "HV",
) -> dict[str, object]:
    """Write blind CSV and JSON worksheets plus deterministic manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    items = build_blind_worksheet_items(judge_inputs, seed=seed, id_prefix=id_prefix)

    csv_path = output_dir / "blind_worksheet.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for item in items:
            writer.writerow(
                {
                    "annotation_item_id": item.annotation_item_id,
                    "display_order": item.display_order,
                    "question_id": item.question_id,
                    "question_text": item.question_text,
                    "supplied_evidence_text": item.supplied_evidence_text,
                    "generated_answer": item.generated_answer,
                    "cited_chunk_ids": ";".join(item.cited_chunk_ids),
                    "abstained": str(item.abstained).lower(),
                    "annotator_id": "",
                    "human_verdict": "",
                    "human_faithfulness_score": "",
                    "unsupported_claims": "",
                    "abstention_appropriate": "",
                    "annotator_comments": "",
                }
            )

    json_path = output_dir / "blind_worksheet.json"
    json_payload = {
        "worksheet_version": "1.0.0",
        "blind": True,
        "rubric_version": "faithfulness_rubric_v1",
        "shuffle_seed": seed,
        "item_count": len(items),
        "allowed_verdicts": [
            "supported",
            "partially_supported",
            "unsupported",
            "abstained",
        ],
        "score_mapping": {
            "supported": 2,
            "partially_supported": 1,
            "unsupported": 0,
            "abstained": None,
        },
        "instructions_summary": (
            "Judge strictly against supplied_evidence_text ONLY. Do not use external "
            "knowledge. Set human_verdict to supported/partially_supported/unsupported/"
            "abstained, human_faithfulness_score to 2/1/0 (blank/null if abstained), "
            "and abstention_appropriate to true/false ONLY when abstained=true. "
            "Use an anonymous annotator_id (e.g., annotator_01, annotator_02)."
        ),
        "items": [item.model_dump(mode="json") for item in items],
        "created_at": datetime.now(UTC).isoformat(),
    }
    json_path.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    map_path = output_dir / "annotation_item_map.jsonl"
    with map_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(
                canonical_json(
                    {
                        "annotation_item_id": item.annotation_item_id,
                        "question_id": item.question_id,
                        "display_order": item.display_order,
                        "abstained": item.abstained,
                    }
                )
                + "\n"
            )

    manifest = {
        "item_count": len(items),
        "non_abstained_count": sum(1 for x in items if not x.abstained),
        "abstained_count": sum(1 for x in items if x.abstained),
        "shuffle_seed": seed,
        "blind": True,
        "csv_file": str(csv_path),
        "csv_sha256": sha256_file(csv_path),
        "json_file": str(json_path),
        "json_sha256": sha256_file(json_path),
        "item_map_file": str(map_path),
        "item_map_sha256": sha256_file(map_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    manifest_path = output_dir / "worksheet_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
