"""Validated importer for genuine human annotations (preserving independent labels)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import canonical_json
from benchqa.evaluation.judge_schemas import VERDICT_TO_SCORE
from benchqa.validation.schemas import (
    ALLOWED_VERDICTS,
    AdjudicatedAnnotationRecord,
    HumanAnnotationRecord,
)


def _parse_optional_bool(raw: object) -> tuple[bool | None, bool]:
    """Return (value, parse_ok)."""
    if raw is None:
        return None, True
    if isinstance(raw, bool):
        return raw, True
    s = str(raw).strip().lower()
    if s in ("", "null", "none", "n/a", "na"):
        return None, True
    if s in ("true", "1", "yes", "y"):
        return True, True
    if s in ("false", "0", "no", "n"):
        return False, True
    return None, False


def _parse_optional_int_score(raw: object) -> tuple[int | None, bool]:
    if raw is None:
        return None, True
    if isinstance(raw, bool):
        return None, False
    if isinstance(raw, int):
        return raw, True
    s = str(raw).strip().lower()
    if s in ("", "null", "none", "n/a", "na"):
        return None, True
    try:
        return int(s), True
    except ValueError:
        return None, False


def load_item_map(item_map_path: Path) -> dict[str, dict[str, object]]:
    """Load the exported `annotation_item_map.jsonl` keyed by `annotation_item_id`."""
    mapping: dict[str, dict[str, object]] = {}
    with item_map_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            mapping[str(row["annotation_item_id"])] = row
    return mapping


def _read_raw_rows(input_path: Path) -> list[dict[str, object]]:
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(r) for r in csv.DictReader(handle)]
    if suffix == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "items" in payload:
            return list(payload["items"])
        if isinstance(payload, list):
            return payload
        raise ValueError("JSON annotation file must be a list of items or {'items': [...]}.")
    if suffix == ".jsonl":
        rows = []
        with input_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    raise ValueError(f"Unsupported annotation file extension: {suffix}")


def import_human_annotations(
    input_path: Path,
    item_map_path: Path,
    output_dir: Path,
    strict: bool = True,
) -> dict[str, object]:
    """Validate and store genuine independent human annotations without overwriting originals."""
    item_map = load_item_map(item_map_path)
    raw_rows = _read_raw_rows(input_path)
    now_iso = datetime.now(UTC).isoformat()

    valid_records: list[HumanAnnotationRecord] = []
    errors: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    skipped_blank = 0
    duplicates: list[str] = []

    for idx, row in enumerate(raw_rows, start=1):
        item_id = str(row.get("annotation_item_id") or "").strip()
        annotator_id = str(row.get("annotator_id") or "").strip()
        verdict = str(row.get("human_verdict") or row.get("verdict") or "").strip().lower()
        raw_score = row.get("human_faithfulness_score")
        if raw_score is None:
            raw_score = row.get("faithfulness_score")
        raw_abst_app = row.get("abstention_appropriate")
        comments = str(row.get("annotator_comments") or row.get("comments") or "").strip()
        unsup_claims = str(row.get("unsupported_claims") or "").strip()

        if not item_id or item_id not in item_map:
            errors.append(f"Row {idx}: unknown or missing annotation_item_id '{item_id}'.")
            continue
        if not verdict and not annotator_id:
            skipped_blank += 1
            continue
        if not annotator_id:
            errors.append(f"Row {idx} ({item_id}): missing anonymous annotator_id.")
            continue
        pair = (annotator_id, item_id)
        if pair in seen_pairs:
            duplicates.append(f"{annotator_id}:{item_id}")
            errors.append(
                f"Row {idx}: duplicate annotation for annotator='{annotator_id}' item='{item_id}'."
            )
            continue
        seen_pairs.add(pair)

        if verdict not in ALLOWED_VERDICTS:
            errors.append(
                f"Row {idx} ({item_id}): invalid verdict '{verdict}'. "
                f"Allowed: {ALLOWED_VERDICTS}."
            )
            continue

        score_val, score_ok = _parse_optional_int_score(raw_score)
        if not score_ok:
            errors.append(
                f"Row {idx} ({item_id}): invalid faithfulness score '{raw_score}'."
            )
            continue
        expected_score = VERDICT_TO_SCORE[verdict]
        if score_val != expected_score:
            errors.append(
                f"Row {idx} ({item_id}): score {score_val} inconsistent with "
                f"verdict '{verdict}' (expected {expected_score})."
            )
            continue

        abst_bool, abst_ok = _parse_optional_bool(raw_abst_app)
        if not abst_ok:
            errors.append(
                f"Row {idx} ({item_id}): invalid abstention_appropriate '{raw_abst_app}'."
            )
            continue

        meta = item_map[item_id]
        is_abstained_item = bool(meta["abstained"])
        if is_abstained_item and verdict != "abstained":
            errors.append(
                f"Row {idx} ({item_id}): item has abstained=true; verdict must be 'abstained'."
            )
            continue
        if not is_abstained_item and verdict == "abstained":
            errors.append(
                f"Row {idx} ({item_id}): item has abstained=false; verdict cannot be 'abstained'."
            )
            continue

        valid_records.append(
            HumanAnnotationRecord(
                annotation_item_id=item_id,
                question_id=str(meta["question_id"]),
                annotator_id=annotator_id,
                verdict=verdict,  # type: ignore[arg-type]
                faithfulness_score=score_val,
                unsupported_claims=unsup_claims,
                abstention_appropriate=abst_bool,
                comments=comments,
                source_file=str(input_path),
                imported_at=now_iso,
            )
        )

    if strict and errors:
        return {
            "imported": False,
            "valid_count": len(valid_records),
            "skipped_blank_rows": skipped_blank,
            "duplicate_pairs": duplicates,
            "errors": errors,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    by_annotator: dict[str, list[HumanAnnotationRecord]] = {}
    for rec in valid_records:
        by_annotator.setdefault(rec.annotator_id, []).append(rec)

    written_files: list[str] = []
    coverage_by_annotator: dict[str, dict[str, object]] = {}
    all_expected_ids = set(item_map.keys())
    for ann_id, recs in sorted(by_annotator.items()):
        safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in ann_id)
        out_path = output_dir / f"annotations_{safe_id}.jsonl"
        recs_sorted = sorted(recs, key=lambda r: r.annotation_item_id)
        with out_path.open("w", encoding="utf-8", newline="\n") as handle:
            for r in recs_sorted:
                handle.write(canonical_json(r.model_dump(mode="json")) + "\n")
        written_files.append(str(out_path))
        covered = {r.annotation_item_id for r in recs_sorted}
        missing = sorted(all_expected_ids - covered)
        v_dist = Counter(r.verdict for r in recs_sorted)
        coverage_by_annotator[ann_id] = {
            "annotated_count": len(covered),
            "expected_count": len(all_expected_ids),
            "coverage_rate": round(len(covered) / len(all_expected_ids), 4)
            if all_expected_ids
            else 0.0,
            "missing_item_ids": missing,
            "verdict_distribution": dict(sorted(v_dist.items())),
        }

    return {
        "imported": len(errors) == 0 or not strict,
        "valid_count": len(valid_records),
        "skipped_blank_rows": skipped_blank,
        "duplicate_pairs": duplicates,
        "errors": errors,
        "annotators": coverage_by_annotator,
        "written_files": written_files,
    }


def save_adjudicated_consensus(
    records: list[AdjudicatedAnnotationRecord],
    output_path: Path,
) -> dict[str, object]:
    """Save adjudicated consensus separately without modifying individual annotator files."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: r.annotation_item_id)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in ordered:
            handle.write(canonical_json(rec.model_dump(mode="json")) + "\n")
    return {"written_file": str(output_path), "count": len(ordered)}
