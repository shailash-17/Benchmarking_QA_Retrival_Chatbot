"""Isolated automated unit tests for protected blind XLSX export & strict CSV conversion."""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import load_workbook

from benchqa.evaluation.judge_schemas import JudgeChunk, JudgeInput
from benchqa.validation.importer import import_human_annotations
from benchqa.validation.xlsx_worksheet import (
    WORKSHEET_COLUMNS,
    convert_xlsx_to_csv,
    export_protected_blind_xlsx_pair,
)


def _sample_inputs() -> list[JudgeInput]:
    return [
        JudgeInput(
            question_id="q1",
            paper_id="p1",
            question_text="Question 1?",
            supplied_chunks=[JudgeChunk(chunk_id="c1", rank=1, text="Excerpt text 1.")],
            generated_answer="Supported answer.",
            cited_chunk_ids=["c1"],
            abstained=False,
        ),
        JudgeInput(
            question_id="q2",
            paper_id="p2",
            question_text="Question 2?",
            supplied_chunks=[JudgeChunk(chunk_id="c2", rank=1, text="Excerpt text 2.")],
            generated_answer="Insufficient evidence in the provided excerpts.",
            cited_chunk_ids=[],
            abstained=True,
        ),
    ]


def test_export_protected_xlsx_pair_and_roundtrip_strict_import(tmp_path: Path) -> None:
    out_dir = tmp_path / "xlsx_out"
    manifest = export_protected_blind_xlsx_pair(_sample_inputs(), out_dir, seed=42)
    assert manifest["item_count"] == 2

    p1 = out_dir / "annotator_01.xlsx"
    p2 = out_dir / "annotator_02.xlsx"
    assert p1.is_file() and p2.is_file()

    # Check protection, locked A-I, unlocked blank J-N, dropdowns, and anti-leakage
    wb = load_workbook(p1)
    assert wb.sheetnames == ["Instructions", "Blind_Worksheet"]
    ws = wb["Blind_Worksheet"]
    assert ws.protection.sheet is True
    actual_hdr = tuple(ws.cell(1, i).value for i in range(1, len(WORKSHEET_COLUMNS) + 1))
    assert actual_hdr == WORKSHEET_COLUMNS
    assert ws.cell(2, 1).protection.locked is True
    assert ws.cell(2, 9).value == "annotator_01"
    assert ws.cell(2, 9).protection.locked is True
    assert ws.cell(2, 10).protection.locked is False
    assert (ws.cell(2, 10).value or "") == ""
    assert len(ws.data_validations.dataValidation) == 3

    # Convert blank XLSX -> CSV and verify plain text booleans preserved
    raw_csv = tmp_path / "a1_blank.csv"
    conv = convert_xlsx_to_csv(p1, raw_csv)
    assert conv["row_count"] == 2
    with raw_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert {r["abstained"] for r in rows} == {"true", "false"}

    # Simulate completed sheet -> strict import succeeds cleanly
    for r_idx in (2, 3):
        is_abst = ws.cell(r_idx, 8).value == "true"
        ws.cell(r_idx, 10).value = "abstained" if is_abst else "supported"
        ws.cell(r_idx, 11).value = "" if is_abst else "2"
        ws.cell(r_idx, 13).value = "true" if is_abst else ""
    filled_xlsx = tmp_path / "a1_filled.xlsx"
    wb.save(filled_xlsx)

    filled_csv = tmp_path / "a1_filled.csv"
    convert_xlsx_to_csv(filled_xlsx, filled_csv)
    rep = import_human_annotations(
        filled_csv, out_dir / "annotation_item_map.jsonl", tmp_path / "imp", strict=True
    )
    assert rep["imported"] is True
    assert rep["valid_count"] == 2
