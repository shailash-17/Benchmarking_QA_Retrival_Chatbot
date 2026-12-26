"""Protected blind XLSX human-annotation workbook exporter & strict XLSX-to-CSV converter.

Anti-leakage rules:
- Accepts ONLY `JudgeInput` objects (question text, exact supplied evidence, generated answer,
  cited chunk IDs, abstention flag) — NEVER gold references, retrieval scores, or judge outputs.
- Sheet protection locks read-only Columns A-I (`annotator_id` prepopulated & locked per file).
- Only Columns J-N (`human_verdict`, `human_faithfulness_score`, `unsupported_claims`,
  `abstention_appropriate`, `annotator_comments`) are unlocked and blank.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.worksheet.datavalidation import DataValidation

from benchqa.config import canonical_json
from benchqa.evaluation.judge_schemas import JudgeInput
from benchqa.validation.worksheet import _format_evidence_text

WORKSHEET_COLUMNS: tuple[str, ...] = (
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

_INSTRUCTIONS_ROWS: tuple[tuple[str, str], ...] = (
    ("BenchQA — Blind Faithfulness Annotation Guide (K=8 Dev Pilot)", ""),
    (
        "Rule 1 — Independence",
        "Complete this workbook entirely alone. Do NOT discuss items with the other annotator, "
        "use AI tools, inspect external papers, or copy comments/templates.",
    ),
    (
        "Rule 2 — Read-only fields",
        "Columns A–I are locked (including annotator_id). Only edit Columns J–N. "
        "Keep 'abstained' values as lowercase text.",
    ),
    (
        "Rule 3 — Faithfulness vs. Citation IDs",
        "Judge whether the factual claims in generated_answer are supported by "
        "supplied_evidence_text. Do NOT mark a factually supported claim unsupported solely "
        "because a cited chunk ID is malformed (note citation quirks in comments).",
    ),
    (
        "Rule 4 — Substantive items (abstained = false)",
        "Choose human_verdict from: supported (score=2: all material claims supported), "
        "partially_supported (score=1: some supported, some unsupported/contradicted), "
        "unsupported (score=0: main claims unsupported/contradicted). "
        "Leave abstention_appropriate BLANK.",
    ),
    (
        "Rule 5 — Abstained items (abstained = true)",
        "Set human_verdict = abstained. Leave human_faithfulness_score BLANK (never 0). "
        "Read ALL supplied excerpts carefully before choosing abstention_appropriate = true "
        "(evidence genuinely insufficient) or false (answerable from supplied excerpts).",
    ),
    (
        "Rule 6 — Unsupported claims",
        "Optional free text identifying unsupported/contradicted claims when verdict is "
        "partially_supported or unsupported. Leave blank otherwise.",
    ),
    (
        "Rule 7 — Comments",
        "Write concise comments independently in your own words referencing specific "
        "excerpts when useful.",
    ),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_single_workbook(
    items: Sequence[tuple[str, int, JudgeInput]],
    annotator_id: str,
    output_path: Path,
) -> dict[str, object]:
    wb = Workbook()

    # Tab 1: Read-only Instructions
    ws_inst = wb.active
    assert ws_inst is not None
    ws_inst.title = "Instructions"
    ws_inst.column_dimensions["A"].width = 36
    ws_inst.column_dimensions["B"].width = 110
    hdr_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True, size=12)
    for r_idx, (title, body) in enumerate(_INSTRUCTIONS_ROWS, start=1):
        c1 = ws_inst.cell(row=r_idx, column=1, value=title)
        c2 = ws_inst.cell(row=r_idx, column=2, value=body)
        c1.alignment = Alignment(wrap_text=True, vertical="top")
        c2.alignment = Alignment(wrap_text=True, vertical="top")
        c1.protection = Protection(locked=True)
        c2.protection = Protection(locked=True)
        if r_idx == 1:
            c1.fill = hdr_fill
            c2.fill = hdr_fill
            c1.font = hdr_font
            c2.font = hdr_font
            ws_inst.row_dimensions[r_idx].height = 28
        else:
            c1.font = Font(bold=True)
            ws_inst.row_dimensions[r_idx].height = 46
    ws_inst.protection.sheet = True

    # Tab 2: Blind_Worksheet
    ws = wb.create_sheet(title="Blind_Worksheet")
    lock_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    edit_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
    col_hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    col_hdr_font = Font(color="FFFFFF", bold=True)

    widths = [16, 12, 22, 34, 64, 40, 26, 11, 14, 21, 16, 30, 18, 36]
    for idx, (col_name, w) in enumerate(zip(WORKSHEET_COLUMNS, widths, strict=True), start=1):
        cell = ws.cell(row=1, column=idx, value=col_name)
        cell.fill = col_hdr_fill
        cell.font = col_hdr_font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        cell.protection = Protection(locked=True)
        ws.column_dimensions[cell.column_letter].width = w
    ws.row_dimensions[1].height = 28
    ws.freeze_panes = "E2"

    for row_offset, (item_id, disp_order, inp) in enumerate(items, start=2):
        values = [
            item_id,
            disp_order,
            inp.question_id,
            inp.question_text,
            _format_evidence_text(inp),
            inp.generated_answer,
            " | ".join(inp.cited_chunk_ids),
            "true" if inp.abstained else "false",
            annotator_id,
            "",
            "",
            "",
            "",
            "",
        ]
        for col_idx, val in enumerate(values, start=1):
            c = ws.cell(row=row_offset, column=col_idx, value=val)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.number_format = "@"  # Force plain text so Excel never rewrites true/false
            if col_idx <= 9:
                c.fill = lock_fill
                c.protection = Protection(locked=True)
            else:
                c.fill = edit_fill
                c.protection = Protection(locked=False)
        ws.row_dimensions[row_offset].height = 120

    last_row = len(items) + 1
    # Excel Data Validation dropdowns
    dv_verdict = DataValidation(
        type="list",
        formula1='"supported,partially_supported,unsupported,abstained"',
        allow_blank=True,
    )
    dv_verdict.promptTitle = "human_verdict"
    dv_verdict.prompt = "Select supported, partially_supported, unsupported, or abstained."
    ws.add_data_validation(dv_verdict)
    dv_verdict.add(f"J2:J{last_row}")

    dv_score = DataValidation(type="list", formula1='"2,1,0"', allow_blank=True)
    dv_score.promptTitle = "human_faithfulness_score"
    dv_score.prompt = "2=supported, 1=partially_supported, 0=unsupported; BLANK if abstained."
    ws.add_data_validation(dv_score)
    dv_score.add(f"K2:K{last_row}")

    dv_abst = DataValidation(type="list", formula1='"true,false"', allow_blank=True)
    dv_abst.promptTitle = "abstention_appropriate"
    dv_abst.prompt = "true/false ONLY when abstained=true; BLANK otherwise."
    ws.add_data_validation(dv_abst)
    dv_abst.add(f"M2:M{last_row}")

    # Conditional formatting for readability on verdicts
    green = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    amber = PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    red = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    slate = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws.conditional_formatting.add(
        f"J2:J{last_row}", CellIsRule(operator="equal", formula=['"supported"'], fill=green)
    )
    ws.conditional_formatting.add(
        f"J2:J{last_row}",
        CellIsRule(operator="equal", formula=['"partially_supported"'], fill=amber),
    )
    ws.conditional_formatting.add(
        f"J2:J{last_row}", CellIsRule(operator="equal", formula=['"unsupported"'], fill=red)
    )
    ws.conditional_formatting.add(
        f"J2:J{last_row}", CellIsRule(operator="equal", formula=['"abstained"'], fill=slate)
    )
    ws.protection.sheet = True
    ws.protection.formatColumns = False
    ws.protection.formatRows = False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    return {
        "annotator_id": annotator_id,
        "path": str(output_path),
        "sha256": _sha256_file(output_path),
        "row_count": len(items),
    }


def export_protected_blind_xlsx_pair(
    judge_inputs: Sequence[JudgeInput],
    output_dir: Path,
    seed: int = 42,
    id_prefix: str = "HVK8",
) -> dict[str, object]:
    """Export two protected blind XLSX workbooks (`annotator_01.xlsx`, `annotator_02.xlsx`)
    plus `annotation_item_map.jsonl` and `export_manifest.json` (zero judge/gold fields).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(judge_inputs, key=lambda x: x.question_id)

    base_items: list[tuple[str, JudgeInput]] = []
    for inp in ordered:
        digest = hashlib.sha256(f"{seed}:{inp.question_id}".encode()).hexdigest()[:10].upper()
        base_items.append((f"{id_prefix}_{digest}", inp))

    # Shared blind item IDs; independently randomized display order per annotator
    rng1 = random.Random(seed)
    order1 = list(base_items)
    rng1.shuffle(order1)
    items_1 = [(iid, idx, inp) for idx, (iid, inp) in enumerate(order1, start=1)]

    rng2 = random.Random(seed + 101)
    order2 = list(base_items)
    rng2.shuffle(order2)
    items_2 = [(iid, idx, inp) for idx, (iid, inp) in enumerate(order2, start=1)]

    wb1 = _write_single_workbook(items_1, "annotator_01", output_dir / "annotator_01.xlsx")
    wb2 = _write_single_workbook(items_2, "annotator_02", output_dir / "annotator_02.xlsx")

    imap_path = output_dir / "annotation_item_map.jsonl"
    with imap_path.open("w", encoding="utf-8", newline="\n") as handle:
        for item_id, inp in sorted(base_items, key=lambda x: x[0]):
            handle.write(
                canonical_json(
                    {
                        "annotation_item_id": item_id,
                        "question_id": inp.question_id,
                        "paper_id": inp.paper_id,
                        "abstained": inp.abstained,
                    }
                )
                + "\n"
            )

    manifest = {
        "export_version": "1.0.0",
        "seed": seed,
        "id_prefix": id_prefix,
        "item_count": len(base_items),
        "workbooks": [wb1, wb2],
        "item_map_path": str(imap_path),
        "item_map_sha256": _sha256_file(imap_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def convert_xlsx_to_csv(xlsx_path: Path, output_csv_path: Path) -> dict[str, object]:
    """Strictly convert `Blind_Worksheet` XLSX sheet to UTF-8 CSV without altering text."""
    wb = load_workbook(xlsx_path, data_only=True)
    if "Blind_Worksheet" not in wb.sheetnames:
        raise ValueError(f"Missing 'Blind_Worksheet' sheet in {xlsx_path}.")
    ws = wb["Blind_Worksheet"]

    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        raise ValueError(f"Empty 'Blind_Worksheet' sheet in {xlsx_path}.")
    header = tuple(str(c or "").strip() for c in rows[0])
    if header != WORKSHEET_COLUMNS:
        raise ValueError(
            f"Header mismatch in {xlsx_path}: got={header}, expected={WORKSHEET_COLUMNS}"
        )

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    data_rows: list[list[str]] = []
    for raw_r in rows[1:]:
        if all(c is None or str(c) == "" for c in raw_r):
            continue
        formatted: list[str] = []
        for c in raw_r:
            if c is None:
                formatted.append("")
            elif isinstance(c, bool):
                formatted.append("true" if c else "false")
            else:
                formatted.append(str(c))
        data_rows.append(formatted)

    with output_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(WORKSHEET_COLUMNS))
        writer.writerows(data_rows)

    return {
        "source_xlsx": str(xlsx_path),
        "output_csv": str(output_csv_path),
        "row_count": len(data_rows),
        "csv_sha256": _sha256_file(output_csv_path),
    }
