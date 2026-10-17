#!/usr/bin/env python3
"""Export the Yoruba Polymath splits (low/medium/high/top) to .docx tables.

Each split becomes a landscape Word document with a 4-column table
(ID, English question, Yoruba translation, answer) so a translator can
review and correct row by row.
"""

import csv
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Cm, Pt, RGBColor

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = ROOT_DIR / "translated"
OUTPUT_DIR = TRANSLATED_DIR / "docx"

SPLITS = ["top", "high", "medium", "low"]
LEVEL_LABELS = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "top": "Top",
}
COLUMNS = [
    ("ID", 2.0),
    ("Question (English)", 9.0),
    ("Ìtumọ̀ Yorùbá", 9.0),
    ("Answer", 4.5),
]
FONT_NAME = "Calibri"
FONT_SIZE = Pt(9)


def sanitize(text: str) -> str:
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text or "")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def set_cell_text(cell, text: str) -> None:
    cell.text = ""
    parts = sanitize(text).split("\n")
    for i, part in enumerate(parts):
        para = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        para.paragraph_format.space_after = Pt(2)
        run = para.add_run(part)
        run.font.name = FONT_NAME
        run.font.size = FONT_SIZE


def style_header_row(row) -> None:
    for cell in row.cells:
        for para in cell.paragraphs:
            for run in para.runs:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cell._tc.get_or_add_tcPr().append(_shading("2F5496"))


def _shading(fill: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    return shd


def export_split(split: str) -> Path:
    src = TRANSLATED_DIR / f"polymath_yor_{split}.csv"
    with open(src, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = section.right_margin = Cm(1.5)
    section.top_margin = section.bottom_margin = Cm(1.5)

    heading = doc.add_heading(f"Polymath Yorùbá — {LEVEL_LABELS[split]} split", level=1)
    heading.runs[0].font.size = Pt(16)
    subtitle = doc.add_paragraph(
        f"{len(rows)} questions · source: {src.name} · columns: English source, "
        "current Yoruba translation, expected answer"
    )
    subtitle.runs[0].font.size = Pt(9)
    subtitle.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    note = doc.add_paragraph(
        "Note: LaTeX between $…$ is math markup — keep it unchanged when editing "
        "the Yoruba text."
    )
    note.runs[0].font.size = Pt(9)
    note.runs[0].font.italic = True
    note.runs[0].font.color.rgb = RGBColor(0x59, 0x59, 0x59)

    table = doc.add_table(rows=1, cols=len(COLUMNS))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    header_cells = table.rows[0].cells
    for cell, (title, width) in zip(header_cells, COLUMNS):
        set_cell_text(cell, title)
        cell.width = Cm(width)
    style_header_row(table.rows[0])
    table.rows[0]._tr.get_or_add_trPr().append(_repeat_header())

    for record in rows:
        cells = table.add_row().cells
        values = [
            record.get("id", ""),
            record.get("question", ""),
            record.get("question_yor", ""),
            record.get("answer", ""),
        ]
        for cell, value, (_, width) in zip(cells, values, COLUMNS):
            set_cell_text(cell, value)
            cell.width = Cm(width)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / f"polymath_yor_{split}.docx"
    doc.save(out)
    return out


def _repeat_header():
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tr_pr = OxmlElement("w:tblHeader")
    tr_pr.set(qn("w:val"), "true")
    return tr_pr


def main() -> None:
    for split in SPLITS:
        out = export_split(split)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
