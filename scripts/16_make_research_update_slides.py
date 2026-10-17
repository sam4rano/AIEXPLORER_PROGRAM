#!/usr/bin/env python3
"""Build a 2-slide research-update deck from the current project status.

Output: research_update.pptx (16:9, two slides + speaker notes).
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ACCENT = RGBColor(0x1F, 0x3B, 0x73)
MUTED = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x20, 0x20, 0x20)
TITLE = "PluraMath Yorùbá"
SUBTITLE = "Extending math-reasoning evaluation to a low-resource language"


def add_subtitle(slide, text) -> None:
    box = slide.shapes.add_textbox(Inches(0.7), Inches(1.05), Inches(11.9), Inches(0.5))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(16)
    r.font.italic = True
    r.font.color.rgb = MUTED


def add_bullets(slide, top, items, size=18, left=0.7, width=11.9) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(4.5))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for text, level in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(8)
        r = p.add_run()
        r.text = ("• " if level == 0 else "– ") + text
        r.font.size = Pt(size if level == 0 else size - 2)
        r.font.color.rgb = DARK if level == 0 else MUTED


def add_heading(slide, text) -> None:
    box = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(11.9), Inches(0.9))
    p = box.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = ACCENT


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_footer(slide, text: str) -> None:
    box = slide.shapes.add_textbox(Inches(0.7), Inches(6.95), Inches(11.9), Inches(0.4))
    r = box.text_frame.paragraphs[0].add_run()
    r.text = text
    r.font.size = Pt(12)
    r.font.color.rgb = MUTED


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    add_heading(s1, "What we're doing & what's done")
    add_subtitle(s1, f"{TITLE} — {SUBTITLE}")
    add_bullets(
        s1,
        1.65,
        [
            ("Goal: translate the PolyMath benchmark (500 competition math problems) into Yorùbá and measure how much accuracy LLMs lose.", 0),
            ("Why: multilingual evaluation is dominated by high-resource languages; Yorùbá is under-served.", 0),
            ("Hard part: math is written in LaTeX — a literal translation destroys the formulas.", 0),
            ("Our fix: mask each formula as a placeholder → translate the prose → restore the math exactly.", 0),
            ("Status: 100% translated — 500/500 questions (125 each of low / medium / high / top).", 0),
            ("Automated QA: 96% of rows clean; 18 flagged and queued for human review.", 1),
            ("Hand-off ready: 4 Word review tables for Yorùbá-speaking reviewers.", 1),
            ("Bonus: 103,000 math instructions translated for future instruction-tuning.", 0),
        ],
    )
    add_notes(
        s1,
        "Lead with the goal and the LaTeX challenge, then land the headline: the dataset is 100% "
        "translated and ready for native-speaker review. Keep the 'mask/restore' line simple.",
    )
    add_footer(s1, "Research project update  ·  [Your name]  ·  [Date]")

    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    add_heading(s2, "Early results & next steps")
    add_bullets(
        s2,
        1.3,
        [
            ("Pilot: 7 open models × 40 questions (10 per level) under the PluraMath zero-shot protocol.", 0),
            ("Best so far: qwen3-235b (DW-ACC 34.7); even strong open models drop sharply at the hardest level.", 0),
        ],
        size=18,
    )

    rows = [
        ["Model", "Low", "Med", "High", "Top", "DW-ACC"],
        ["qwen3-235b", "80%", "60%", "60%", "10%", "34.7"],
        ["gpt-oss-120b", "30%", "10%", "70%", "10%", "27.3"],
        ["qwen3.5-9b", "60%", "50%", "40%", "10%", "26.7"],
        ["qwen3.5-35b", "50%", "60%", "50%", "0%", "24.7"],
        ["gpt-oss-20b", "70%", "30%", "40%", "0%", "19.3"],
        ["gemma-3-27b", "70%", "30%", "20%", "0%", "14.0"],
        ["r1-distill-70b", "70%", "20%", "10%", "0%", "10.0"],
    ]
    tbl_shape = s2.shapes.add_table(len(rows), len(rows[0]), Inches(0.7), Inches(2.55), Inches(12.0), Inches(2.6))
    table = tbl_shape.table
    for c, w in enumerate([3.6, 1.6, 1.6, 1.6, 1.6, 2.0]):
        table.columns[c].width = Inches(w)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = val
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.CENTER if c else PP_ALIGN.LEFT
            for run in para.runs:
                run.font.size = Pt(14)
                run.font.bold = r == 0
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r == 0 else DARK

    add_bullets(
        s2,
        5.35,
        [
            ("Next: native-speaker review → full 500-question run → English baseline for comparison.", 0),
            ("Ask: Yorùbá speakers to review wording; and compute time for the full benchmark.", 0),
        ],
        size=17,
    )
    add_notes(
        s2,
        "These are 8%-coverage pilot numbers, not final rankings — say this explicitly. Highlight the "
        "near-zero 'Top' row and the absence of an English baseline as the story for the full run.",
    )
    add_footer(s2, "Research project update  ·  [Your name]  ·  [Date]")

    s3 = prs.slides.add_slide(prs.slide_layouts[6])
    add_heading(s3, "Planned extension: numerals → fine-tuning → prompting")
    add_subtitle(s3, "Proposed next phase — not yet started")
    add_bullets(
        s3,
        1.7,
        [
            ("Two Yorùbá variants: (a) digits kept as-is (current output); (b) numerals written in Yorùbá words — 1 → ọ̀kan, 16 → ẹ̀rúndínlógún.", 0),
            ("Open question: does in-language number representation help or hurt math reasoning?", 1),
            ("Fine-tune CohereLabs/tiny-aya-l2-thinker on the translated data → test whether its reasoning traces adapt and it beats prompted baselines.", 0),
            ("Then compare the three PluraMath prompting setups on the Yorùbá set:", 0),
            ("Base — problem and reasoning both in Yorùbá", 1),
            ("Base+EN-CoT — Yorùbá problem, reasoning instructed in English", 1),
            ("Backtranslated — problem translated back to English, solved there", 1),
            ("Focus experiment: Yorùbá question + Yorùbá reasoning on the numeral-translated data (1 → ọ̀kan) vs the digit version.", 0),
            ("Status: proposed. Needs a numeral-translation pass, fine-tuning, and evaluation compute.", 0),
        ],
        size=16,
    )
    add_notes(
        s3,
        "Frame this as the experimental next phase: (1) translate numerals into Yorùbá words, "
        "(2) fine-tune tiny-aya-l2-thinker and inspect whether reasoning traces become Yorùbá, "
        "(3) compare the paper's three prompting setups (Base, EN-CoT, Backtranslated) on the "
        "numeral version. Note Yorùbá uses a vigesimal (base-20, subtractive) numeral system, so "
        "this needs careful native-speaker validation.",
    )
    add_footer(s3, "Research project update  ·  [Your name]  ·  [Date]")

    out = Path(__file__).resolve().parent.parent / "research_update.pptx"
    prs.save(out)
    return out


if __name__ == "__main__":
    print("wrote", build())
