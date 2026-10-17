#!/usr/bin/env python3
"""Reassemble translated DeepMath chunks and validate LaTeX integrity.

Reads:  translated/deepmath_work/chunks.jsonl      (English source)
        translated/deepmath_work/translated.jsonl  (Yoruba chunks)
Writes: translation_deepmath.csv
        (id, question, question_yor, final_answer)

Only the question field is translated; final_answer (pure math/LaTeX) passes
through unchanged. r1_solution_1 is not included.

Validation: math chunks in the translation must equal the English source's math
spans verbatim, and $/$$ delimiters must stay balanced.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "translated" / "deepmath_work"

SINGLE_DOLLAR_RE = re.compile(r"(?<!\$)\$(?!\$)")
DOUBLE_DOLLAR_RE = re.compile(r"\$\$")

MATH_PATTERNS = [
    re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
    re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
    re.compile(r"\\\((.+?)\\\)", re.DOTALL),
    re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL),
]
CURRENCY_RE = re.compile(r"^\d[\d,.]*\s*$")


def join_chunks(chunks: list[dict]) -> str:
    return "".join(c["t"] for c in chunks)


def extract_math_spans(text: str) -> list[str]:
    candidates = []
    for p in MATH_PATTERNS:
        for m in p.finditer(text):
            content = m.group(1)
            if "$" in m.group(0) and CURRENCY_RE.match(content):
                continue
            candidates.append((m.start(), m.end(), m.group(0)))
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    spans = []
    last_end = -1
    for start, end, full in candidates:
        if start >= last_end:
            spans.append(full)
            last_end = end
    return spans


def check_balanced(text: str) -> list[str]:
    issues = []
    if len(SINGLE_DOLLAR_RE.findall(text)) % 2 != 0:
        issues.append("odd single $")
    if len(DOUBLE_DOLLAR_RE.findall(text)) % 2 != 0:
        issues.append("odd $$")
    return issues


def validate(orig: str, trans: str) -> list[str]:
    issues = []
    if extract_math_spans(orig) != extract_math_spans(trans):
        issues.append("math span mismatch")
    issues.extend(check_balanced(trans))
    return issues


def main():
    ap = argparse.ArgumentParser(description="Reassemble DeepMath Yoruba CSV + validate")
    ap.add_argument("--chunks", default=str(WORK_DIR / "chunks.jsonl"))
    ap.add_argument("--translated", default=str(WORK_DIR / "translated.jsonl"))
    ap.add_argument("--output", default=str(ROOT_DIR / "translation_deepmath.csv"))
    args = ap.parse_args()

    if not Path(args.translated).exists():
        sys.exit(f"Missing {args.translated} -- run 09_translate_deepmath.py first")

    en_by_id = {}
    if Path(args.chunks).exists():
        with open(args.chunks, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                en_by_id[rec["id"]] = rec

    fieldnames = ["id", "question", "question_yor", "final_answer"]
    rows = []
    n_issue_rows = 0
    issue_by_field = {"question": 0}
    no_source = 0

    with open(args.translated, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            src = en_by_id.get(rec["id"])
            if src is None:
                no_source += 1
                src_fields = {}
            else:
                src_fields = src.get("fields", {})

            out = {
                "id": rec["id"],
                "question": "",
                "question_yor": "",
                "final_answer": rec.get("final_answer", ""),
            }
            row_issues = False
            for fname, chunks in rec["fields"].items():
                if fname != "question":
                    continue
                yor_text = join_chunks(chunks)
                en_text = src_fields.get(fname, {}).get("text", "")
                out["question"] = en_text
                out["question_yor"] = yor_text
                issues = validate(en_text, yor_text)
                if issues:
                    row_issues = True
                    issue_by_field[fname] += 1
            if row_issues:
                n_issue_rows += 1
            rows.append(out)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {args.output}")
    if no_source:
        print(f"Warning: {no_source} rows had no English source for validation")
    print(f"Rows with issues: {n_issue_rows}/{len(rows)} "
          f"(question={issue_by_field['question']})")


if __name__ == "__main__":
    sys.exit(main())
