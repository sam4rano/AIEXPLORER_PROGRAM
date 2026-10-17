#!/usr/bin/env python3
"""Extract LaTeX math spans from DeepMath fields into text/math chunks.

Output: translated/deepmath_work/chunks.jsonl
Each row:
    {"id": "deepmath_000000",
     "final_answer": "...",
     "fields": {
        "question": {"text": "...", "chunks": [{"t": "...", "m": true}, ...]},
        "r1_solution_1": {...}
     }}

Math spans ($$..$$, r"[..]" blocks, r"(..)" blocks, $..$) are kept verbatim as m=true chunks;
everything else becomes m=false text chunks that get translated later.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "translated" / "deepmath_work"

MATH_PATTERNS = [
    (re.compile(r"\$\$(.+?)\$\$", re.DOTALL), "$$"),
    (re.compile(r"\\\[(.+?)\\\]", re.DOTALL), "\\["),
    (re.compile(r"\\\((.+?)\\\)", re.DOTALL), "\\("),
    (re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL), "$"),
]
# Currency guard: a single-$ span that is purely a number (e.g. "$2", "$80,000")
# is currency, not LaTeX math. Keep it as translatable text.
CURRENCY_RE = re.compile(r"^\d[\d,.]*\s*$")
# A non-math chunk needs at least one letter to be worth translating.
HAS_LETTER_RE = re.compile(r"[A-Za-z]")


def extract_math_spans(text: str) -> list[tuple[str, int, int]]:
    """Return non-overlapping (full, start, end) math spans."""
    candidates = []
    for pattern, _ in MATH_PATTERNS:
        for m in pattern.finditer(text):
            content = m.group(1)
            if "$" in m.group(0) and CURRENCY_RE.match(content):
                continue
            candidates.append((m.start(), m.end(), m.group(0)))
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    spans = []
    last_end = -1
    for start, end, full in candidates:
        if start >= last_end:
            spans.append((full, start, end))
            last_end = end
    spans.sort(key=lambda x: x[1])
    return spans


def split_into_chunks(text: str) -> list[dict]:
    """Split text into [{"t": ..., "m": bool}] covering it exactly."""
    spans = extract_math_spans(text)
    chunks = []
    prev = 0
    for full, start, end in spans:
        if start > prev:
            chunks.append({"t": text[prev:start], "m": False})
        chunks.append({"t": full, "m": True})
        prev = end
    if prev < len(text):
        chunks.append({"t": text[prev:], "m": False})
    return chunks


def main():
    ap = argparse.ArgumentParser(description="Extract LaTeX chunks from DeepMath")
    ap.add_argument("--input", default=str(ROOT_DIR / "deepmath.csv"))
    ap.add_argument("--limit", type=int, default=0,
                    help="Rows to process (0 = all)")
    ap.add_argument("--with-solutions", action="store_true",
                    help="Also extract chunks from r1_solution_1")
    args = ap.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = WORK_DIR / "chunks.jsonl"

    with open(args.input, "r", encoding="utf-8", newline="") as f, \
         open(out_path, "w", encoding="utf-8") as out:
        reader = csv.DictReader(f)
        written = 0
        for i, row in enumerate(reader):
            if args.limit and i >= args.limit:
                break
            rid = f"deepmath_{i:06d}"
            fields = {}
            for name in ["question", "r1_solution_1"]:
                if name == "r1_solution_1" and not args.with_solutions:
                    continue
                text = row.get(name, "") or ""
                fields[name] = {"text": text, "chunks": split_into_chunks(text)}
            out.write(json.dumps({
                "id": rid,
                "final_answer": row.get("final_answer", "") or "",
                "fields": fields,
            }, ensure_ascii=False) + "\n")
            written += 1

    n_chunks = 0
    n_math = 0
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            for fld in rec["fields"].values():
                n_chunks += len(fld["chunks"])
                n_math += sum(1 for c in fld["chunks"] if c["m"])
    print(f"Extracted {written} rows -> {out_path}")
    print(f"  {n_chunks} chunks total, {n_math} math chunks, {n_chunks - n_math} text chunks to translate")


if __name__ == "__main__":
    sys.exit(main())
