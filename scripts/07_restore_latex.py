#!/usr/bin/env python3
"""LaTeX restoration: fix Google-translated Yoruba by restoring LaTeX from English source.

Google Translate produces fluent Yoruba but corrupts LaTeX commands:
  \begin -> \bẹrẹ,  \end -> \opin,  \cases -> awọn ọran,  etc.

This script extracts pristine LaTeX from the English source and transplants it
into the corresponding positions in the Yoruba translation.
"""

import csv
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = ROOT_DIR / "translated"
OUTPUT_DIR = ROOT_DIR

SPLITS = ["top", "high", "medium", "low"]

# Patterns for LaTeX math blocks in order of priority
MATH_PATTERNS = [
    (re.compile(r"\$\$(.+?)\$\$", re.DOTALL), "$$", "$$"),
    (re.compile(r"\\\[(.+?)\\\]", re.DOTALL), "\\[", "\\]"),
    (re.compile(r"\\\((.+?)\\\)", re.DOTALL), "\\(", "\\)"),
    (re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL), "$", "$"),
]


def extract_math_spans(text: str) -> list[tuple[str, int, int]]:
    """Extract all non-overlapping math spans: (content, start, end)."""
    spans = []
    # Single-pass: find all match candidates, then filter overlaps
    candidates = []
    for pattern, open_delim, close_delim in MATH_PATTERNS:
        for m in pattern.finditer(text):
            candidates.append((m.start(), m.end(), m.group(0)))

    # Sort by start, filter overlaps (keep longest)
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    last_end = -1
    for start, end, full in candidates:
        if start >= last_end:
            spans.append((full, start, end))
            last_end = end
    spans.sort(key=lambda x: x[1])
    return spans


def restore_latex(english_text: str, yoruba_text: str) -> str:
    """Restore LaTeX in Yoruba text by matching math spans with English source.

    Strategy:
    1. Split English into [text_segment, math_segment, text_segment, ...]
    2. Split Yoruba similarly (find math delimiters by position pattern)
    3. Replace each Yoruba math segment with the corresponding English math segment
    """
    en_spans = extract_math_spans(english_text)
    if not en_spans:
        return yoruba_text

    yor_spans = extract_math_spans(yoruba_text)

    # If counts match, simple 1:1 replacement
    if len(en_spans) == len(yor_spans) and len(en_spans) > 0:
        result = list(yoruba_text)
        for (en_full, en_s, en_e), (yor_full, yor_s, yor_e) in zip(en_spans, yor_spans):
            # Replace Yoruba math with English math
            pad_s = max(0, yor_s - len(result) + len(yoruba_text))
            # Rebuild: result up to yor_s + English math + rest after yor_e
            pass  # use string reconstruction instead
        # Reconstruct string by replacing spans
        parts = []
        prev = 0
        for (en_full, en_s, en_e), (yor_full, yor_s, yor_e) in zip(en_spans, yor_spans):
            parts.append(yoruba_text[prev:yor_s])
            parts.append(en_full)
            prev = yor_e
        parts.append(yoruba_text[prev:])
        return "".join(parts)

    # Count mismatch: try fixing by finding $...$ pairs in Yoruba and replacing
    # with English math sequentially
    if len(en_spans) > 0 and len(yor_spans) > 0:
        min_len = min(len(en_spans), len(yor_spans))
        parts = []
        prev = 0
        for i in range(min_len):
            en_full, _, _ = en_spans[i]
            yor_full, yor_s, yor_e = yor_spans[i]
            parts.append(yoruba_text[prev:yor_s])
            parts.append(en_full)
            prev = yor_e
        parts.append(yoruba_text[prev:])
        return "".join(parts)

    # No math in Yoruba found but English has math: try to find corrupt markers
    if len(en_spans) > 0 and len(yor_spans) == 0:
        result = yoruba_text
        for en_full, _, _ in en_spans:
            result = _fix_common_corruption(result)
    return yoruba_text


def _fix_common_corruption(yoruba_text: str) -> str:
    """Fix well-known Google Translate LaTeX corruptions."""
    fixes = [
        ("\\bẹrẹ", "\\begin"),
        ("\\opin", "\\end"),
        ("{awọn ọran}", "{cases}"),
        ("{awọn oran}", "{cases}"),
        ("{alaye}", "{aligned}"),
        ("{idogba}", "{equation}"),
        ("\\ igun", "\\angle "),
        ("\\ alaye", "\\text "),
        # Fix spaces after $ before \
        (r"$\s+\\", r"$\\"),
    ]
    result = yoruba_text
    for old, new in fixes:
        result = result.replace(old, new)

    # Fix unbalanced $: if odd count, remove last unmatched $
    single_dollar = len(re.findall(r"(?<!\$)\$(?!\$)", result))
    if single_dollar % 2 != 0:
        # Remove last unmatched $
        parts = result.rsplit("$", 1)
        if len(parts) == 2 and not parts[1].startswith("$"):
            result = parts[0] + parts[1]

    return result


def process_split(split: str):
    en_csv = ROOT_DIR / f"polymath_en_{split}.csv"
    yor_google_csv = TRANSLATED_DIR / f"polymath_yor_{split}.csv"
    out_csv = OUTPUT_DIR / f"polymath_yor_{split}.csv"

    if not en_csv.exists():
        print(f"SKIP {split}: English CSV not found")
        return
    if not yor_google_csv.exists():
        print(f"SKIP {split}: Google-translated CSV not found at {yor_google_csv}")
        return

    # Load English
    en_rows = {}
    with open(en_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            en_rows[row["id"]] = row["question"]

    # Load Google Translate Yoruba
    rows = []
    with open(yor_google_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            rows.append(row)

    total = len(rows)
    fixed_count = 0

    for row in rows:
        rid = row["id"]
        en_text = en_rows.get(rid, "")
        if not en_text:
            continue

        # Get Yoruba text (may be in question_yor or question column)
        yor_text = row.get("question_yor", row.get("question", ""))

        if not yor_text:
            continue

        # Check if LaTeX is already correct
        en_spans = extract_math_spans(en_text)
        yor_spans = extract_math_spans(yor_text)

        if len(en_spans) != len(yor_spans) or _has_translated_commands(yor_text):
            restored = restore_latex(en_text, yor_text)
            if restored != yor_text:
                row["question_yor"] = restored
                fixed_count += 1
        else:
            # LaTeX looks fine, just copy as question_yor
            if "question_yor" not in row or not row.get("question_yor"):
                row["question_yor"] = yor_text

    # Save
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "question_yor", "answer"],
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "id": row["id"],
                "question": row.get("question", ""),
                "question_yor": row.get("question_yor", ""),
                "answer": row["answer"],
            })

    print(f"{split}: {fixed_count}/{total} rows had LaTeX restored -> {out_csv}")


def _has_translated_commands(text: str) -> bool:
    """Check if text has Google-translated LaTeX commands."""
    corruptions = ["\\bẹrẹ", "\\opin", "\\awọn", "\\ipari", "{awọn ọran}",
                   "{awọn oran}", "{alaye}"]
    return any(c in text for c in corruptions)


def main():
    print("LaTeX Restoration: Google Translate Yoruba + English LaTeX\n")
    for split in SPLITS:
        process_split(split)
    print("\nDone. Fixed CSV files saved to project root.")


if __name__ == "__main__":
    main()
