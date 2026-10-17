#!/usr/bin/env python3
"""Prepare the auditable Yorùbá number-word evaluation input.

Reads translated/yor_all_new.csv without modifying it and writes a 500-item
standard benchmark view. The evaluation input is named question_yor_num_words
and derives only from yor_num_translated. Exact repeated Yorùbá word glosses
in parentheses are removed; other parenthetical text is retained.
"""

import csv
import json
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "translated" / "yor_all_new.csv"
OUTPUT = ROOT / "translated" / "yor_all_eval_v1.csv"
REPORT = ROOT / "translated" / "yor_all_eval_v1_cleaning_report.json"
LEVELS = ("low", "medium", "high", "top")
ID_RE = re.compile(r"^(low|medium|high|top)-en-(\d+)$")
DUPLICATE_PAREN_WORD = re.compile(r"(?P<word>[^\s()]+)[ \t]+\((?P=word)\)")
YORUBA_SPECIFIC = set("ẹọṣẸỌṢ")


def clean_duplicate_word_glosses(text: str) -> tuple[str, list[str]]:
    """Remove only exact repeated parenthetical Yorùbá word glosses."""
    removed: list[str] = []

    def replace(match: re.Match) -> str:
        word = match.group("word")
        decomposed = unicodedata.normalize("NFD", word)
        is_yoruba_word = any(char in YORUBA_SPECIFIC for char in word) or any(
            unicodedata.category(char) == "Mn" for char in decomposed
        )
        if is_yoruba_word:
            removed.append(match.group(0))
            return word
        return match.group(0)

    return DUPLICATE_PAREN_WORD.sub(replace, text), removed


def main() -> None:
    with SOURCE.open(encoding="utf-8", newline="") as handle:
        source_rows = list(csv.DictReader(handle))

    required = {"id", "question", "question_yor", "answer", "yor_num_translated"}
    actual = set(source_rows[0]) if source_rows else set()
    missing = sorted(required - actual)
    if missing:
        raise SystemExit(f"{SOURCE} is missing required columns: {missing}")

    selected: dict[str, list[tuple[int, dict[str, str]]]] = {level: [] for level in LEVELS}
    excluded: list[str] = []
    seen: set[str] = set()
    for row in source_rows:
        item_id = row["id"].strip()
        if item_id in seen:
            raise SystemExit(f"Duplicate ID in source: {item_id}")
        seen.add(item_id)
        match = ID_RE.fullmatch(item_id)
        if not match:
            excluded.append(item_id)
            continue
        level, index_text = match.groups()
        index = int(index_text)
        if index >= 125:
            excluded.append(item_id)
            continue
        if not (row["question_yor"] or "").strip() or not (row["yor_num_translated"] or "").strip():
            raise SystemExit(f"{item_id}: missing Yorùbá condition text")
        selected[level].append((index, row))

    for level in LEVELS:
        selected[level].sort(key=lambda pair: pair[0])
        indices = [index for index, _ in selected[level]]
        if indices != list(range(125)):
            raise SystemExit(
                f"{level}: expected IDs {level}-en-0 through {level}-en-124; "
                f"found {len(indices)} rows"
            )

    output_rows: list[dict[str, str]] = []
    edits: list[dict[str, str]] = []
    for level in LEVELS:
        for _, row in selected[level]:
            words_text, removed = clean_duplicate_word_glosses(row["yor_num_translated"])
            for span in removed:
                edits.append({"id": row["id"], "removed_span": span})
            output_rows.append({
                "id": row["id"],
                "split": level,
                "question_en": row["question"],
                "question_yor_num_words": words_text,
                "answer": row["answer"],
            })

    fieldnames = [
        "id", "split", "question_en", "question_yor_num_words",
        "answer",
    ]
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    report = {
        "source": str(SOURCE.relative_to(ROOT)),
        "output": str(OUTPUT.relative_to(ROOT)),
        "source_row_count": len(source_rows),
        "standard_benchmark_row_count": len(output_rows),
        "excluded_nonstandard_ids": excluded,
        "rows_per_split": {level: len(selected[level]) for level in LEVELS},
        "conditions": {
            "question_yor_num_words": (
                "Copied from yor_num_translated; exact repeated Yorùbá word "
                "glosses in parentheses removed. Other parentheses retained."
            ),
        },
        "removed_duplicate_word_glosses": len(edits),
        "edits": edits,
        "source_modified": False,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(OUTPUT),
        "report": str(REPORT),
        "rows": len(output_rows),
        "rows_per_split": report["rows_per_split"],
        "excluded_ids": excluded,
        "removed_duplicate_word_glosses": len(edits),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
