#!/usr/bin/env python3
"""Add a cached English backtranslation column to the derived evaluation CSV.

Uses Google Translate through deep-translator. The source master is never
modified. LaTeX spans are masked before translation and restored verbatim.
Write a separate backtranslated snapshot so the original benchmark hash stays fixed.
"""

import csv
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from deep_translator import GoogleTranslator


ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "translated" / "yor_all_eval_v1.csv"
CACHE_PATH = ROOT / "translated" / "yor_all_eval_v1_backtranslation_cache.jsonl"
OUTPUT_PATH = CSV_PATH.with_name("yor_all_eval_v1_backtranslated.csv")
REPORT_PATH = ROOT / "translated" / "yor_all_eval_v1_backtranslation_report.json"
MATH_PATTERNS = [
    re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
    re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
    re.compile(r"\\\((.+?)\\\)", re.DOTALL),
    re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL),
]


def mask_math(text: str) -> tuple[str, list[str]]:
    spans = []
    for pattern in MATH_PATTERNS:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end(), match.group(0)))
    spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    selected, end = [], -1
    for start, stop, value in spans:
        if start >= end:
            selected.append((start, stop, value))
            end = stop
    out, previous = [], 0
    values = []
    for index, (start, stop, value) in enumerate(selected):
        out.extend((text[previous:start], f"<M{index}>"))
        values.append(value)
        previous = stop
    out.append(text[previous:])
    return "".join(out), values


def restore_math(text: str, spans: list[str]) -> str:
    positions = [text.find(f"<M{i}>") for i in range(len(spans))]
    if any(pos < 0 or text.count(f"<M{i}>") != 1 for i, pos in enumerate(positions)):
        raise ValueError("Google Translate changed or dropped a protected math token")
    if positions != sorted(positions):
        raise ValueError("Google Translate reordered protected math tokens")
    for i, span in enumerate(spans):
        text = text.replace(f"<M{i}>", span)
    if re.search(r"<M\d+>", text):
        raise ValueError("Unmatched protected math token remains")
    return text


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache() -> dict[tuple[str, str], str]:
    cache = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                cache[(item["id"], item["source_sha256"])] = item["translation"]
            except (json.JSONDecodeError, KeyError):
                continue
    return cache


def main() -> None:
    input_csv_sha256 = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
    with CSV_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    required = {"id", "question_yor_num_words"}
    if not rows or not required.issubset(fields):
        raise SystemExit(f"{CSV_PATH} must contain {sorted(required)}")
    if len(rows) != 500 or len({row["id"] for row in rows}) != 500:
        raise SystemExit("Expected exactly 500 unique benchmark rows")

    cache = load_cache()
    translator = GoogleTranslator(source="yo", target="en")
    new_cache_entries = []
    translations = {}
    for index, row in enumerate(rows, 1):
        original = row["question_yor_num_words"]
        digest = source_hash(original)
        cached = cache.get((row["id"], digest))
        if cached:
            translations[row["id"]] = cached
            continue
        masked, spans = mask_math(original)
        error = None
        for attempt in range(4):
            try:
                translated = translator.translate(masked)
                if not translated:
                    raise ValueError("empty translation")
                restored = restore_math(translated, spans)
                translations[row["id"]] = restored
                new_cache_entries.append({
                    "id": row["id"], "source_sha256": digest,
                    "translation": restored, "translator": "Google Translate",
                    "translated_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                error = None
                break
            except Exception as exc:  # cache each success; retries are bounded
                error = exc
                if attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
        if error is not None:
            raise SystemExit(f"{row['id']}: translation failed after retries: {error}")
        with CACHE_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(new_cache_entries[-1], ensure_ascii=False) + "\n")
        time.sleep(0.25)
        if index % 25 == 0:
            print(f"Translated/cached {index}/500 rows", flush=True)

    for row in rows:
        row["question_en_backtranslated"] = translations[row["id"]]
    if "question_en_backtranslated" not in fields:
        fields.append("question_en_backtranslated")
    temp_path = OUTPUT_PATH.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(OUTPUT_PATH)

    report = {
        "dataset": str(OUTPUT_PATH.relative_to(ROOT)),
        "translator": "Google Translate via deep-translator",
        "translated_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows),
        "input_evaluation_csv_sha256": input_csv_sha256,
        "translation_cache_sha256": hashlib.sha256(CACHE_PATH.read_bytes()).hexdigest(),
        "evaluation_csv_sha256": hashlib.sha256(OUTPUT_PATH.read_bytes()).hexdigest(),
        "latex_protected": True,
        "source_master_modified": False,
        "review_status": "machine-generated; Yorùbá-speaker review pending",
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
