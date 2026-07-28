#!/usr/bin/env python3
"""Translate PolyMath English questions to Yoruba using Gemini API with precise LaTeX preservation."""

import os
import time
import csv
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not found in environment or .env file")

client = genai.Client(api_key=API_KEY)
MODEL = "gemini-2.0-flash"

SCRIPT_DIR = Path(__file__).resolve().parent
TRANSLATED_DIR = SCRIPT_DIR.parent / "translated"
TRANSLATED_DIR.mkdir(exist_ok=True)

SPLITS = ["top", "high", "medium", "low"]

SYSTEM_INSTRUCTION = """You are a professional translator translating math word problems from English to Yoruba.

CRITICAL RULES — follow them precisely:

1. LaTeX math mode (text between $...$, $$...$$, \\(...\\), and \\[...\\]) MUST be preserved EXACTLY as-is.
   - Do NOT translate any character inside math mode.
   - Do NOT add or remove spaces inside math mode.
   - Do NOT modify LaTeX commands like \\begin, \\end, \\frac, \\sqrt, \\boxed, \\text, \\textbf, \\alpha, \\sin, \\cos, \\int, \\sum, \\left, \\right, \\overline, \\overrightarrow, \\triangle, \\angle, \\ldots, \\cdots, \\vdots, \\geq, \\leq, \\neq, \\subset, \\subseteq, \\mathbb, \\mathcal, etc.

2. Only translate the plain English text OUTSIDE math mode.

3. For \\text{...} inside math mode, keep the English text inside unchanged.

4. For punctuation adjacent to math mode (commas, periods, parentheses), translate normally.

5. Use proper Yoruba mathematical terminology. For example:
   - "triangle" → "igun mẹta" or "onigun mẹta"
   - "circle" → "iyika" or "Circle"
   - "angle" → "igun"
   - "find" → "wa"
   - "given that" → "fun pe"
   - "sum" → "apao"
   - "product" → "ọja" or "àpapọ"
   - "equation" → "idogba"
   - "function" → "iṣẹ"
   - "value" → "iye"
   - "area" → "agbegbe"
   - "length" → "gigun"
   - "point" → "ojuami"
   - "line" → "ila"
   - "integer" → "odidi"
   - "number" → "nọmba"
   - "real number" → "nọmba gidi"
   - "positive" → "rere"
   - "negative" → "odi"
   - "probability" → "iṣeeṣe"
   - "set" → "eto"
   - "solution" → "ojutu"
   - "prove" or "show" → "fihan"
   - "determine" → "pinnu"
   - "respectively" → "ni atẹle"
   - "satisfy" → "ni itẹlọrun"
   - "root" → "gboñgbo"
   - "coefficient" → "olùsọdipúpọ"
   - "matrix" → "matrix"
   - "vector" → "vector"
   - "sequence" → "ọkọọkan"

6. Output ONLY the translated question text — no explanations, notes, or commentary."""

def translate_question(english_text: str, row_idx: int = 0, max_retries: int = 3) -> str:
    """Translate a single question using Gemini. Retry on failure, fall back to original."""
    user_prompt = f"Translate this English math problem to Yoruba:\n\n{english_text}"

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,
                    max_output_tokens=8192,
                ),
            )
            result = response.text.strip()
            if result:
                return result
            else:
                print(f"  WARNING: Empty response at row {row_idx}, attempt {attempt+1}")
        except Exception as e:
            print(f"  ERROR at row {row_idx}, attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                sleep_time = (attempt + 1) * 5
                print(f"  Retrying in {sleep_time}s...")
                time.sleep(sleep_time)

    print(f"  FAILED: Returning original English for row {row_idx}")
    return english_text


def process_split(split: str):
    src_csv = SCRIPT_DIR / f"polymath_en_{split}.csv"
    out_csv = TRANSLATED_DIR / f"polymath_yor_{split}.csv"

    if not src_csv.exists():
        print(f"Skipping {split}: {src_csv} not found")
        return

    rows = []
    with open(src_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    total = len(rows)
    print(f"\n{'='*60}")
    print(f"Translating {split} ({total} rows) with Gemini...")
    print(f"{'='*60}")

    # Load existing progress if output file already exists (checkpoint resume)
    translated_count = 0
    if out_csv.exists():
        with open(out_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing = list(reader)
        if existing and len(existing) <= total:
            for i, existing_row in enumerate(existing):
                if i < total and existing_row.get("question_yor"):
                    rows[i]["question_yor"] = existing_row["question_yor"]
                    translated_count += 1
            print(f"Resuming from checkpoint: {translated_count}/{total} already translated")

    for i, row in enumerate(rows):
        if "question_yor" in row and row["question_yor"]:
            continue

        print(f"  [{i+1}/{total}] {row['id']} ", end="", flush=True)

        yor_text = translate_question(row["question"], row_idx=i)
        row["question_yor"] = yor_text

        print(f"({len(yor_text)} chars)")

        # Save checkpoint every 10 rows
        if (i + 1) % 10 == 0:
            _save_checkpoint(out_csv, rows)
            print(f"  --- checkpoint saved ({i+1}/{total}) ---")

        time.sleep(0.5)  # rate limit

    _save_checkpoint(out_csv, rows)
    print(f"  DONE: saved {out_csv}")
    print(f"  Original: {len(rows)} rows")

    # Also save Arrow format for consistency with existing scripts
    try:
        from datasets import Dataset
        ds_data = {
            "id": [r["id"] for r in rows],
            "question": [r.get("question_yor", r["question"]) for r in rows],
            "answer": [r["answer"] for r in rows],
        }
        ds = Dataset.from_dict(ds_data)
        ds.save_to_disk(str(TRANSLATED_DIR.parent / f"polymath_yor_{split}"))
        print(f"  Arrow dataset saved to polymath_yor_{split}/")
    except Exception as e:
        print(f"  WARNING: Could not save Arrow format: {e}")


def _save_checkpoint(out_path: Path, rows: list):
    fieldnames = ["id", "question", "question_yor", "answer"]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "id": row["id"],
                "question": row["question"],
                "question_yor": row.get("question_yor", ""),
                "answer": row["answer"],
            })


def main():
    for split in SPLITS:
        process_split(split)
    print("\nAll translations complete!")


if __name__ == "__main__":
    main()
