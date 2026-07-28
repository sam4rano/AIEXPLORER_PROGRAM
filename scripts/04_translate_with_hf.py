#!/usr/bin/env python3
"""Translate PolyMath English questions to Yoruba using HuggingFace Inference API.

Uses huggingface_hub's InferenceClient for reliable chat completions.
Models: google/gemma-3-27b-it (primary) or Qwen/Qwen2.5-72B-Instruct.
"""

import os
import csv
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

os.environ.setdefault(
    "SSL_CERT_FILE",
    os.path.join(os.path.dirname(__file__), "..", "venv/lib/python3.14/site-packages/certifi/cacert.pem")
)

from dotenv import load_dotenv
load_dotenv()

if not os.getenv("HF_TOKEN"):
    raise RuntimeError("HF_TOKEN not found in .env")

from huggingface_hub import InferenceClient

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = ROOT_DIR / "translated"
TRANSLATED_DIR.mkdir(exist_ok=True)

SPLITS = ["top", "high", "medium", "low"]
MODEL = "google/gemma-3-27b-it"

SYSTEM_INSTRUCTION = """You are a professional translator translating math word problems from English to Yoruba.

CRITICAL RULES -- follow them precisely:

1. Copy ALL LaTeX code EXACTLY without any changes. LaTeX includes:
   - Inline math: $...$  (e.g., $x^2$, $\\frac{1}{2}$, $b>9$)
   - Display math: $$...$$ and \\[...\\]
   - Commands: \\begin, \\end, \\frac, \\sqrt, \\boxed, \\text, \\alpha, \\sin, \\cos,
     \\int, \\sum, \\left, \\right, \\triangle, \\angle, \\geq, \\leq, \\neq, etc.
   - EVERYTHING between dollar signs stays in English, unchanged.

2. IMPORTANT: A lone $ followed by a number (like $2, $80,000) IS a currency symbol,
   NOT LaTeX math mode. Translate it as a currency: keep the $ sign, translate the number
   words normally. Do NOT treat $2 as a math delimiter.

3. Only translate plain English text that is NOT inside $...$, $$...$$, \\(...\\), or \\[...\\].

4. Use correct Yoruba mathematical terms:
   - "triangle" -> "onigun mẹta", "circle" -> "iyika", "angle" -> "igun"
   - "find" -> "wa", "given that" -> "fun pe", "sum" -> "apao"
   - "equation" -> "idogba", "function" -> "iṣẹ", "value" -> "iye"
   - "area" -> "agbegbe", "length" -> "gigun", "point" -> "ojuami"
   - "line" -> "ila", "integer" -> "odidi", "number" -> "nọmba"
   - "real number" -> "nọmba gidi", "positive" -> "rere", "negative" -> "odi"
   - "probability" -> "iṣeeṣe", "set" -> "eto", "solution" -> "ojutu"
   - "satisfy" -> "ni itẹlọrun", "respectively" -> "ni atẹle"
   - "show/prove" -> "fihan", "determine" -> "pinnu"

5. Output ONLY the translated question text. No explanations."""


def translate_question(client: InferenceClient, english_text: str, row_idx: int = 0, max_retries: int = 3) -> str:
    user_msg = f"Translate this English math problem to Yoruba:\n\n{english_text}"

    for attempt in range(max_retries):
        try:
            response = client.chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": user_msg},
                ],
                model=MODEL,
                max_tokens=4096,
                temperature=0.1,
            )
            result = response.choices[0].message.content.strip()
            if result:
                return result
            print(f"  Empty response row {row_idx}, attempt {attempt+1}")
        except Exception as e:
            err = str(e)
            if "loading" in err.lower() or "503" in err:
                wait = min((attempt + 1) * 15, 60)
                print(f"  Model loading (attempt {attempt+1}), waiting {wait}s...", end=" ", flush=True)
                time.sleep(wait)
            else:
                print(f"  Error row {row_idx}, attempt {attempt+1}: {err[:120]}", flush=True)
                if attempt < max_retries - 1:
                    time.sleep(5)

    print(f"  FAIL row {row_idx}: returning English", flush=True)
    return english_text


def process_split(client: InferenceClient, split: str):
    src_csv = ROOT_DIR / f"polymath_en_{split}.csv"
    out_csv = TRANSLATED_DIR / f"polymath_yor_{split}.csv"

    if not src_csv.exists():
        print(f"SKIP {split}: {src_csv} not found")
        return

    rows = []
    with open(src_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    total = len(rows)
    print(f"\n{'='*60}")
    print(f"Translating {split} ({total} rows) -- model: {MODEL}")
    print(f"{'='*60}")

    # Checkpoint resume
    translated_count = 0
    if out_csv.exists():
        with open(out_csv, "r", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        if existing:
            for i, ex in enumerate(existing):
                if i < total and ex.get("question_yor"):
                    rows[i]["question_yor"] = ex["question_yor"]
                    translated_count += 1
            print(f"Resuming checkpoint: {translated_count}/{total} done")

    for i, row in enumerate(rows):
        if "question_yor" in row and row["question_yor"]:
            continue

        print(f"  [{i+1}/{total}] {row['id']} ", end="", flush=True)
        start = time.time()
        yor_text = translate_question(client, row["question"], row_idx=i)
        elapsed = time.time() - start
        row["question_yor"] = yor_text
        print(f"({len(yor_text)} chars, {elapsed:.1f}s)")

        if (i + 1) % 5 == 0:
            _save_checkpoint(out_csv, rows)
            print(f"  --- checkpoint {i+1}/{total} ---")

        time.sleep(1.0)

    _save_checkpoint(out_csv, rows)
    print(f"  DONE: {out_csv}")

    # Save Arrow format
    try:
        from datasets import Dataset
        ds_data = {
            "id": [r["id"] for r in rows],
            "question": [r.get("question_yor", r["question"]) for r in rows],
            "answer": [r["answer"] for r in rows],
        }
        ds_path = ROOT_DIR / f"polymath_yor_{split}"
        Dataset.from_dict(ds_data).save_to_disk(str(ds_path))
        print(f"  Arrow saved to {ds_path}/")
    except Exception as e:
        print(f"  Arrow skip: {e}")


def _save_checkpoint(out_path: Path, rows: list):
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "question_yor", "answer"],
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "id": row["id"],
                "question": row["question"],
                "question_yor": row.get("question_yor", ""),
                "answer": row["answer"],
            })


def main():
    print(f"HF Token: {'*' * 8}{os.getenv('HF_TOKEN')[-4:]}")

    client = InferenceClient(token=os.getenv("HF_TOKEN"))

    # Quick connectivity test
    try:
        test = client.chat_completion(
            messages=[{"role": "user", "content": "Say: connected"}],
            model=MODEL,
            max_tokens=10,
        )
        print(f"Connection OK: {test.choices[0].message.content.strip()}")
    except Exception as e:
        print(f"Connection test FAILED: {e}")
        print("Check HF_TOKEN and internet connection.")
        return

    for split in SPLITS:
        process_split(client, split)

    print("\nAll translations complete!")


if __name__ == "__main__":
    main()
