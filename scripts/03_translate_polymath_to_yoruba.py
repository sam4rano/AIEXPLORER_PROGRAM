#!/usr/bin/env python3
"""Translate PolyMath English questions to Yoruba using Google Translate (deep-translator)."""

import os
import time
from deep_translator import GoogleTranslator
from datasets import load_from_disk, Dataset

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_CHARS = 4500

SPLITS = ["top", "high", "medium", "low"]

for split in SPLITS:
    src_path = os.path.join(OUTPUT_DIR, f"polymath_en_{split}")
    if not os.path.isdir(src_path):
        print(f"Skipping polymath_en_{split} (not found)")
        continue

    ds = load_from_disk(src_path)
    total = len(ds)
    translated_questions = []

    print(f"Translating polymath_en_{split} ({total} rows)...")

    for i, row in enumerate(ds):
        text = row["question"][:MAX_CHARS]
        try:
            translated = GoogleTranslator(source="en", target="yo").translate(text)
            translated_questions.append(translated)
        except Exception as e:
            print(f"  Error at row {i}: {e}")
            translated_questions.append(row["question"])

        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{total}")

        time.sleep(0.1)

    ds_yor = Dataset.from_dict({
        "id": ds["id"],
        "question": translated_questions,
        "answer": ds["answer"],
    })

    save_path = os.path.join(OUTPUT_DIR, f"polymath_yor_{split}")
    csv_path = os.path.join(OUTPUT_DIR, f"polymath_yor_{split}.csv")

    ds_yor.save_to_disk(save_path)
    ds_yor.to_csv(csv_path)
    print(f"  Saved polymath_yor_{split} ({len(ds_yor)} rows) -> {save_path}/\n")

print("Translation complete.")
