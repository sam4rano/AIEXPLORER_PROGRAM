#!/usr/bin/env python3
"""Convert downloaded Arrow datasets to CSV format."""

import os
from datasets import load_from_disk

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIRS = [
    "afrimgsm_yor_test",
    "polymath_en_top",
    "polymath_en_high",
    "polymath_en_medium",
    "polymath_en_low",
]

for dirname in DATASET_DIRS:
    path = os.path.join(OUTPUT_DIR, dirname)
    if not os.path.isdir(path):
        print(f"Skipping {dirname} (not found)")
        continue

    ds = load_from_disk(path)
    csv_path = os.path.join(OUTPUT_DIR, f"{dirname}.csv")
    ds.to_csv(csv_path)
    print(f"{dirname}.csv  ->  {len(ds)} rows")

print("All datasets converted to CSV.")
