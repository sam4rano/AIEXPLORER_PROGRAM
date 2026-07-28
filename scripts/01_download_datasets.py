#!/usr/bin/env python3
"""Download AfriMGSM (Yoruba test) and Qwen/PolyMath (English, all splits)."""

import os
from datasets import load_dataset

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS = {
    "masakhane/afrimgsm": {
        "config": "yor",
        "splits": ["test"],
        "prefix": "afrimgsm_yor",
    },
    "Qwen/PolyMath": {
        "config": "en",
        "splits": ["top", "high", "medium", "low"],
        "prefix": "polymath_en",
    },
}

for dataset_name, cfg in DATASETS.items():
    for split in cfg["splits"]:
        save_path = os.path.join(OUTPUT_DIR, f"{cfg['prefix']}_{split}")
        print(f"Downloading {dataset_name} [{cfg['config']}] / {split} ...")
        ds = load_dataset(dataset_name, cfg["config"], split=split)
        ds.save_to_disk(save_path)
        print(f"  -> {len(ds)} examples saved to {save_path}/\n")

print("All datasets downloaded.")
