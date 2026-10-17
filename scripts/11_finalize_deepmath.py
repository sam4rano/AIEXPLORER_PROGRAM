#!/usr/bin/env python3
"""Finalize DeepMath translation from the chunk cache (no model needed).

Builds translated/deepmath_work/translated.jsonl from chunks.jsonl +
translations_cache.jsonl. Chunks without a cached translation are kept in
English (reported in the count). Handles both JSONL and legacy tab-separated
cache formats, including multi-line source chunks.

Usage: python scripts/11_finalize_deepmath.py
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "translated" / "deepmath_work"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_utils import load_cache


def main():
    chunks_path = WORK_DIR / "chunks.jsonl"
    cache_path = WORK_DIR / "translations_cache.jsonl"
    out_path = WORK_DIR / "translated.jsonl"

    if not chunks_path.exists() or not cache_path.exists():
        sys.exit("Missing chunks.jsonl or translations_cache.jsonl")

    translations = load_cache(cache_path)
    print(f"Cache: {len(translations)} records loaded")

    untranslated_texts = set()
    n_rows = 0
    with open(chunks_path, "r", encoding="utf-8") as fin, \
         open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            out_rec = {"id": rec["id"], "final_answer": rec["final_answer"], "fields": {}}
            for fname, fld in rec["fields"].items():
                chunks = []
                for c in fld["chunks"]:
                    if c["m"] or not c["t"].strip():
                        chunks.append({"t": c["t"], "m": c["m"]})
                    elif c["t"] in translations:
                        chunks.append({"t": translations[c["t"]], "m": False})
                    else:
                        untranslated_texts.add(c["t"])
                        chunks.append({"t": c["t"], "m": False})
                out_rec["fields"][fname] = chunks
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            n_rows += 1

    print(f"Wrote {n_rows} rows -> {out_path}")
    print(f"Untranslated text chunks kept as English: {len(untranslated_texts)}")


if __name__ == "__main__":
    sys.exit(main())

