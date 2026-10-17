#!/usr/bin/env python3
"""Re-translate degenerate NLLB outputs in the DeepMath cache.

Some chunks from the original run were decoded WITHOUT repetition_penalty and
produced word-looping output (e.g. "ìlà ìlà ìlà ..."). This pass detects them,
re-translates with repetition_penalty + no_repeat_ngram_size, and appends the
corrections to the cache (JSONL is read last-wins, so corrections win).

Usage: python scripts/12_cleanup_degenerate.py [--dry-run]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "translated" / "deepmath_work"
SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
from cache_utils import load_cache

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
SRC_LANG = "eng_Latn"
TGT_LANG = "yor_Latn"


def is_degenerate(text: str, min_words: int = 6, factor: float = 3.0) -> bool:
    """Detect word-looping: too few unique words relative to length."""
    words = text.split()
    if len(words) < min_words:
        return False
    return len(set(words)) * factor < len(words)


def main():
    ap = argparse.ArgumentParser(description="Re-translate degenerate chunks")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    cache_path = WORK_DIR / "translations_cache.jsonl"
    translations = load_cache(cache_path)
    degenerate = [(k, v) for k, v in translations.items() if is_degenerate(v)]
    print(f"Cache: {len(translations)} chunks, {len(degenerate)} degenerate", flush=True)

    if args.dry_run:
        print(f"DRY RUN: would re-translate {len(degenerate)} chunks")
        return
    if not degenerate:
        print("Nothing to fix.")
        return

    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
    os.environ.setdefault("HF_TOKEN", os.getenv("HF_TOKEN", ""))
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Loading {DEFAULT_MODEL} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(DEFAULT_MODEL)
    model.to(device).eval()
    if device.type in ("cuda", "mps"):
        model = model.half()
    tgt = tok.convert_tokens_to_ids(TGT_LANG)

    texts = [k for k, _ in degenerate]
    cache_handle = open(cache_path, "a", encoding="utf-8")
    t0 = time.time()
    fixed = 0
    still_bad = 0
    try:
        for i in range(0, len(texts), args.batch_size):
            batch = texts[i:i + args.batch_size]
            with torch.no_grad():
                inputs = tok(batch, return_tensors="pt", padding=True, truncation=True,
                             max_length=200).to(device)
                out = model.generate(**inputs, forced_bos_token_id=tgt, max_new_tokens=96,
                                     num_beams=1, repetition_penalty=1.3,
                                     no_repeat_ngram_size=4)
                outs = tok.batch_decode(out, skip_special_tokens=True)
            for text, yor in zip(batch, outs):
                yor = yor.strip() if yor else text
                if is_degenerate(yor):
                    still_bad += 1
                else:
                    fixed += 1
                cache_handle.write(json.dumps({"s": text, "t": yor}, ensure_ascii=False) + "\n")
            if (i + args.batch_size) % 2000 < args.batch_size:
                cache_handle.flush()
                print(f"  {min(i+args.batch_size, len(texts))}/{len(texts)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    finally:
        cache_handle.close()

    print(f"Done in {time.time()-t0:.0f}s: fixed {fixed}, still degenerate {still_bad}")
    print("Re-run to fix any that remain.")


if __name__ == "__main__":
    sys.exit(main())
