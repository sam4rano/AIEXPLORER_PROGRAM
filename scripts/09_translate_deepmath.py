#!/usr/bin/env python3
"""Translate DeepMath text chunks (English -> Yoruba) with NLLB-200 locally.

Reads:  translated/deepmath_work/chunks.jsonl
Writes: translated/deepmath_work/translations_cache.jsonl  (JSONL, text -> yoruba)
        translated/deepmath_work/translated.jsonl          (per-row rebuilt)

Design notes (benchmarked on Apple M1 / 8GB):
  - Chunk-based translation (NOT whole-question): short inputs are much faster
    through the encoder; whole-question calls were ~5x slower.
  - MPS fp16 at batch 32: ~15 chunks/s sustained (vs ~2/s when memory-throttled).
  - repetition_penalty=1.3 kills the degenerate repeated-word outputs NLLB
    produces on short math phrases with greedy decoding.
  - Cache is JSONL (not tab-separated) so source texts containing newlines or
    tabs round-trip correctly. Old tab-separated caches are migrated on load.

Only non-math chunks are translated; math chunks pass through untouched.
Resume: chunks whose translation already exists in the cache are skipped.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import torch

from dotenv import load_dotenv

warnings.filterwarnings("ignore", message=".*max_new_tokens.*max_length.*")

ROOT_DIR = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT_DIR / "translated" / "deepmath_work"
SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
from cache_utils import load_cache

load_dotenv(ROOT_DIR / ".env")
os.environ.setdefault("HF_TOKEN", os.getenv("HF_TOKEN", ""))

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"
SRC_LANG = "eng_Latn"
TGT_LANG = "yor_Latn"
REPETITION_PENALTY = 1.3


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_name: str, device: torch.device):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    print(f"Loading {model_name} ...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    if device.type in ("cuda", "mps"):
        model = model.half()
    print(f"Loaded in {time.time() - t0:.1f}s on {device}", flush=True)
    return model, tok


@torch.no_grad()
def translate_batch(model, tok, texts: list[str], device: torch.device,
                    max_length: int = 200, max_new_tokens: int = 96,
                    repetition_penalty: float = REPETITION_PENALTY) -> list[str]:
    inputs = tok(texts, return_tensors="pt", padding=True, truncation=True,
                 max_length=max_length).to(device)
    tgt = tok.convert_tokens_to_ids(TGT_LANG)
    out = model.generate(**inputs, forced_bos_token_id=tgt,
                         max_new_tokens=max_new_tokens, num_beams=1,
                         repetition_penalty=repetition_penalty)
    return tok.batch_decode(out, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description="NLLB translate DeepMath text chunks to Yoruba")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=200,
                    help="Input truncation length for the tokenizer")
    ap.add_argument("--max-new-tokens", type=int, default=96,
                    help="Max tokens to generate per chunk")
    ap.add_argument("--limit", type=int, default=0, help="Translate at most this many ROWS (0=all)")
    args = ap.parse_args()

    chunks_path = WORK_DIR / "chunks.jsonl"
    if not chunks_path.exists():
        sys.exit(f"Missing {chunks_path} -- run 08_extract_latex.py first")
    out_path = WORK_DIR / "translated.jsonl"
    cache_path = WORK_DIR / "translations_cache.jsonl"

    device = pick_device()
    model, tok = load_model(args.model, device)

    # Load records
    records = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    if args.limit:
        records = records[: args.limit]
    total = len(records)

    # Resume chunk translation cache (source of truth for what's translated)
    print("Loading translation cache ...", flush=True)
    translations = load_cache(cache_path)
    print(f"Translation cache: {len(translations)} chunks done")

    # Collect all unique text chunks still needing translation.
    # The cache is authoritative: a row is complete only when every non-math
    # text chunk in it has a cached translation.
    pending: dict[str, str] = {}  # text -> row.id (first seen)
    for rec in records:
        rid = rec["id"]
        for fname, fld in rec["fields"].items():
            for c in fld["chunks"]:
                if not c["m"] and c["t"].strip() and c["t"] not in translations:
                    if c["t"] not in pending:
                        pending[c["t"]] = rid

    unique_texts = list(pending.keys())
    print(f"Translating {len(unique_texts)} new unique text chunks ...", flush=True)

    cache_handle = open(cache_path, "a", encoding="utf-8")
    t0 = time.time()
    done = 0
    try:
        for i in range(0, len(unique_texts), args.batch_size):
            batch = unique_texts[i:i + args.batch_size]
            try:
                outs = translate_batch(model, tok, batch, device, args.max_length, args.max_new_tokens)
            except Exception as e:
                print(f"  ERROR on batch {i}: {e}", flush=True)
                outs = batch
            for text, yor in zip(batch, outs):
                yor = yor.strip() if yor else text
                translations[text] = yor
                cache_handle.write(json.dumps({"s": text, "t": yor}, ensure_ascii=False) + "\n")
            done += len(batch)
            if done % 2000 < args.batch_size:
                cache_handle.flush()
                print(f"  {done}/{len(unique_texts)} chunks ({time.time()-t0:.0f}s, "
                      f"{(time.time()-t0)/done*1000:.0f} ms/chunk)", flush=True)
    finally:
        cache_handle.close()

    # Write translated rows (original + translated) from cache
    with open(out_path, "w", encoding="utf-8") as out:
        for rec in records:
            out_rec = {"id": rec["id"], "final_answer": rec["final_answer"], "fields": {}}
            for fname, fld in rec["fields"].items():
                translated_chunks = []
                for c in fld["chunks"]:
                    if c["m"]:
                        translated_chunks.append({"t": c["t"], "m": True})
                    elif not c["t"].strip():
                        translated_chunks.append({"t": c["t"], "m": False})
                    elif c["t"] in translations:
                        translated_chunks.append({"t": translations[c["t"]], "m": False})
                    else:
                        translated_chunks.append({"t": c["t"], "m": False})
                out_rec["fields"][fname] = translated_chunks
            out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    print(f"DONE in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    sys.exit(main())
