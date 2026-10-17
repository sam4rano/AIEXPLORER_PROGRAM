#!/usr/bin/env python3
"""Re-translate English PolyMath questions to Yoruba via OpenRouter (Gemini 3.1).

LaTeX safety: every math span in the English source is replaced by a <M{i}>
placeholder before translation. The model is instructed to keep the placeholders
verbatim; they are substituted back with the pristine LaTeX afterwards. If the
model drops or alters a placeholder, the row is retried, then falls back to a
direct translation whose math spans are restored from the English source.

Resumable: every finished question is appended to
translated/openrouter_translation_cache.jsonl (last record wins) and skipped on
re-runs. Outputs: translated/polymath_yor_{split}.csv
(id, question, question_yor, answer).

Usage:
  python scripts/14_retranslate_polymath_openrouter.py --list-models gemini
  python scripts/14_retranslate_polymath_openrouter.py --limit 2
  python scripts/14_retranslate_polymath_openrouter.py
"""

import argparse
import csv
import io
import json
import os
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = ROOT_DIR / "translated"
CACHE_PATH = TRANSLATED_DIR / "openrouter_translation_cache.jsonl"

csv.field_size_limit(10**9)
SPLITS = ["low", "medium", "high", "top"]
DEFAULT_MODEL = "google/gemini-3.1-pro-preview"
TEMPERATURE = 0.1
MAX_TOKENS = 4096

MATH_PATTERNS = [
    re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
    re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
    re.compile(r"\\\((.+?)\\\)", re.DOTALL),
    re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", re.DOTALL),
]

PROMPT_TEMPLATE = """You are a professional English-to-Yoruba translator specialising in mathematics.

Translate the math problem below into natural, fluent Yoruba.

Rules:
- The text contains placeholder tokens <M0>, <M1>, ... representing LaTeX math.
  Keep every token EXACTLY as written, in the same order. Never translate,
  reorder, duplicate, or drop them. They are not part of the sentence meaning.
- Translate only the natural-language text. Do not add or remove content.
- Keep numbers and units unchanged.
- Return only the translation, with no explanations or notes.

Problem:
{masked}"""

DIRECT_PROMPT_TEMPLATE = """Translate the following math problem from English to natural, fluent Yoruba.
Preserve all LaTeX math (anything between $...$, $$...$$, \\(...\\), \\[...\\]) exactly as-is,
including every backslash and brace. Keep numbers and units unchanged.
Translate EVERY sentence: the output must contain no English sentences at all.
Return only the translation, with no explanations.

Problem:
{text}"""


# ── math span handling ──────────────────────────────────────────
def extract_math_spans(text: str) -> list[tuple[str, int, int]]:
    candidates = []
    for pattern in MATH_PATTERNS:
        for m in pattern.finditer(text):
            candidates.append((m.start(), m.end(), m.group(0)))
    candidates.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    spans, last_end = [], -1
    for start, end, full in candidates:
        if start >= last_end:
            spans.append((full, start, end))
            last_end = end
    return spans


def mask_latex(text: str) -> tuple[str, list[str]]:
    spans = extract_math_spans(text)
    out, prev = [], 0
    for i, (full, start, end) in enumerate(spans):
        out.append(text[prev:start])
        out.append(f"<M{i}>")
        prev = end
    out.append(text[prev:])
    return "".join(out), [s[0] for s in spans]


def unmask(masked_translation: str, spans: list[str]) -> str | None:
    """Substitute placeholders back; None if any placeholder is missing or duplicated."""
    result = masked_translation
    for i, span in enumerate(spans):
        token = f"<M{i}>"
        if result.count(token) != 1:
            return None
        result = result.replace(token, span)
    leftover = re.findall(r"<M\d+>", result)
    if leftover:
        return None
    return result


def restore_spans_by_position(english: str, yoruba: str) -> str:
    """Positional span transplant from 07_restore_latex (fallback path)."""
    en_spans = extract_math_spans(english)
    yor_spans = extract_math_spans(yoruba)
    if not en_spans or not yor_spans:
        return yoruba
    parts, prev = [], 0
    for (en_full, _, _), (_, yor_s, yor_e) in zip(en_spans, yor_spans):
        parts.append(yoruba[prev:yor_s])
        parts.append(en_full)
        prev = yor_e
    parts.append(yoruba[prev:])
    return "".join(parts)


# ── OpenRouter client ───────────────────────────────────────────
def make_client():
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY is not set in .env")
    from openai import OpenAI
    return OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1", timeout=180)


def list_models(substr: str):
    import requests
    resp = requests.get("https://openrouter.ai/api/v1/models", timeout=30)
    resp.raise_for_status()
    for m in sorted(resp.json().get("data", []), key=lambda x: x["id"]):
        if substr.lower() in m["id"].lower():
            print(m["id"])


RETRYABLE = ("rate limit", "429", "too many", "overloaded", "503", "502", "500",
             "timeout", "timed out", "temporarily", "connection", "unavailable")


def translate_call(client, model: str, prompt: str, retries: int, base_delay: float) -> str | None:
    from openai import BadRequestError
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE, max_tokens=MAX_TOKENS,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            msg = str(e).lower()
            if attempt < retries and any(k in msg for k in RETRYABLE):
                delay = min(60.0, base_delay * 2 ** attempt) * (0.5 + random.random())
                print(f"  retry {attempt + 1}/{retries} in {delay:.1f}s: {str(e)[:90]}", flush=True)
                time.sleep(delay)
            else:
                print(f"  ERROR: {type(e).__name__}: {str(e)[:120]}", flush=True)
                return None
    return None


def translate_question(client, model: str, english: str, args) -> tuple[str | None, list[str]]:
    masked, spans = mask_latex(english)
    issues = []
    if spans and not args.direct_only:
        for attempt in range(2):
            out = translate_call(client, model, PROMPT_TEMPLATE.format(masked=masked),
                                 args.retries, args.retry_delay)
            if out is None:
                return None, ["api_error"]
            restored = unmask(out, spans)
            if restored is not None:
                return restored, issues
            issues.append(f"placeholder_loss_attempt{attempt + 1}")
            time.sleep(1.0)
    out = translate_call(client, model, DIRECT_PROMPT_TEMPLATE.format(text=english),
                         args.retries, args.retry_delay)
    if out is None:
        return None, ["api_error"]
    if args.direct_only:
        en_spans = [s[0] for s in extract_math_spans(english)]
        if any(s not in out for s in en_spans):
            issues.append("direct_missing_span")
        return out, issues
    restored = restore_spans_by_position(english, out)
    if extract_math_spans(restored) != extract_math_spans(english):
        issues.append("math_span_mismatch")
    return restored, issues


# ── cache + output ──────────────────────────────────────────────
def load_cache(model: str) -> dict[str, dict]:
    cache = {}
    if not CACHE_PATH.exists():
        return cache
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("model") == model:
                cache[rec["id"]] = rec
    return cache


def read_en(split: str) -> list[dict]:
    path = ROOT_DIR / f"polymath_en_{split}.csv"
    if not path.exists():
        sys.exit(f"Missing {path}")
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_split(split: str, en_rows: list[dict], cache: dict[str, dict], suffix: str = ""):
    out_path = TRANSLATED_DIR / f"polymath_yor_{split}{suffix}.csv"
    missing = 0
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "question", "question_yor", "answer"])
        writer.writeheader()
        for row in en_rows:
            rec = cache.get(row["id"])
            if rec is None or not rec.get("yor"):
                missing += 1
            writer.writerow({
                "id": row["id"], "question": row["question"],
                "question_yor": (rec or {}).get("yor", ""), "answer": row["answer"],
            })
    return out_path, missing


def main():
    load_dotenv(ROOT_DIR / ".env")
    ap = argparse.ArgumentParser(description="Re-translate PolyMath to Yoruba via OpenRouter")
    ap.add_argument("--model", default=os.getenv("MT_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    ap.add_argument("--limit", type=int, help="Questions per split (smoke tests)")
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--retry-delay", type=float, default=2.0)
    ap.add_argument("--list-models", metavar="SUBSTR", help="List OpenRouter model IDs matching SUBSTR")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Re-translate cached rows")
    ap.add_argument("--retry-issues", action="store_true",
                    help="Re-translate cached rows that had LaTeX/token issues")
    ap.add_argument("--ids", nargs="+", help="Only (re-)translate these question ids")
    ap.add_argument("--direct-only", action="store_true",
                    help="Skip placeholder masking; use the direct prompt (for currency-heavy rows)")
    args = ap.parse_args()

    if args.list_models is not None:
        return list_models(args.list_models)

    cache = load_cache(args.model)
    client = None
    total_missing = 0
    issue_count = 0

    for split in args.splits:
        en_rows = read_en(split)
        if args.limit:
            en_rows = en_rows[:args.limit]
        if args.ids:
            wanted = set(args.ids)
            todo = [r for r in en_rows if r["id"] in wanted]
        elif args.force:
            todo = list(en_rows)
        elif args.retry_issues:
            todo = [r for r in en_rows
                    if r["id"] not in cache or not cache[r["id"]].get("yor")
                    or cache[r["id"]].get("issues")]
        else:
            todo = [r for r in en_rows if r["id"] not in cache or not cache[r["id"]].get("yor")]
        print(f"\n[{split}] {len(en_rows)} rows, {len(todo)} to translate "
              f"({len(en_rows) - len(todo)} cached)")

        if args.dry_run:
            continue
        if todo and client is None:
            client = make_client()

        with open(CACHE_PATH, "a", encoding="utf-8") as cache_f:
            for i, row in enumerate(todo, 1):
                yor, issues = translate_question(client, args.model, row["question"], args)
                rec = {"id": row["id"], "model": args.model, "en": row["question"],
                       "yor": yor or "", "issues": issues, "timestamp": datetime.now().isoformat()}
                cache[row["id"]] = rec
                cache_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_f.flush()
                if issues:
                    issue_count += 1
                status = "OK" if not issues else ",".join(issues)
                print(f"  [{i}/{len(todo)}] {row['id']} {status}", flush=True)
                if i < len(todo):
                    time.sleep(args.sleep)

        out_path, missing = write_split(split, en_rows, cache,
                                        suffix=".smoke" if args.limit else "")
        total_missing += missing
        print(f"  wrote {out_path} ({missing} untranslated)")

    if args.dry_run:
        print("\nDRY RUN: no API calls made")
        return
    print(f"\nDone. Rows with issues: {issue_count}, still untranslated: {total_missing}")
    if total_missing:
        print("Re-run to retry failed rows.")


if __name__ == "__main__":
    sys.exit(main())
