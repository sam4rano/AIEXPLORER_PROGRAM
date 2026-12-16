#!/usr/bin/env python3
"""Fail a bounded paired smoke for local or API-backed models."""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from math_protocol import SETTINGS, load_records, rescore

RESULTS = ROOT / "translated" / "eval_zeroshot_v1"
REFERENCES = {"en_base", "en_cot", "yo_backtranslated"}
VARIANTS = ("yor_num_words_v1", "yor_num_mixed_v1")


def load_variant(variant, run_tag, condition, limit, max_tokens):
    folders = list(RESULTS.glob(f"{variant}/*/{run_tag}/{condition}"))
    if len(folders) != 1:
        raise ValueError(f"{variant}/{condition}: expected one output folder, found {len(folders)}")
    files = list(folders[0].glob("*.jsonl"))
    if not files:
        raise ValueError(f"{variant}/{condition}: no model JSONL files found")

    expected_n = 4 * limit
    models = {}
    failures = []
    warnings = []
    for path in files:
        records = rescore(load_records(path))
        model = records[0].get("model_key") if records else path.stem
        if not model or model in models:
            failures.append(f"{variant}/{condition}: duplicate or missing model key in {path.name}")
            continue
        rows = {}
        levels = {name: 0 for name in ("low", "medium", "high", "top")}
        versions = set()
        if len(records) != expected_n:
            failures.append(f"{variant}/{condition}/{model}: expected {expected_n} responses, found {len(records)}")
        for r in records:
            item_id = r.get("id")
            if item_id in rows:
                failures.append(f"{variant}/{condition}/{model}/{item_id}: duplicate response")
            rows[item_id] = r
            if r.get("split") in levels:
                levels[r["split"]] += 1
            versions.add(r.get("prompt_version"))
            if r.get("condition") != condition or r.get("data_variant") != variant:
                failures.append(f"{variant}/{condition}/{model}/{item_id}: condition/variant metadata mismatch")
            if r.get("max_tokens") != max_tokens:
                failures.append(f"{variant}/{condition}/{model}/{item_id}: max-token metadata mismatch")
            if r.get("error"):
                failures.append(f"{variant}/{condition}/{model}/{item_id}: request error")
                continue
            if r.get("finish_reason") == "length":
                warnings.append(f"{variant}/{condition}/{model}/{item_id}: truncated at token limit")
            if r.get("extracted") is None:
                warnings.append(f"{variant}/{condition}/{model}/{item_id}: no boxed answer")
        if len(versions) != 1 or None in versions:
            failures.append(f"{variant}/{condition}/{model}: mixed or missing prompt versions")
        if len(rows) != expected_n:
            failures.append(f"{variant}/{condition}/{model}: expected {expected_n} unique IDs, found {len(rows)}")
        if any(n != limit for n in levels.values()):
            failures.append(f"{variant}/{condition}/{model}: level counts {levels}, expected {limit} each")
        models[model] = rows
    return models, failures, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_tag")
    ap.add_argument("limit", type=int, help="Questions per difficulty")
    ap.add_argument("conditions", nargs="+", choices=("yo_base", "yo_cot", "yo_en_cot", "yo_backtranslated", "en_base", "en_cot"))
    ap.add_argument("--max-tokens", type=int, default=5000)
    ap.add_argument("--strict-output", action="store_true", help="Also fail on truncation and missing boxes")
    args = ap.parse_args()
    if args.run_tag in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_tag):
        ap.error("Invalid run tag")
    if args.limit <= 0 or args.limit > 125 or args.max_tokens <= 0:
        ap.error("limit must be 1-125 and max-tokens must be positive")

    failures = []
    warnings = []
    for condition in args.conditions:
        paired = {}
        for variant in (VARIANTS[:1] if condition in REFERENCES else VARIANTS):
            try:
                rows, issues, flags = load_variant(variant, args.run_tag, condition, args.limit, args.max_tokens)
                warnings.extend(flags)
                paired[variant] = rows
                failures.extend(issues)
                print(f"{variant}/{condition}: {len(rows)} model output(s); {len(issues)} technical issue(s)")
            except (OSError, ValueError) as exc:
                failures.append(str(exc))
                print(f"{variant}/{condition}: FAIL — {exc}")
        if len(paired) == 2:
            words, mixed = (paired[v] for v in VARIANTS)
            if set(words) != set(mixed):
                failures.append(f"{condition}: model sets differ across variants")
            for model in words.keys() & mixed.keys():
                if set(words[model]) != set(mixed[model]):
                    failures.append(f"{condition}/{model}: number-word/mixed IDs do not pair")
                    continue
                for item_id in words[model]:
                    a, b = words[model][item_id], mixed[model][item_id]
                    if any(a.get(k) != b.get(k) for k in SETTINGS):
                        failures.append(f"{condition}/{model}/{item_id}: paired settings mismatch")
                    if a.get("split") != b.get("split") or a.get("expected_answer") != b.get("expected_answer"):
                        failures.append(f"{condition}/{model}/{item_id}: paired label mismatch")
    print(f"MODEL OUTPUT FLAGS: {len(warnings)} (may overlap)")
    if args.strict_output:
        failures.extend(warnings)
    else:
        for flag in warnings:
            print(f"- {flag}")
    if failures:
        print(f"SMOKE TECHNICAL GATE: FAIL ({len(failures)} issue(s))")
        for item in failures:
            print(f"- {item}")
        raise SystemExit(1)
    print("SMOKE TECHNICAL GATE: PASS")
    print("Human review is still required for response language and mathematical validity.")


if __name__ == "__main__":
    main()
