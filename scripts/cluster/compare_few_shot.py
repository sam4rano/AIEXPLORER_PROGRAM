#!/usr/bin/env python3
"""Compare matched zero/2-shot pilot predictions, with paired bootstrap intervals.

Run from repo root. Supply three run tags and a new output CSV path.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from math_protocol import load_records, rescore  # noqa: E402

VARIANTS = ("yor_num_words_v1", "yor_num_mixed_v1")
LEVELS = ("low", "medium", "high", "top")
MATCH = ("model_key", "model", "backend", "local_artifact", "local_api_mode",
         "thinking_mode", "thinking_token_budget", "reasoning_token_budget",
         "reasoning_budget_mode", "reasoning_effort", "temperature", "max_tokens",
         "dataset_sha256", "data_variant", "condition", "scorer_version", "sample_limit")


def read_run(root, tag, variant):
    paths = list(root.glob(f"{variant}/*/{tag}/yo_cot/*.jsonl"))
    if len(paths) != 1:
        raise ValueError(f"{tag}/{variant}: expected one JSONL, found {len(paths)}")
    records = rescore(load_records(paths[0]))
    if not records or any(r.get("error") for r in records):
        raise ValueError(f"{tag}/{variant}: empty run or request errors")
    return {r["id"]: r for r in records}


def interval(diffs, rng, repeats=2000):
    draws = sorted(100 * sum(rng.choices(diffs, k=len(diffs))) / len(diffs)
                   for _ in range(repeats))
    return draws[int(.025 * repeats)], draws[int(.975 * repeats)]


def compare(runs, expected_per_level):
    base = runs[0]
    for run in runs[1:]:
        if run.keys() != base.keys():
            raise ValueError("Question IDs differ between conditions")
        for key in base:
            if any(run[key].get(k) != base[key].get(k) for k in MATCH):
                raise ValueError(f"Settings differ at {key}")
    if any(sum(r["split"] == level for r in base.values()) != expected_per_level for level in LEVELS):
        raise ValueError("Unexpected question count per difficulty")
    versions = [{r["prompt_version"] for r in run.values()} for run in runs]
    if len(set.union(*versions)) != 3 or any(len(v) != 1 for v in versions):
        raise ValueError("Expected three distinct, internally consistent prompt versions")
    rng = random.Random(42)
    rows = []
    for name, run in zip(("yoruba_examples", "english_examples"), runs[1:]):
        for level in ("all", *LEVELS):
            keys = sorted(k for k, r in base.items() if level == "all" or r["split"] == level)
            n = len(keys)
            diffs = [int(run[k]["correct"] is True) - int(base[k]["correct"] is True) for k in keys]
            low, high = interval(diffs, rng)
            rows.append({
                "model": base[keys[0]]["model"], "condition": name, "level": level, "n": n,
                "zero_accuracy_pct": round(100 * sum(base[k]["correct"] is True for k in keys) / n, 2),
                "few_accuracy_pct": round(100 * sum(run[k]["correct"] is True for k in keys) / n, 2),
                "change_pp": round(100 * sum(diffs) / n, 2),
                "paired_bootstrap_low_pp": round(low, 2), "paired_bootstrap_high_pp": round(high, 2),
                "improved": diffs.count(1), "regressed": diffs.count(-1),
                "zero_no_answer": sum(base[k]["extracted"] is None for k in keys),
                "few_no_answer": sum(run[k]["extracted"] is None for k in keys),
                "zero_truncated": sum(base[k]["truncated"] for k in keys),
                "few_truncated": sum(run[k]["truncated"] for k in keys),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "yoruba", "english"):
        parser.add_argument(f"--{name}", required=True, help="Run tag")
    parser.add_argument("--root", type=Path, default=ROOT / "translated/eval_zeroshot_v1")
    parser.add_argument("--expected-per-level", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tags = (args.baseline, args.yoruba, args.english)
    import re
    if len(set(tags)) != 3 or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", t) for t in tags):
        parser.error("Provide three distinct valid run tags")
    if not 1 <= args.expected_per_level <= 125:
        parser.error("Expected count must be 1–125")
    try:
        rows = []
        for variant in VARIANTS:
            result = compare([read_run(args.root, tag, variant) for tag in tags], args.expected_per_level)
            rows.extend({"variant": variant, **r} for r in result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    for row in rows:
        if row["level"] == "all":
            print(row["variant"], row["condition"], f"change={row['change_pp']:+.2f} pp",
                  f"95% paired bootstrap [{row['paired_bootstrap_low_pp']}, {row['paired_bootstrap_high_pp']}]")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
