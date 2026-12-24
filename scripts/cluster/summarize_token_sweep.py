#!/usr/bin/env python3
"""Summarize paired completion-cap runs. Missing or failed requests produce a nonzero exit."""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from math_protocol import load_records, rescore  # noqa: E402

RESULTS = ROOT / "translated/eval_zeroshot_v1"
VARIANTS = ("yor_num_words_v1", "yor_num_mixed_v1")
CAPS = (5000, 10000, 15000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_tag", help="Base tag before the -t5000 suffix")
    parser.add_argument("--expected", type=int, default=500, help="Expected IDs per variant")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_tag) or args.expected < 1:
        parser.error("Invalid tag or expected count")

    rows, problems, reference_ids = [], [], None
    for cap in CAPS:
        tag = f"{args.run_tag}-t{cap}"
        for variant in VARIANTS:
            folders = list(RESULTS.glob(f"{variant}/*/{tag}/yo_cot"))
            files = list(folders[0].glob("*.jsonl")) if len(folders) == 1 else []
            if len(files) != 1:
                problems.append(f"{tag}/{variant}: expected one model file, found {len(files)}")
                continue
            try:
                records = rescore(load_records(files[0]))
            except (OSError, ValueError, KeyError) as exc:
                problems.append(f"{tag}/{variant}: {exc}")
                continue
            ids = {r["id"] for r in records}
            if reference_ids is None:
                reference_ids = ids
            errors = sum(bool(r.get("error")) for r in records)
            if len(ids) != args.expected or ids != reference_ids or errors:
                problems.append(f"{tag}/{variant}: {len(ids)} IDs, {errors} errors, "
                                f"paired IDs match={ids == reference_ids}")
            if any(r.get("max_tokens") != cap or r.get("condition") != "yo_cot"
                   or r.get("data_variant") != variant for r in records):
                problems.append(f"{tag}/{variant}: metadata mismatch")
            completed = sum(not r.get("error") and r.get("finish_reason") == "stop" for r in records)
            correct = sum(r.get("correct") is True for r in records)
            rows.append({"run_tag": tag, "variant": variant, "max_tokens": cap,
                         "model": records[0]["model_key"] if records else "",
                         "n": len(records), "errors": errors, "stopped": completed,
                         "truncated": sum(r.get("finish_reason") == "length" for r in records),
                         "no_box": sum(not r.get("error") and r.get("extracted") is None for r in records),
                         "correct": correct, "accuracy_pct": round(100 * correct / len(records), 2) if records else 0})
    destination = RESULTS / "paired_reports" / args.run_tag / "token_sweep_summary.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("run_tag", "variant", "max_tokens", "model", "n", "errors", "stopped",
              "truncated", "no_box", "correct", "accuracy_pct")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary: {destination}")
    for problem in problems:
        print(f"INCOMPLETE: {problem}", file=sys.stderr)
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
