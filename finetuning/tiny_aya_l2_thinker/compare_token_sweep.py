#!/usr/bin/env python3
"""Compare paired Tiny Aya base and full checkpoints after token sweeps."""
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
WEIGHTS = {"low": 1, "medium": 2, "high": 4, "top": 8}


def read_run(study, role, cap, variant, expected):
    tag = f"{study}-{role}-t{cap}"
    folders = list(RESULTS.glob(f"{variant}/*/{tag}/yo_cot"))
    files = list(folders[0].glob("*.jsonl")) if len(folders) == 1 else []
    if len(files) != 1:
        raise ValueError(f"{tag}/{variant}: expected one model output file")
    records = rescore(load_records(files[0]))
    if len(records) != expected or any(r.get("error") or r.get("max_tokens") != cap
            or r.get("condition") != "yo_cot" or r.get("data_variant") != variant for r in records):
        raise ValueError(f"{tag}/{variant}: incomplete results or metadata mismatch")
    return {r["id"]: r for r in records}


def weighted_accuracy(records):
    levels = {level: [r for r in records if r["split"] == level] for level in WEIGHTS}
    if not all(levels.values()):
        raise ValueError("Missing difficulty level")
    return round(100 * sum(WEIGHTS[k] * sum(bool(r["correct"]) for r in rows) / len(rows)
                           for k, rows in levels.items()) / sum(WEIGHTS.values()), 2)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("--expected", type=int, default=500, help="IDs per variant, 4 for limit 1 smoke")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.study) or args.expected < 4:
        parser.error("Invalid study or expected count")
    summaries, pairs = [], []
    reference_ids = None
    try:
        for cap in CAPS:
            for variant in VARIANTS:
                base = read_run(args.study, "base", cap, variant, args.expected)
                full = read_run(args.study, "full", cap, variant, args.expected)
                if reference_ids is None:
                    reference_ids = set(base)
                if set(base) != set(full) or set(base) != reference_ids:
                    raise ValueError(f"{variant}/{cap}: question IDs do not match")
                for key in sorted(base):
                    a, b = base[key], full[key]
                    for field in ("prompt", "expected_answer", "split", "dataset_sha256", "prompt_version",
                                  "scorer_version", "temperature", "max_tokens", "thinking_mode",
                                  "thinking_token_budget", "local_api_mode"):
                        if a.get(field) != b.get(field):
                            raise ValueError(f"{variant}/{cap}/{key}: {field} differs")
                    prefix = re.match(r"^(CohereLabs/tiny-aya-l2-thinker@[a-f0-9]{40}) BF16$",
                                      a.get("local_artifact") or "")
                    if not prefix or not re.fullmatch(re.escape(prefix[1]) + r" full-sha256:[a-f0-9]{64} BF16",
                                                      b.get("local_artifact") or ""):
                        raise ValueError(f"{variant}/{cap}: base revision or full checkpoint mismatch")
                    pairs.append({"variant": variant, "max_tokens": cap, "id": key, "split": a["split"],
                                  "base_correct": bool(a["correct"]), "full_correct": bool(b["correct"]),
                                  "base_extracted": a["extracted"], "full_extracted": b["extracted"],
                                  "base_finish": a.get("finish_reason"), "full_finish": b.get("finish_reason"),
                                  "base_reasoning_chars": len(a.get("reasoning") or ""),
                                  "full_reasoning_chars": len(b.get("reasoning") or "")})
                ar, br = list(base.values()), list(full.values())
                aa = 100 * sum(bool(r["correct"]) for r in ar) / len(ar)
                ba = 100 * sum(bool(r["correct"]) for r in br) / len(br)
                summaries.append({"variant": variant, "max_tokens": cap, "n": len(ar),
                    "base_accuracy_pct": round(aa, 2), "full_accuracy_pct": round(ba, 2),
                    "delta_pp": round(ba - aa, 2), "base_dw_acc": weighted_accuracy(ar),
                    "full_dw_acc": weighted_accuracy(br),
                    "gains": sum(not base[k]["correct"] and bool(full[k]["correct"]) for k in base),
                    "losses": sum(bool(base[k]["correct"]) and not full[k]["correct"] for k in base),
                    "base_truncated": sum(r.get("finish_reason") == "length" for r in ar),
                    "full_truncated": sum(r.get("finish_reason") == "length" for r in br),
                    "base_no_box": sum(r["extracted"] is None for r in ar),
                    "full_no_box": sum(r["extracted"] is None for r in br)})
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Comparison unavailable: {exc}") from exc
    out = RESULTS / "paired_reports" / f"{args.study}-before-after"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "comparison.csv", summaries)
    write_csv(out / "paired_predictions.csv", pairs)
    print(f"Saved {out / 'comparison.csv'} and {out / 'paired_predictions.csv'}")


if __name__ == "__main__":
    main()
