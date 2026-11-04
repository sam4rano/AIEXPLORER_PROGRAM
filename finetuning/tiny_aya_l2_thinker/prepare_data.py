#!/usr/bin/env python3
"""Create leakage-aware Tiny Aya Yorùbá answer-only SFT splits from DeepMath."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "translation_deepmath.csv"
DEFAULT_EVAL = ROOT / "translated" / "yor_all_new.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "deepmath-v1"
REQUIRED = {"id", "question", "transcription_yoruba", "final_answer"}


def norm(value: str) -> str:
    value = unicodedata.normalize("NFC", value or "").casefold().strip()
    return re.sub(r"\s+", " ", value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def load_eval_prompts(path: Path) -> tuple[set[str], set[str]]:
    if not path.exists():
        raise SystemExit(f"Evaluation exclusion file not found: {path}; refusing an unprotected split")
    english, yoruba = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        if "question" not in columns or not columns.intersection(
            {"question_yor", "yor_num_translated", "question_yor_num_words"}
        ):
            raise SystemExit(f"{path} must contain English question and at least one Yorùbá question column")
        for row in reader:
            english.add(norm(row.get("question", "")))
            for column in ("question_yor", "yor_num_translated", "question_yor_num_words"):
                value = norm(row.get(column, ""))
                if value:
                    yoruba.add(value)
    english.discard("")
    return english, yoruba


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--eval-csv", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--test-percent", type=int, default=10)
    args = parser.parse_args()
    if args.validation_percent < 1 or args.test_percent < 1 or args.validation_percent + args.test_percent >= 50:
        parser.error("validation and test percentages must each be positive and sum to less than 50")

    with args.source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = sorted(REQUIRED - set(reader.fieldnames or []))
        if missing_columns:
            parser.error(f"{args.source} is missing columns: {missing_columns}")
        source_rows = list(reader)

    ids = [(row.get("id") or "").strip() for row in source_rows]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise SystemExit("Source IDs must be present and unique before creating training splits")

    eval_english, eval_yoruba = load_eval_prompts(args.eval_csv)
    counters = defaultdict(int)
    candidates = []
    for row in source_rows:
        q_en, q_yo, answer = (
            unicodedata.normalize("NFC", (row.get(k, "") or "").strip())
            for k in ("question", "transcription_yoruba", "final_answer")
        )
        if not q_en or not q_yo:
            counters["missing_prompt"] += 1
            continue
        if not answer:
            counters["missing_answer"] += 1
            continue
        if norm(q_en) in eval_english or norm(q_yo) in eval_yoruba:
            counters["benchmark_overlap"] += 1
            continue
        candidates.append({
            "id": (row.get("id") or "").strip(),
            "question_en": q_en,
            "prompt": q_yo,
            "answer": answer,
        })

    # Collapse exact repeated supervision pairs while retaining all row IDs in the audit.
    unique = {}
    for row in candidates:
        key = (norm(row["question_en"]), norm(row["prompt"]), norm(row["answer"]))
        if key in unique:
            unique[key]["source_ids"].append(row["id"])
            counters["duplicate_rows_collapsed"] += 1
        else:
            unique[key] = {**row, "source_ids": [row["id"]]}
    examples = list(unique.values())

    # Exclude a Yoruba prompt that has conflicting answers instead of teaching an
    # arbitrary label. Group equal English or Yorùbá prompts in the same split.
    by_yoruba = defaultdict(set)
    for row in examples:
        by_yoruba[norm(row["prompt"])].add(norm(row["answer"]))
    conflicting_prompts = {key for key, labels in by_yoruba.items() if len(labels) > 1}
    before = len(examples)
    examples = [row for row in examples if norm(row["prompt"]) not in conflicting_prompts]
    counters["conflicting_prompt_rows_excluded"] = before - len(examples)

    uf = UnionFind(len(examples))
    first_for_key = {}
    for index, row in enumerate(examples):
        for key in ("en:" + norm(row["question_en"]), "yo:" + norm(row["prompt"])):
            if key in first_for_key:
                uf.union(index, first_for_key[key])
            else:
                first_for_key[key] = index
    components = defaultdict(list)
    for index, row in enumerate(examples):
        components[uf.find(index)].append(row)

    val_cutoff = args.validation_percent * 100
    test_cutoff = val_cutoff + args.test_percent * 100
    split_rows = {"train": [], "validation": [], "test": []}
    for group in components.values():
        group_key = "\n".join(sorted(norm(row["prompt"]) for row in group))
        bucket = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16) % 10000
        split = "validation" if bucket < val_cutoff else "test" if bucket < test_cutoff else "train"
        split_rows[split].extend(group)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in split_rows.items():
        output = args.output_dir / f"{split}.jsonl"
        with output.open("w", encoding="utf-8") as handle:
            for row in rows:
                answer = row["answer"].strip()
                target = answer if re.search(r"\\boxed\s*\{", answer) else rf"\boxed{{{answer}}}"
                record = {
                    "id": row["id"],
                    "source_ids": row["source_ids"],
                    "prompt": row["prompt"],
                    "target": target,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    review_rows = sorted(
        split_rows["train"],
        key=lambda row: hashlib.sha256(row["id"].encode("utf-8")).hexdigest(),
    )[:100]
    with (args.output_dir / "review_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "prompt", "target"])
        writer.writeheader()
        for row in review_rows:
            answer = row["answer"].strip()
            target = answer if re.search(r"\\boxed\s*\{", answer) else rf"\boxed{{{answer}}}"
            writer.writerow({"id": row["id"], "prompt": row["prompt"], "target": target})

    manifest = {
        "model_id": "CohereLabs/tiny-aya-l2-thinker",
        "source": str(args.source),
        "source_sha256": sha256_file(args.source),
        "evaluation_exclusion_file": str(args.eval_csv) if args.eval_csv.exists() else None,
        "evaluation_exclusion_sha256": sha256_file(args.eval_csv) if args.eval_csv.exists() else None,
        "row_count_in_source": len(source_rows),
        "rows_by_split": {key: len(value) for key, value in split_rows.items()},
        "human_review_sample": str(args.output_dir / "review_sample.csv"),
        "group_count": len(components),
        "split_percentages": {
            "train": 100 - args.validation_percent - args.test_percent,
            "validation": args.validation_percent,
            "test": args.test_percent,
        },
        "answer_format": "final_answer wrapped in \\boxed{} unless already boxed; no reasoning traces are present",
        "audit_counts": dict(counters),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
