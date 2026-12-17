"""Validate prepared Tiny Aya splits and create the exact trace review queue."""
import hashlib
import json
import re
import sys
from pathlib import Path

from prepare_data import DEFAULT_EVAL, DEFAULT_SOURCE, DEFAULT_WORDS, ROOT, norm, sha256_file

sys.path.insert(0, str(ROOT / "scripts"))
from math_protocol import PROMPT_VERSION, build_prompt, extract_boxed

BASE_MODEL = "CohereLabs/tiny-aya-l2-thinker"
CONTROL = re.compile(r"<\|[^|\n]+\|>")
INITIAL_V1_SPLIT_SHA256 = {
    "train": "54ee7b8750606add10da0a2e860d07c807a93a0d20b00c721eeeb325e433d9e1",
    "validation": "e4c5a1ad18a69aa5920dc649203f2ced8b7c984dc2e5e5f9683ef858b1c6d7d7",
    "test": "981f3610cac838350d04f903f9f15bb551ce27b5671ffb40f8c5cda1379c0ab5",
}


def prompt_for(question, language):
    return build_prompt({"question_tgt": question.strip()},
                        "yo_cot" if language == "yoruba" else "yo_en_cot")


def ranking(seed, item_id, purpose):
    return hashlib.sha256(f"{seed}:{item_id}:{purpose}".encode()).digest()


def language_for(args, item_id):
    if args.thinking_language == "mixed":
        return ("yoruba", "english")[ranking(args.seed, item_id, "language")[0] % 2]
    return args.thinking_language


def read_splits(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("split_version") != "deepmath-v2"
            or manifest.get("evaluation_exclusion_sha256") != sha256_file(DEFAULT_EVAL)
            or manifest.get("words_exclusion_sha256") != sha256_file(DEFAULT_WORDS)):
        raise SystemExit("Prepare a fresh v2 split against the current benchmark before training.")
    seen, splits = {}, {}
    for split in ("train", "validation", "test"):
        path = directory / f"{split}.jsonl"
        if sha256_file(path) != manifest["split_sha256"][split]:
            raise SystemExit(f"Split hash mismatch: {path}")
        rows = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                key = row["id"]
                if (not key or key in rows or not norm(row["prompt"]) or not norm(row["question_en"])
                        or not extract_boxed(row["target"]) or key not in row["source_ids"]):
                    raise SystemExit(f"Invalid or duplicate example {key} in {path}")
                for field in ("question_en", "prompt"):
                    identity = ("prompt", norm(row[field]))
                    if seen.setdefault(identity, split) != split:
                        raise SystemExit(f"Prompt overlap across splits at {key}")
                for source_id in row["source_ids"]:
                    if ("id", source_id) in seen:
                        raise SystemExit(f"Repeated source ID {source_id}")
                    seen["id", source_id] = split
                rows[key] = row
        if not rows or len(rows) != manifest["rows_by_split"][split]:
            raise SystemExit(f"Unexpected split size: {path}")
        splits[split] = rows
    return splits


def read_initial_splits(directory):
    """Load and verify the original DeepMath v1 80/10/10 split without resplitting."""
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {"train": 80780, "validation": 10190, "test": 10025}
    if manifest.get("rows_by_split") != expected:
        raise SystemExit(f"Expected the original DeepMath v1 split counts {expected}")
    if (sha256_file(DEFAULT_SOURCE) != manifest.get("source_sha256")
            or sha256_file(DEFAULT_EVAL) != manifest.get("evaluation_exclusion_sha256")):
        raise SystemExit("Initial split source or benchmark exclusion hash changed. Restore the matching v1 inputs.")
    splits, seen_ids, prompt_splits = {}, set(), {}
    hashes = {}
    for split, count in expected.items():
        path = directory / f"{split}.jsonl"
        rows = {}
        digest = hashlib.sha256()
        with path.open("rb") as raw:
            for binary in raw:
                digest.update(binary)
                row = json.loads(binary)
                key = row.get("id")
                if (not key or key in rows or not norm(row.get("prompt", ""))
                        or not extract_boxed(row.get("target", ""))):
                    raise SystemExit(f"Invalid or duplicate initial-split row {key} in {path}")
                if key in seen_ids:
                    raise SystemExit(f"Repeated initial-split ID {key}")
                seen_ids.add(key)
                prompt_key = norm(row["prompt"])
                if prompt_key in prompt_splits and prompt_splits[prompt_key] != split:
                    raise SystemExit(f"Initial split has prompt leakage across splits at {key}")
                prompt_splits[prompt_key] = split
                rows[key] = row
        if len(rows) != count:
            raise SystemExit(f"{path} has {len(rows)} rows, expected {count}")
        splits[split] = rows
        hashes[split] = digest.hexdigest()
        if hashes[split] != INITIAL_V1_SPLIT_SHA256[split]:
            raise SystemExit(f"Initial split hash mismatch: {path}")
    return splits, {"manifest_sha256": sha256_file(manifest_path), "split_sha256": hashes}


def selection(args, splits):
    selected = {}
    for split, limit in (("train", args.max_train_samples), ("validation", args.max_eval_samples)):
        rows = splits[split]
        ids = list(rows)
        if split == "train":
            count = max(1, round(len(ids) * args.train_fraction))
            ids = sorted(ids, key=lambda i: ranking(args.seed, i, "sample"))[:count]
        if limit:
            ids = sorted(ids, key=lambda i: ranking(args.seed, i, "limit"))[:limit]
        selected_ids = set(ids)
        selected[split] = [row for key, row in rows.items() if key in selected_ids]
    return selected


def fingerprint(row):
    return hashlib.sha256(json.dumps([row[k] for k in ("id", "question_en", "prompt", "target")],
                                     ensure_ascii=False).encode()).hexdigest()


def write_queue(args, selected):
    path = args.review_queue
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        for split, rows in selected.items():
            for row in rows:
                lang = language_for(args, row["id"])
                entry = dict(row, split=split, example_sha256=fingerprint(row),
                             review_status="pending", **{f"reasoning_{lang}": "", f"steps_{lang}": []})
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"{split}: {len(rows)} examples")
    print(f"Review queue: {path}")


def reviewed_traces(args, splits, selected):
    expected = {row["id"] for rows in selected.values() for row in rows}
    traces = {}
    seen = set()
    with args.reasoning_jsonl.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = record.get("id")
            source = splits["train"].get(key) or splits["validation"].get(key)
            if not source or key in seen:
                raise SystemExit(f"Unknown, held-out or repeated review ID on line {number}: {key}")
            seen.add(key)
            if key not in expected:
                continue
            language = language_for(args, key)
            trace = record.get(f"reasoning_{language}")
            steps = record.get(f"steps_{language}")
            if (record.get("review_status") != "approved"
                    or record.get("example_sha256") != fingerprint(source)
                    or any(record.get(k, source[k]) != source[k] for k in ("question_en", "prompt", "target"))
                    or not isinstance(trace, str) or not trace.strip() or CONTROL.search(trace)):
                raise SystemExit(f"{key}: missing approval, invalid {language} trace or changed source")
            if (not isinstance(steps, list) or not 1 <= len(steps) <= 3
                    or any(not isinstance(step, str) or not step.strip() or CONTROL.search(step)
                           or "\\boxed" in step for step in steps)):
                raise SystemExit(f"{key}: supply 1-3 reviewed {language} steps without a second final answer")
            traces[key] = (trace.strip(), "\n".join(step.strip() for step in steps))
    missing = expected - traces.keys()
    if missing:
        raise SystemExit(f"Missing {len(missing)} reviewed traces, including {sorted(missing)[:5]}")
    return traces
