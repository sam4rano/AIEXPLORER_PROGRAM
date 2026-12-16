#!/usr/bin/env python3
"""Compare a selected Tiny Aya adapter to its frozen base on the same DeepMath IDs.

See README.md for commands. A resumed run appends complete pairs only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from prepare_data import DEFAULT_OUTPUT, sha256_file
from training_data import PROMPT_VERSION, prompt_for, ranking, read_splits
from math_protocol import SCORER_VERSION, extract_boxed, is_correct
from run_prompt import generate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Run containing adapter and config")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=0, help="0 selects the entire split")
    parser.add_argument("--thinking-language", choices=("yoruba", "english"), default="yoruba")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 0 or args.seed < 0:
        parser.error("Expected nonnegative limit and seed")
    if not torch.cuda.is_available():
        parser.error("Use the CUDA training environment for matched NF4 inference")
    config = json.loads((args.run_dir / "reasoning_run_config.json").read_text(encoding="utf-8"))
    if config["manifest_sha256"] != sha256_file(args.data_dir / "manifest.json"):
        parser.error("Training and evaluation split manifests differ")
    if (config["prompt_version"] != PROMPT_VERSION
            or config["protocol_sha256"] != sha256_file(Path(__file__).resolve().parents[2] / "scripts/math_protocol.py")
            or config["helper_sha256"] != sha256_file(Path(__file__).with_name("training_data.py"))):
        parser.error("Prompt version differs from training")
    args.adapter = args.run_dir / "adapter"
    args.revision, args.base_model = config["revision"], config["model_id"]
    args.no_4bit, args.thinking = False, True
    args.temperature, args.max_new_tokens = 0.1, 5000
    args.system_prompt, args.prompt_is_complete = None, True
    split = read_splits(args.data_dir)[args.split]
    ids = sorted(split, key=lambda key: ranking(args.seed, key, "evaluation"))
    if args.limit:
        ids = ids[:args.limit]
    settings = dict(model=args.base_model, revision=args.revision, split=args.split,
                    manifest=config["manifest_sha256"], adapter=sha256_file(args.adapter / "adapter_model.safetensors"),
                    adapter_config=sha256_file(args.adapter / "adapter_config.json"),
                    prompt_version=PROMPT_VERSION, scorer_version=SCORER_VERSION, seed=args.seed,
                    language=args.thinking_language, thinking=True, precision="NF4", temperature=args.temperature,
                    top_p=0.95, max_new_tokens=args.max_new_tokens, n=len(ids),
                    ordered_ids=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                    runner_sha256=sha256_file(Path(__file__).with_name("run_prompt.py")))
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "settings.json"
    path = folder / "pairs.jsonl"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            parser.error("Evaluation settings changed. Use a new output directory.")
    elif any(folder.iterdir()):
        parser.error("Choose an empty directory or an existing matching evaluation")
    else:
        with manifest.open("x") as handle:
            json.dump(settings, handle, indent=2)
    counts = {name: dict(correct=0, truncated=0, no_box=0) for name in ("base", "adapter")}
    n = 0

    def record(pair):
        nonlocal n
        if n >= len(ids) or pair["id"] != ids[n]:
            raise ValueError("Unexpected saved ID or order. Preserve the file and inspect before resuming.")
        for name, totals in counts.items():
            row = pair[name]
            expected = extract_boxed(split[pair["id"]]["target"])
            if (pair["expected_answer"] != expected
                    or pair["prompt"] != prompt_for(split[pair["id"]]["prompt"], args.thinking_language)
                    or row["extracted"] != extract_boxed(row["response"])
                    or row["correct"] != is_correct(row["extracted"], expected)):
                raise ValueError(f"Saved pair disagrees with the input or score for {pair['id']}")
            totals["correct"] += row["correct"]
            totals["truncated"] += row["finish_reason"] == "length"
            totals["no_box"] += row["extracted"] is None
        n += 1

    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    raise ValueError("Incomplete final JSONL line. Inspect before resuming.")
                record(json.loads(line))
    if n < len(ids):
        model, tokenizer = load_model(args)
        if hashlib.sha256(tokenizer.get_chat_template().encode()).hexdigest() != config["template_sha256"]:
            parser.error("Tokenizer template differs from training")
        with path.open("a", encoding="utf-8") as handle:
            for key in ids[n:]:
                prompt = prompt_for(split[key]["prompt"], args.thinking_language)
                expected = extract_boxed(split[key]["target"])
                seed = int.from_bytes(ranking(args.seed, key, "generate")[:4], "big")
                pair = dict(id=key, prompt=prompt, expected_answer=expected, seed=seed)
                with model.disable_adapter():
                    pair["base"] = generate(model, tokenizer, args, prompt, seed)
                pair["adapter"] = generate(model, tokenizer, args, prompt, seed)
                for name in counts:
                    row = pair[name]
                    row["extracted"] = extract_boxed(row["response"])
                    row["correct"] = is_correct(row["extracted"], expected)
                record(pair)
                handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"[{n}/{len(ids)}] {key}", flush=True)
    for totals in counts.values():
        totals["accuracy_pct"] = 100 * totals["correct"] / n
    summary = dict(n=n, **counts, delta_pp=counts["adapter"]["accuracy_pct"] - counts["base"]["accuracy_pct"])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
