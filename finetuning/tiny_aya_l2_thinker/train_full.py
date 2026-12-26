#!/usr/bin/env python3
"""Full-parameter supervised fine-tuning for Tiny Aya on initial DeepMath v1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import math
import os
import re
from importlib.metadata import version

from training_data import BASE_MODEL, PROMPT_VERSION, read_initial_splits
from prepare_data import ROOT, sha256_file

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "deepmath-v1"


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=base / "runs" / "tiny-aya-full-yoruba-v1")
    parser.add_argument("--model-id", default=BASE_MODEL)
    parser.add_argument("--revision", help="Immutable Hub commit for model and tokenizer")
    parser.add_argument("--validate-data-only", action="store_true",
                        help="Verify source/split hashes, counts, IDs, and prompt leakage; do not train")
    parser.add_argument("--validate-tokenization-only", action="store_true",
                        help="Check tokenizer boundaries and lengths on selected rows on CPU; no model or GPU")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Smoke-only cap; 0 uses all 80,780 train rows")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="Smoke-only cap; 0 uses all 10,190 validation rows")
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--eval-save-steps", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=Path,
                        help="Resume from a specific Trainer checkpoint")
    return parser.parse_args()


class CompletionOnlyCollator:
    """Pad inputs; labels are already -100 over the prompt tokens."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch
        batch = self.tokenizer.pad(
            [{"input_ids": feature["input_ids"], "attention_mask": feature["attention_mask"]}
             for feature in features],
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        max_len = batch["input_ids"].shape[1]
        labels = []
        for feature in features:
            row = feature["labels"]
            labels.append(row + [-100] * (max_len - len(row)))
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


def main() -> None:
    args = parse_args()
    if (min(args.max_train_samples, args.max_eval_samples, args.seed) < 0
            or min(args.per_device_train_batch_size, args.per_device_eval_batch_size,
                   args.gradient_accumulation_steps, args.eval_save_steps, args.max_seq_length) < 1
            or args.max_seq_length > 32768 or args.max_seq_length % 8
            or not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.num_train_epochs))):
        raise SystemExit("Invalid sample, batch, length, seed or schedule settings (length must be a multiple of 8)")
    splits, split_manifest = read_initial_splits(args.data_dir)
    if args.validate_data_only:
        for split in ("train", "validation", "test"):
            print(f"{split}: {len(splits[split])} rows; sha256={split_manifest['split_sha256'][split]}")
        print(f"Initial split manifest sha256={split_manifest['manifest_sha256']}")
        print("Data validation passed; no model was loaded and no training started.")
        return
    selected = {name: list(splits[name].values()) for name in ("train", "validation")}
    if args.max_train_samples:
        selected["train"] = selected["train"][:args.max_train_samples]
    if args.max_eval_samples:
        selected["validation"] = selected["validation"][:args.max_eval_samples]
    del splits
    resume = args.resume_from_checkpoint
    out = args.output_dir
    config_path = out / "full_training_config.json"
    if resume and not args.validate_tokenization_only:
        if (resume.resolve().parent != out.resolve() or not re.fullmatch(r"checkpoint-\d+", resume.name)
                or not all((resume / f).is_file() for f in (
                    "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"))
                or not list(resume.glob("model*.safetensors"))
                or not config_path.is_file() or (out / "model").exists()):
            raise SystemExit("Resume requires an intact checkpoint in this unfinished run directory")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        args.revision = args.revision or previous["revision"]
    elif not args.validate_tokenization_only and out.exists() and any(out.iterdir()):
        raise SystemExit("Use an empty output directory for a new run")

    import torch
    from datasets import Dataset, concatenate_datasets
    from huggingface_hub import model_info
    from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    if not args.validate_tokenization_only and (
            not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or int(os.getenv("WORLD_SIZE", "1")) != 1):
        raise SystemExit("Full fine-tuning requires one visible CUDA GPU and one process")
    set_seed(args.seed)
    args.revision = args.revision or model_info(args.model_id).sha
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision or ""):
        raise SystemExit("Expected a pinned 40-character Hub commit")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise SystemExit("Tokenizer needs a pad or EOS token")

    def tokenize_example(row):
        key = row["id"]
        messages = [{"role": "user", "content": (
            f"{row['prompt'].strip()}\n\n"
            "Má ṣe ṣàlàyé. Fi ìdáhùn ìkẹyìn nìkan sínú $\\boxed{}$."
        )}]
        response = row["target"]
        # The Tiny Aya template omits the thinking markers when this field is
        # falsey. Keep a whitespace-only, semantically empty trace so the
        # completed example continues the open START_THINKING generation
        # prefix, then teaches the model to close thinking and emit the answer.
        assistant = {"role": "assistant", "thinking": " ", "content": response}
        template = tokenizer.apply_chat_template
        prefix = template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        full = template(messages + [assistant], tokenize=False, add_generation_prompt=False, enable_thinking=True)
        if not prefix.endswith("<|START_THINKING|>") or not full.startswith(prefix):
            raise ValueError(f"Unexpected Tiny Aya generation boundary at {key}")
        trace, boundary, final = full[len(prefix):].partition("<|END_THINKING|>")
        _, start, response_text = final.partition("<|START_RESPONSE|>")
        visible, end, _ = response_text.partition("<|END_RESPONSE|>")
        if not boundary or trace.strip() or not start or not end or visible.strip() != response:
            raise ValueError(f"Template changed or dropped answer-only supervision at {key}")
        ids = tokenizer.encode(full, add_special_tokens=False)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        n = len(prefix_ids)
        if ids[:n] != prefix_ids or n >= len(ids):
            raise ValueError(f"Unstable tokenized prompt prefix at {key}")
        if len(ids) > args.max_seq_length:
            return None
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * n + ids[n:]}

    if args.validate_tokenization_only:
        overlength = 0
        for split in ("train", "validation"):
            rejected_count = 0
            for index, row in enumerate(selected[split], 1):
                if tokenize_example(row) is None:
                    rejected_count += 1
                if index % 10000 == 0:
                    print(f"{split}: checked {index} rows", flush=True)
            overlength += rejected_count
            print(f"{split}: {len(selected[split])} checked, {rejected_count} overlength")
        print(f"Tokenizer boundary checks passed for selected rows; revision={args.revision}")
        if overlength:
            raise SystemExit("Overlength rows found; increase --max-seq-length before training.")
        print("Tokenization validation passed; no model was loaded and no training started.")
        return

    # Build the final ID lists before writing anything to an existing run.
    retained, rejected = {}, {}

    def load_split(split):
        retained[split], rejected[split] = [], []
        def examples():
            for row in selected[split]:
                encoded = tokenize_example(row)
                if encoded is None:
                    rejected[split].append(row["id"])
                else:
                    retained[split].append(row["id"])
                    yield encoded
        from itertools import islice
        stream = examples()
        chunks = []
        while batch := list(islice(stream, 512)):
            chunks.append(Dataset.from_list(batch))
        if not chunks:
            raise SystemExit(f"No examples fit the sequence limit in {split}")
        dataset = concatenate_datasets(chunks)
        print(f"{split}: {len(dataset)} retained, {len(rejected[split])} overlength")
        return dataset

    train_dataset = load_split("train")
    eval_dataset = load_split("validation")
    if rejected["train"] or rejected["validation"]:
        raise SystemExit(
            "Full-split training cannot silently drop overlength rows. "
            f"Rejected train={len(rejected['train'])}, validation={len(rejected['validation'])}. "
            "Increase --max-seq-length and rerun with a fresh output directory."
        )
    del selected, splits
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config = {k: v for k, v in vars(args).items() if k not in {
        "resume_from_checkpoint", "output_dir", "data_dir"}}
    config.update({
        "training_method": "full_parameter_finetuning",
        "split_version": "deepmath-v1-initial",
        "split_manifest": split_manifest,
        "prompt_version": PROMPT_VERSION,
        "training_code_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(ROOT / "scripts" / "math_protocol.py"),
        "helper_sha256": sha256_file(Path(__file__).with_name("training_data.py")),
        "manifest_sha256": sha256_file(args.data_dir / "manifest.json"),
        "supervision": "original boxed final answers; no generated reasoning traces",
        "template_sha256": hashlib.sha256(tokenizer.get_chat_template().encode()).hexdigest(),
        "counts": {k: len(ids) for k, ids in retained.items()},
        "ordered_id_sha256": {k: hashlib.sha256("\n".join(ids).encode()).hexdigest()
                              for k, ids in retained.items()},
        "compute_dtype": str(compute_dtype), "gpu": torch.cuda.get_device_name(0),
        "packages": {pkg: version(pkg) for pkg in ("torch", "transformers", "datasets", "accelerate")},
    })
    if resume:
        if config != previous:
            raise SystemExit("Resume data, checkpoint, training environment or settings differ from original run")
    else:
        out.mkdir(parents=True, exist_ok=True)
        with config_path.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
        for split, ids in retained.items():
            (out / f"selected_{split}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
            with (out / f"rejected_long_{split}.csv").open("x", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "reason"])
                writer.writerows((i, f"exceeds {args.max_seq_length} tokens") for i in rejected[split])
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.revision,
        torch_dtype=compute_dtype,
        device_map={"": 0},
    )
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    if trainable != total:
        raise RuntimeError(f"Expected every model parameter to be trainable, got {trainable}/{total}")
    print(f"Full fine-tuning parameters: {trainable:,}/{total:,}")

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        bf16=compute_dtype == torch.bfloat16,
        fp16=compute_dtype == torch.float16,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=args.eval_save_steps,
        save_steps=args.eval_save_steps,
        logging_steps=10, logging_nan_inf_filter=False,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        group_by_length=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    class ValidationSchedule(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # Short runs and a final partial interval also enter model selection.
            if state.global_step == state.max_steps:
                control.should_evaluate = control.should_save = True
            return control

        def on_log(self, args, state, control, logs, **kwargs):
            for metric in ("loss", "grad_norm", "train_loss"):
                if metric in logs and not math.isfinite(logs[metric]):
                    raise RuntimeError(f"Non-finite {metric} at step {state.global_step}")

        def on_evaluate(self, args, state, control, metrics, **kwargs):
            if not math.isfinite(metrics["eval_loss"]):
                raise RuntimeError("Non-finite validation loss")

    trainer = Trainer(
        callbacks=[ValidationSchedule()],
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CompletionOnlyCollator(tokenizer),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    if not trainer.state.best_model_checkpoint or not math.isfinite(trainer.state.best_metric):
        raise RuntimeError("No validated checkpoint available for export")
    trainer.save_state()
    trainer.save_model(str(args.output_dir / "model"))
    tokenizer.save_pretrained(args.output_dir / "model")
    print(f"Saved full model and tokenizer to {args.output_dir / 'model'}")


if __name__ == "__main__":
    main()
