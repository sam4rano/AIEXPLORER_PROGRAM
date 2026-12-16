#!/usr/bin/env python3
"""QLoRA supervised fine-tuning for Tiny Aya L2-Thinker on Yorùbá DeepMath."""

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

from training_data import (BASE_MODEL, PROMPT_VERSION, language_for, prompt_for,
                           read_splits, reviewed_traces, selection, write_queue)
from prepare_data import DEFAULT_OUTPUT, ROOT, sha256_file


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=base / "runs" / "tiny-aya-reasoning-yoruba-v2")
    parser.add_argument("--model-id", default=BASE_MODEL)
    parser.add_argument("--revision", help="Immutable Hub commit for model and tokenizer")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--review-queue", type=Path, help="Write pending trace review rows and exit before GPU setup")
    inputs.add_argument("--reasoning-jsonl", type=Path,
                        help="Approved traces and 1-3 visible solution steps per selected ID")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate reviewed examples on CPU without loading a tokenizer or model")
    parser.add_argument("--thinking-language", choices=("yoruba", "english", "mixed"), default="yoruba")
    parser.add_argument("--train-fraction", type=float, default=0.5,
                        help="Deterministic fraction of the existing training split (default: 0.5)")
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional smoke-run cap; 0 uses all rows")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="Optional smoke-run cap; 0 uses all validation rows")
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
    if not 0 < args.train_fraction <= 1:
        raise SystemExit("--train-fraction must be greater than 0 and at most 1")
    if (min(args.max_train_samples, args.max_eval_samples, args.seed) < 0
            or min(args.per_device_train_batch_size, args.per_device_eval_batch_size,
                   args.gradient_accumulation_steps, args.eval_save_steps, args.max_seq_length) < 1
            or args.max_seq_length > 32768 or args.max_seq_length % 8
            or not all(math.isfinite(v) and v > 0 for v in (args.learning_rate, args.num_train_epochs))):
        raise SystemExit("Invalid sample, batch, length, seed or schedule settings (length must be a multiple of 8)")
    if args.validate_only and not args.reasoning_jsonl:
        raise SystemExit("--validate-only requires --reasoning-jsonl")
    splits = read_splits(args.data_dir)
    selected = selection(args, splits)
    if args.review_queue:
        write_queue(args, selected)
        return
    if not args.reasoning_jsonl.is_file():
        raise SystemExit(f"Reviewed reasoning file not found: {args.reasoning_jsonl}")
    traces = reviewed_traces(args, splits, selected)
    if args.validate_only:
        print(f"Validated {len(traces)} approved examples before tokenization. No training started.")
        return
    del splits
    resume = args.resume_from_checkpoint
    out = args.output_dir
    config_path = out / "reasoning_run_config.json"
    if resume:
        if (resume.resolve().parent != out.resolve() or not re.fullmatch(r"checkpoint-\d+", resume.name)
                or not all((resume / f).is_file() for f in (
                    "trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"))
                or not config_path.is_file() or (out / "adapter").exists()):
            raise SystemExit("Resume requires an intact checkpoint in this unfinished run directory")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        args.revision = args.revision or previous["revision"]
    elif out.exists() and any(out.iterdir()):
        raise SystemExit("Use an empty output directory for a new run")

    import torch
    from datasets import Dataset, concatenate_datasets
    from huggingface_hub import model_info
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or int(os.getenv("WORLD_SIZE", "1")) != 1:
        raise SystemExit("This QLoRA configuration requires one visible CUDA GPU and one process")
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
        language = language_for(args, key)
        messages = [{"role": "user", "content": prompt_for(row["prompt"], language)}]
        reasoning, steps = traces[key]
        response = f"{steps}\n{row['target']}"
        assistant = {"role": "assistant", "thinking": reasoning, "content": response}
        template = tokenizer.apply_chat_template
        prefix = template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        full = template(messages + [assistant], tokenize=False, add_generation_prompt=False, enable_thinking=True)
        if not prefix.endswith("<|START_THINKING|>") or not full.startswith(prefix):
            raise ValueError(f"Unexpected Tiny Aya generation boundary at {key}")
        trace, boundary, final = full[len(prefix):].partition("<|END_THINKING|>")
        _, start, response_text = final.partition("<|START_RESPONSE|>")
        visible, end, _ = response_text.partition("<|END_RESPONSE|>")
        if not boundary or trace.strip() != reasoning or not start or not end or visible.strip() != response:
            raise ValueError(f"Template changed or dropped approved trace/answer at {key}")
        ids = tokenizer.encode(full, add_special_tokens=False)
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        n = len(prefix_ids)
        if ids[:n] != prefix_ids or n >= len(ids):
            raise ValueError(f"Unstable tokenized prompt prefix at {key}")
        if len(ids) > args.max_seq_length:
            return None
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * n + ids[n:]}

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
    del traces, selected
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config = {k: v for k, v in vars(args).items() if k not in {
        "resume_from_checkpoint", "output_dir", "data_dir", "reasoning_jsonl", "review_queue"}}
    config.update({
        "prompt_version": PROMPT_VERSION,
        "training_code_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(ROOT / "scripts" / "math_protocol.py"),
        "helper_sha256": sha256_file(Path(__file__).with_name("training_data.py")),
        "manifest_sha256": sha256_file(args.data_dir / "manifest.json"),
        "reasoning_sha256": sha256_file(args.reasoning_jsonl),
        "template_sha256": hashlib.sha256(tokenizer.get_chat_template().encode()).hexdigest(),
        "counts": {k: len(ids) for k, ids in retained.items()},
        "ordered_id_sha256": {k: hashlib.sha256("\n".join(ids).encode()).hexdigest()
                              for k, ids in retained.items()},
        "compute_dtype": str(compute_dtype), "gpu": torch.cuda.get_device_name(0),
        "packages": {pkg: version(pkg) for pkg in ("torch", "transformers", "datasets", "peft",
                                                    "accelerate", "bitsandbytes")},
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
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, revision=args.revision,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                             gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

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
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=args.eval_save_steps,
        save_steps=args.eval_save_steps,
        logging_steps=10, logging_nan_inf_filter=False,
        save_total_limit=2,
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
    trainer.save_model(str(args.output_dir / "adapter"))
    tokenizer.save_pretrained(args.output_dir / "adapter")
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir / 'adapter'}")


if __name__ == "__main__":
    main()
