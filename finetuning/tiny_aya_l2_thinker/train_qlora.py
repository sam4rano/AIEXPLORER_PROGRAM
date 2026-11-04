#!/usr/bin/env python3
"""QLoRA supervised fine-tuning for Tiny Aya L2-Thinker on Yorùbá DeepMath."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "CohereLabs/tiny-aya-l2-thinker"
SYSTEM_PROMPT = (
    "Solve the math problem. Respond in Yorùbá. Give the final answer in "
    "$\\boxed{}$, preserving mathematical notation."
)


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=base / "data" / "deepmath-v1")
    parser.add_argument("--output-dir", type=Path, default=base / "runs" / "tiny-aya-yor-sft-v1")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional smoke-run cap; 0 uses all rows")
    parser.add_argument("--max-eval-samples", type=int, default=0, help="Optional smoke-run cap; 0 uses all validation rows")
    parser.add_argument("--eval-save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=Path,
                        help="Resume from a specific Trainer checkpoint")
    return parser.parse_args()


class CompletionOnlyCollator:
    """Pad inputs; labels are already -100 over the prompt tokens."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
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
    if not torch.cuda.is_available():
        raise SystemExit(
            "QLoRA with bitsandbytes requires an NVIDIA CUDA GPU. Prepare the data on this machine, "
            "then run training in a CUDA Linux environment such as Colab or a GPU server."
        )
    train_path = args.data_dir / "train.jsonl"
    validation_path = args.data_dir / "validation.jsonl"
    if not train_path.exists() or not validation_path.exists():
        raise SystemExit(f"Missing data splits under {args.data_dir}; run prepare_data.py first.")
    if not args.output_dir.exists():
        args.output_dir.mkdir(parents=True)
    existing_checkpoints = list(args.output_dir.glob("checkpoint-*"))
    if existing_checkpoints and not args.resume_from_checkpoint:
        raise SystemExit(
            f"Found existing checkpoints under {args.output_dir}; pass --resume-from-checkpoint "
            "with the intended checkpoint, or choose a fresh --output-dir."
        )
    if args.resume_from_checkpoint and not args.resume_from_checkpoint.is_dir():
        raise SystemExit(f"Checkpoint directory does not exist: {args.resume_from_checkpoint}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    response_marker_ids = tokenizer.encode("<|START_RESPONSE|>", add_special_tokens=False)
    if not response_marker_ids:
        raise SystemExit("Tokenizer did not recognize Tiny Aya's <|START_RESPONSE|> marker")

    def tokenize_example(example):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ]
        full_ids = tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": example["target"]}],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        marker_positions = [
            index for index in range(len(full_ids) - len(response_marker_ids) + 1)
            if full_ids[index:index + len(response_marker_ids)] == response_marker_ids
        ]
        if not marker_positions:
            raise ValueError(
                "The model's completed chat template did not include <|START_RESPONSE|>; "
                "check the Hub template before continuing."
            )
        # Tiny Aya's generation prompt ends with an empty thinking block, while
        # a completed assistant message starts its response at this marker.
        # Supervise the marker and answer, masking the system/user context.
        target_start = marker_positions[-1]
        if len(full_ids) > args.max_seq_length or target_start >= len(full_ids) - len(response_marker_ids):
            return {
                "row_id": example["id"],
                "input_ids": [],
                "attention_mask": [],
                "labels": [],
                "keep": False,
            }
        labels = [-100] * target_start + full_ids[target_start:]
        return {
            "row_id": example["id"],
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
            "keep": True,
        }

    def load_split(path: Path, limit: int):
        dataset = load_dataset("json", data_files=str(path), split="train")
        if limit > 0:
            dataset = dataset.select(range(min(limit, len(dataset))))
        encoded = dataset.map(
            tokenize_example,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing {path.name}",
        )
        original_count = len(encoded)
        rejected = encoded.filter(lambda row: not row["keep"], desc=f"Recording long rows in {path.name}")
        if len(rejected):
            rejected_path = args.output_dir / f"rejected_long_{path.stem}.csv"
            with rejected_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id", "reason"])
                writer.writerows((row["row_id"], f"tokenized sequence exceeds {args.max_seq_length} tokens")
                                 for row in rejected)
            print(f"Recorded {len(rejected)} overlength IDs in {rejected_path}")
        encoded = encoded.filter(lambda row: row["keep"], desc=f"Filtering long rows in {path.name}")
        dropped = original_count - len(encoded)
        encoded = encoded.remove_columns(["keep", "row_id"])
        if not len(encoded):
            raise SystemExit(f"No examples fit max sequence length {args.max_seq_length} in {path}")
        print(f"{path.name}: {len(encoded)} usable, {dropped} too long/empty after tokenization")
        return encoded

    train_dataset = load_split(train_path, args.max_train_samples)
    eval_dataset = load_split(validation_path, args.max_eval_samples)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=quant_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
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
        logging_steps=10,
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
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CompletionOnlyCollator(tokenizer),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_model(str(args.output_dir / "adapter"))
    tokenizer.save_pretrained(args.output_dir / "adapter")
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir / 'adapter'}")


if __name__ == "__main__":
    main()
