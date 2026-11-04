#!/usr/bin/env python3
"""Run a custom prompt against the Tiny Aya base model plus a LoRA adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "CohereLabs/tiny-aya-l2-thinker"
DEFAULT_SYSTEM = (
    "Solve the math problem. Respond in Yorùbá. Give the final answer in "
    "$\\boxed{}$, preserving mathematical notation."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="Saved adapter directory")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="Prompt text")
    prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 file containing the prompt")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--thinking", action="store_true", help="Enable the model's thinking mode")
    parser.add_argument("--no-4bit", action="store_true", help="Load base weights without bitsandbytes quantization")
    return parser.parse_args()


def extract_response(text: str) -> str:
    start_marker, end_marker = "<|START_RESPONSE|>", "<|END_RESPONSE|>"
    if start_marker in text:
        text = text.rsplit(start_marker, 1)[1]
        if end_marker in text:
            text = text.split(end_marker, 1)[0]
        return text.strip()
    return text.strip()


def main() -> None:
    args = parse_args()
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if not args.adapter.is_dir():
        raise SystemExit(f"Adapter directory does not exist: {args.adapter}")

    tokenizer = AutoTokenizer.from_pretrained(args.adapter, use_fast=True)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    quantization = None
    if torch.cuda.is_available() and not args.no_4bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quantization,
        torch_dtype="auto" if quantization is None else dtype,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    messages = []
    if args.system_prompt.strip():
        messages.append({"role": "system", "content": args.system_prompt.strip()})
    messages.append({"role": "user", "content": prompt.strip()})
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=args.thinking,
        return_tensors="pt",
        return_dict=True,
    )
    # Some tokenizer templates return token_type_ids, but Tiny Aya's
    # generation model does not accept them.
    inputs.pop("token_type_ids", None)
    inputs = inputs.to(model.device)
    generate_args = {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        generate_args["temperature"] = args.temperature
        generate_args["top_p"] = 0.95
    with torch.inference_mode():
        output = model.generate(**generate_args)
    generated_ids = output[0, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
    print(extract_response(decoded))


if __name__ == "__main__":
    main()
