#!/usr/bin/env python3
"""Run a custom prompt against Tiny Aya, optionally with a LoRA adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from training_data import BASE_MODEL, prompt_for


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="Saved adapter directory; omit for the base model")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", help="Prompt text")
    prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 file containing the prompt")
    parser.add_argument("--system-prompt", help="Optional extra system instruction")
    parser.add_argument("--thinking-language", choices=("yoruba", "english"), default="yoruba")
    parser.add_argument("--prompt-is-complete", action="store_true",
                        help="Prompt already contains its condition instruction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", help="Pinned base model and tokenizer revision")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=5000)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--thinking", dest="thinking", action="store_true", default=True,
                        help="Enable thinking mode (default)")
    parser.add_argument("--no-thinking", dest="thinking", action="store_false")
    parser.add_argument("--final-only", action="store_true", help="Hide the generated thinking trace")
    parser.add_argument("--no-4bit", action="store_true", help="Load base weights without bitsandbytes quantization")
    return parser.parse_args()


def extract_response(text: str) -> str:
    # An unfinished trace cannot be scored as the model's final answer.
    _, marker, final = text.partition("<|START_RESPONSE|>")
    return final.partition("<|END_RESPONSE|>")[0].strip() if marker else ""


def load_model(args):
    if args.adapter is not None and not args.adapter.is_dir():
        raise SystemExit(f"Adapter directory does not exist: {args.adapter}")

    if args.adapter:
        config_path = args.adapter.parent / "reasoning_run_config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if args.base_model != config["model_id"] or args.revision not in (None, config["revision"]):
                raise SystemExit("Adapter and requested base checkpoint differ")
            args.revision = config["revision"]
    tokenizer = (AutoTokenizer.from_pretrained(args.adapter, use_fast=True) if args.adapter else
                 AutoTokenizer.from_pretrained(args.base_model, revision=args.revision, use_fast=True))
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
        args.base_model, revision=args.revision,
        quantization_config=quantization,
        torch_dtype="auto" if quantization is None else dtype,
        device_map="auto",
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, args, prompt, seed):
    torch.manual_seed(seed)
    messages = []
    if args.system_prompt and args.system_prompt.strip():
        messages.append({"role": "system", "content": args.system_prompt.strip()})
    user_prompt = prompt.strip() if args.prompt_is_complete else (
        prompt_for(prompt, args.thinking_language)
    )
    messages.append({"role": "user", "content": user_prompt})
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
    prefix = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False).rstrip()
    marker = "<|START_THINKING|>" if args.thinking else "<|START_THINKING|><|END_THINKING|>"
    if not prefix.endswith(marker):
        raise ValueError("Unexpected generation prefix for the requested thinking mode")
    if inputs["input_ids"].shape[1] + args.max_new_tokens > 32768:
        raise ValueError("Prompt and completion budget exceed Tiny Aya's context")
    generate_args = {
        **inputs,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        generate_args["temperature"] = args.temperature
        generate_args["top_p"] = 0.95
    with torch.inference_mode():
        output = model.generate(**generate_args)
    generated_ids = output[0, inputs["input_ids"].shape[1]:]
    decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
    eos = model.generation_config.eos_token_id
    stopped = generated_ids[-1].item() in (eos if isinstance(eos, list) else [eos])
    return {"raw_response": decoded, "response": extract_response(decoded),
            "completion_tokens": len(generated_ids), "prompt_tokens": inputs["input_ids"].shape[1],
            "finish_reason": "length" if len(generated_ids) >= args.max_new_tokens and not stopped else "stop"}


def main() -> None:
    args = parse_args()
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip() or args.max_new_tokens < 1 or args.temperature < 0:
        raise SystemExit("Expected non-empty input, positive token limit and nonnegative temperature")
    model, tokenizer = load_model(args)
    result = generate(model, tokenizer, args, prompt, args.seed)
    decoded = result["raw_response"]
    if args.thinking and not args.final_only:
        start, end = "<|START_THINKING|>", "<|END_THINKING|>"
        trace = decoded.split(start, 1)[-1].split(end, 1)[0].strip() if end in decoded else ""
        print(f"Thinking (requested {args.thinking_language}): {trace or '[no trace generated]'}")
    print(result["response"] or f"[No final response, finish={result['finish_reason']}]")


if __name__ == "__main__":
    main()
