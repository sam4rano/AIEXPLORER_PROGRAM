#!/usr/bin/env python3
"""Reasoning proof-of-concept study: Run models on first task of each PolyMath difficulty level.

Takes the first question from each difficulty (top, high, medium, low) and runs it through
multiple models with the PluraMath base prompt. Compiles results into a report.

Supported backends:
  - openai   (GPT-4o, o3-mini)
  - gemini   (Gemini 2.0 Flash)
  - claude   (Anthropic Claude)
  - hf       (HuggingFace serverless: Qwen, Gemma, Llama)

Usage:
  python 06_evaluate_models.py --all
  python 06_evaluate_models.py --model hf
  python 06_evaluate_models.py --model openai --en
  python 06_evaluate_models.py --model hf --en-baseline
"""

import csv
import json
import os
import time
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = ROOT_DIR / "translated"
TRANSLATED_DIR.mkdir(exist_ok=True)

BASE_PROMPT_TEMPLATE = "{question}\n\nṢe akiyesi: Jọwọ fi idahun ikẹhin sinu $\\boxed{{}}$"
EN_BASE_PROMPT_TEMPLATE = "{question}\n\nNote: Please put the final answer in $\\boxed{{}}$"

SPLITS = ["top", "high", "medium", "low"]


def load_first_questions(use_yoruba: bool = True) -> list[dict]:
    questions = []
    for split in SPLITS:
        if use_yoruba:
            csv_path = TRANSLATED_DIR / f"polymath_yor_{split}.csv"
        else:
            csv_path = ROOT_DIR / f"polymath_en_{split}.csv"

        if not csv_path.exists():
            print(f"WARNING: {csv_path} not found, skipping {split}")
            continue

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                yor_text = row.get("question_yor", row.get("question", ""))
                questions.append({
                    "id": row["id"],
                    "split": split,
                    "question_en": row.get("question", ""),
                    "question_yor": yor_text if use_yoruba else row.get("question", ""),
                    "answer": row["answer"],
                })
                break
    return questions


# ── OpenAI ──────────────────────────────────────────────────────
def query_openai(question_text: str, model: str = "gpt-4o") -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("  SKIP: OPENAI_API_KEY not set")
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": question_text}],
            temperature=0.0, max_tokens=4096,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  OpenAI ERROR: {e}")
        return None


# ── Gemini ──────────────────────────────────────────────────────
def query_gemini(question_text: str, model: str = "gemini-2.0-flash") -> str | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("  SKIP: GEMINI_API_KEY not set")
        return None
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model=model, contents=question_text,
            config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=4096),
        )
        return resp.text.strip()
    except Exception as e:
        print(f"  Gemini ERROR: {e}")
        return None


# ── Claude ──────────────────────────────────────────────────────
def query_claude(question_text: str, model: str = "claude-sonnet-4-20250514") -> str | None:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("  SKIP: ANTHROPIC_API_KEY not set")
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model, max_tokens=4096, temperature=0.0,
            messages=[{"role": "user", "content": question_text}],
        )
        return resp.content[0].text.strip()
    except Exception as e:
        print(f"  Claude ERROR: {e}")
        return None


# ── HuggingFace (via huggingface_hub) ───────────────────────────
def query_hf(question_text: str, model: str = "Qwen/Qwen2.5-72B-Instruct") -> str | None:
    api_key = os.getenv("HF_TOKEN")
    if not api_key:
        print("  SKIP: HF_TOKEN not set")
        return None
    try:
        from huggingface_hub import InferenceClient
        client = InferenceClient(token=api_key)
        resp = client.chat_completion(
            messages=[{"role": "user", "content": question_text}],
            model=model, max_tokens=4096, temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  HF ERROR: {e}")
        return None


BACKENDS = {
    "openai": {
        "func": query_openai,
        "models": ["gpt-4o", "o3-mini"],
        "label": "OpenAI",
    },
    "gemini": {
        "func": query_gemini,
        "models": ["gemini-2.0-flash"],
        "label": "Gemini",
    },
    "claude": {
        "func": query_claude,
        "models": ["claude-sonnet-4-20250514"],
        "label": "Claude",
    },
    "hf": {
        "func": query_hf,
        "models": [
            "Qwen/Qwen2.5-72B-Instruct",
            "google/gemma-3-27b-it",
            "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
        ],
        "label": "HuggingFace",
    },
}


def run_evaluation(questions: list[dict], backends_to_run: list[str],
                   use_yoruba: bool = True, use_en_baseline: bool = False) -> list[dict]:
    results = []

    for q in questions:
        question_text = q["question_yor"] if use_yoruba else q["question_en"]
        prompt = BASE_PROMPT_TEMPLATE.format(question=question_text)
        en_prompt = EN_BASE_PROMPT_TEMPLATE.format(question=q["question_en"])

        for backend_name in backends_to_run:
            if backend_name not in BACKENDS:
                continue
            backend = BACKENDS[backend_name]
            for model in backend["models"]:
                label = f"{backend['label']} ({model})"
                print(f"  [{q['id']}] {label}...", end=" ", flush=True)

                response = backend["func"](prompt, model)
                entry = {
                    "question_id": q["id"],
                    "split": q["split"],
                    "backend": backend_name,
                    "model": model,
                    "language": "yoruba" if use_yoruba else "english",
                    "expected_answer": q["answer"],
                    "prompt": prompt[:200],
                    "response": response,
                    "timestamp": datetime.now().isoformat(),
                }

                if use_en_baseline and q["question_en"]:
                    en_response = backend["func"](en_prompt, model)
                    entry["en_response"] = en_response

                results.append(entry)
                print("OK" if response else "FAIL")
                time.sleep(1.0)
    return results


def print_report(results: list[dict]):
    print(f"\n{'='*70}")
    print("PLURAMATH REASONING PROOF-OF-CONCEPT REPORT")
    print(f"{'='*70}")
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    models = {}
    for r in results:
        key = f"{r['backend']}/{r['model']}"
        models.setdefault(key, []).append(r)

    for model_key, model_results in models.items():
        print(f"\n--- {model_key} ---")
        total = len(model_results)
        responded = sum(1 for r in model_results if r["response"])
        print(f"  Responded: {responded}/{total}")
        for r in model_results:
            status = "RESPONDED" if r["response"] else "NO RESPONSE"
            print(f"  [{r['split']:6s}] {r['question_id']}: {status}")
            if r["response"]:
                preview = r["response"][:150].replace("\n", "\\n")
                print(f"           Response: {preview}...")
            print(f"           Expected:  {r['expected_answer']}")

    report_path = TRANSLATED_DIR / "evaluation_results.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nFull results: {report_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", dest="models", choices=list(BACKENDS))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--en", action="store_true", help="Use English questions (baseline)")
    parser.add_argument("--en-baseline", action="store_true", help="Also run English + Yoruba")
    args = parser.parse_args()

    backends = args.models or []
    if args.all:
        backends = list(BACKENDS)
    if not backends:
        print("Specify --model <name> or --all. Available:", ", ".join(BACKENDS))
        return

    use_yoruba = not args.en
    questions = load_first_questions(use_yoruba=use_yoruba)
    print(f"Loaded {len(questions)} questions, backends: {backends}, language: {'Yoruba' if use_yoruba else 'English'}")

    results = run_evaluation(questions, backends, use_yoruba=use_yoruba,
                             use_en_baseline=args.en_baseline)
    print_report(results)


if __name__ == "__main__":
    main()
