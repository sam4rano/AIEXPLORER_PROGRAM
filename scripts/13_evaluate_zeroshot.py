#!/usr/bin/env python3
"""Zero-shot evaluation of the prepared Yorùbá PolyMath benchmark.

Follows the PLURAMATH protocol (Dementieva et al.):
  Conditions    : yo_base, yo_cot, yo_en_cot, yo_backtranslated, en_base, en_cot
  Hyperparams   : temperature=0.1, max_completion_tokens=8192
  Metric        : exact match of the content of \\boxed{}, per difficulty level,
                  plus difficulty-weighted accuracy
                  DW-ACC = (a_low + 2*a_medium + 4*a_high + 8*a_top) / 15

Results are written under translated/eval_zeroshot_v1/<dataset-hash>/<condition>/,
so each data snapshot and prompt condition has separate resumable JSONL output.

Usage:
  python scripts/13_evaluate_zeroshot.py --condition yo_base --model gpt-oss-20b --limit 2 --dry-run
  python scripts/13_evaluate_zeroshot.py --condition yo_en_cot --model gpt-oss-20b --limit 2
  python scripts/13_evaluate_zeroshot.py --condition en_base --model gemini-3.6-flash
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import subprocess
import time
from urllib.request import Request, urlopen
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = ROOT_DIR / "translated"
DATASET_PATH = TRANSLATED_DIR / "yor_all_eval_v1.csv"
RESULTS_ROOT = TRANSLATED_DIR / "eval_zeroshot_v1"
load_dotenv(ROOT_DIR / ".env")

csv.field_size_limit(10**9)

SPLITS = ["low", "medium", "high", "top"]
SPLIT_WEIGHTS = {"low": 1, "medium": 2, "high": 4, "top": 8}

DEFAULT_TEMPERATURE = 0.1
MAX_TOKENS = 8192  # fixed shared completion cap for comparable evaluation runs
REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")

YOR_CLOSING = "Ṣe akiyesi: Jọwọ fi idahun ikẹhin sinu $\\boxed{}$"
EN_CLOSING = "Note: Please put the final answer in $\\boxed{}$"

# Active OpenRouter roster (the 20-checkpoint roster is in
# scripts/cluster/model_roster.json). Local checkpoints use local:<served-name>.
# Keep the provider returned for each request in result metadata.
MODELS = {
    "gpt-oss-120b": {"backend": "openrouter", "model": "openai/gpt-oss-120b"},
    "gemini-3.8-flash": {"backend": "openrouter", "model": "google/gemini-3.8-flash"},
    "gemini-4-hydrogen": {"backend": "openrouter", "model": "google/gemini-4-hydrogen"},
    "gpt-5.6-luna": {"backend": "openrouter", "model": "openai/gpt-5.6-luna"},
    "gpt-5.5": {"backend": "openrouter", "model": "openai/gpt-5.5"},
    "claude-haiku-5.5": {"backend": "openrouter", "model": "anthropic/claude-haiku-5.5"},
    "claude-sonnet-5.5": {"backend": "openrouter", "model": "anthropic/claude-sonnet-5.5"},
}
GROUPS = {"openrouter": MODELS, "all": MODELS}
BACKENDS = {"openrouter", "local"}

# Older run tags and bookmarks may still use the former aliases. These remain
# addressable explicitly but are excluded from the active default roster.
LEGACY_MODELS = {
    "qwen3-4b": {"backend": "openrouter", "model": "qwen/qwen3-4b"},
    "lfm2.5-24b-a2b": {"backend": "openrouter", "model": "liquid/lfm-2.5-24b-a2b"},
    "ministral-3-14b-reasoning": {"backend": "openrouter", "model": "mistralai/ministral-14b-2512"},
    "gpt-oss-20b": {"backend": "openrouter", "model": "openai/gpt-oss-20b"},
    "nemotron-3-nano-30b": {"backend": "openrouter", "model": "nvidia/nemotron-3-nano-30b-a3b"},
    "gemma-4-31b": {"backend": "openrouter", "model": "google/gemma-4-31b-it"},
    "qwen3.5-35b-a3b": {"backend": "openrouter", "model": "qwen/qwen3.5-35b-a3b"},
    "deepseek-r1-distill-qwen-32b": {"backend": "openrouter", "model": "deepseek/deepseek-r1-distill-qwen-32b"},
    "qwen3-235b-thinking": {"backend": "openrouter", "model": "qwen/qwen3-235b-a22b-thinking-2507"},
    "gemini-3.6-flash": {"backend": "openrouter", "model": "google/gemini-3.6-flash"},
    "claude-haiku-4-5": {"backend": "openrouter", "model": "anthropic/claude-haiku-4.5"},
}

CONDITIONS = ("yo_base", "yo_cot", "yo_en_cot", "yo_backtranslated", "en_base", "en_cot")
DATA_VARIANT = "yor_num_words_v1"
PROMPT_VERSION = "yor-polymath-prompts-v2"
DATASET_SHA256 = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest() if DATASET_PATH.exists() else "missing"


# ── question loading ────────────────────────────────────────────
def load_questions(condition: str, limit: int | None = None) -> list[dict]:
    if not DATASET_PATH.exists():
        sys.exit(f"Missing {DATASET_PATH}; run scripts/17_prepare_yoruba_eval.py")
    with DATASET_PATH.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"id", "split", "question_en", "question_yor_num_words", "answer"}
    missing = sorted(required - set(rows[0] if rows else []))
    if missing:
        sys.exit(f"{DATASET_PATH} is missing columns: {missing}; regenerate the evaluation CSV")
    question_field = {
        "yo_base": "question_yor_num_words", "yo_cot": "question_yor_num_words",
        "yo_en_cot": "question_yor_num_words", "en_base": "question_en",
        "en_cot": "question_en", "yo_backtranslated": "question_en_backtranslated",
    }[condition]
    if any(question_field not in row for row in rows):
        sys.exit(f"{DATASET_PATH} needs `{question_field}` for condition `{condition}`")
    for row in rows:
        if not (row.get(question_field) or "").strip():
            sys.exit(f"{row.get('id')}: empty `{question_field}` for `{condition}`")
    if DATA_VARIANT == "yor_num_mixed_v1":
        with (TRANSLATED_DIR / "yor_all_new.csv").open(encoding="utf-8-sig", newline="") as handle:
            source = list(csv.DictReader(handle))
        if len({r["id"] for r in source}) != len(source):
            sys.exit("Duplicate IDs in yor_all_new.csv")
        lookup = {r["id"]: r for r in source}
        for row in rows:
            other = lookup.get(row["id"])
            if not other or not other.get("question_yor", "").strip():
                sys.exit(f"{row['id']}: missing original/mixed question")
            if other["answer"].strip() != row["answer"].strip():
                sys.exit(f"{row['id']}: paired answer mismatch")
            row["question_yor_num_words"] = other["question_yor"]
            row["question_field_source"] = "question_yor"
    if len({r["id"] for r in rows}) != len(rows):
        sys.exit("Duplicate benchmark IDs")
    if len(rows) != 500 or any(sum(r["split"] == level for r in rows) != 125 for level in SPLITS):
        sys.exit("Expected 500 benchmark questions, 125 per difficulty")
    rows.sort(key=lambda row: (SPLITS.index(row["split"]), row["id"]))
    if limit:
        selected = []
        for split in SPLITS:
            selected.extend([row for row in rows if row["split"] == split][:limit])
        rows = selected
    return [{**row, "question_tgt": row[question_field], "question_field": ("question_yor" if DATA_VARIANT == "yor_num_mixed_v1" and condition.startswith("yo_") and condition != "yo_backtranslated" else question_field)}
            for row in rows]


def build_prompt(q: dict, condition: str) -> str:
    instructions = {
        "yo_base": YOR_CLOSING,
        "yo_cot": "Lo Yorùbá fún gbogbo àlàyé (àwọn àmì ìṣirò lè dúró bí wọ́n ṣe rí). Ṣàlàyé ní ìgbésẹ̀ kúkúrú mẹ́ta tàbí díẹ̀; má ṣe tún ìbéèrè sọ. Fi ìdáhùn ìkẹyìn sínú $\\boxed{}$.",
        "yo_en_cot": "Use English for all explanation. Give at most three concise steps; do not restate the question. Put the final answer in $\\boxed{}$.",
        "yo_backtranslated": EN_CLOSING,
        "en_base": EN_CLOSING,
        "en_cot": "Solve the problem step by step in English. Put the final answer in $\\boxed{}$.",
    }
    return f"{q['question_tgt']}\n\n{instructions[condition]}"


# ── answer extraction + scoring ─────────────────────────────────
def extract_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed{...}, with nested-brace support."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    start = text.find("{", idx)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{" and not _escaped(text, i):
            depth += 1
        elif ch == "}" and not _escaped(text, i):
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    return None


def _escaped(text: str, i: int) -> bool:
    n = 0
    j = i - 1
    while j >= 0 and text[j] == "\\":
        n += 1
        j -= 1
    return n % 2 == 1


def normalize(text: str) -> str:
    s = (text or "").strip().strip("$").strip()
    s = re.sub(r"\\(left|right|displaystyle|textstyle|!|,|;|:| )", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\(text|mathrm|mbox)\{([^{}]*)\}", "", s)
    s = s.replace("{,}", "").replace("\\%", "%")
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([A-Za-z0-9])\s*([A-Za-z0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"^[A-Za-z]+\s*=\s*", "", s)
    if s.endswith("."):
        s = s[:-1]
    return re.sub(r"\s+", " ", s).strip()


def to_number(text: str) -> float | None:
    s = (text or "").strip().strip("$").strip()
    m = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        denom = float(m.group(2))
        return float(m.group(1)) / denom if denom else None
    try:
        return float(s.replace(",", "").replace(" ", ""))
    except ValueError:
        return None


def is_correct(predicted: str | None, expected: str) -> bool:
    if predicted is None:
        return False
    if normalize(predicted) == normalize(expected):
        return True
    a, b = to_number(predicted), to_number(expected)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    return False


# ── backends ────────────────────────────────────────────────────
def call_hf(spec: str, prompt: str, effort: str | None, max_tokens: int,
            temperature: float) -> dict:
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=os.getenv("HF_TOKEN"), timeout=180)
    kwargs = {"model": spec, "max_tokens": max_tokens, "temperature": temperature}
    if effort:
        kwargs["extra_body"] = {"reasoning_effort": effort}
    resp = client.chat_completion(messages=[{"role": "user", "content": prompt}], **kwargs)
    choice = resp.choices[0]
    msg = choice.message
    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
    return {"content": msg.content or "", "reasoning": reasoning,
            "finish_reason": choice.finish_reason, "usage": _usage(resp)}


def call_openai_compatible(spec: str, prompt: str, effort: str | None,
                           api_key: str, base_url: str | None, effort_key: str,
                           max_tokens: int, temperature: float,
                           reasoning_token_budget: int | None = None) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=180)
    kwargs = {"model": spec, "messages": [{"role": "user", "content": prompt}]}
    if reasoning_token_budget is not None and effort:
        raise ValueError("Set either --reasoning-token-budget or --reasoning-effort, not both")
    if reasoning_token_budget is not None and effort_key == "reasoning":
        kwargs["extra_body"] = {"reasoning": {"max_tokens": reasoning_token_budget}}
    elif effort:
        kwargs["extra_body"] = {effort_key: {"effort": effort} if effort_key == "reasoning" else effort}
    try:
        resp = client.chat.completions.create(
            max_completion_tokens=max_tokens, temperature=temperature, **kwargs)
    except Exception as e:
        if "temperature" not in str(e).lower():
            raise
        resp = client.chat.completions.create(max_completion_tokens=max_tokens, **kwargs)
    choice = resp.choices[0]
    extra = getattr(choice.message, "model_extra", None) or {}
    reasoning = getattr(choice.message, "reasoning", None) or \
        getattr(choice.message, "reasoning_content", None) or \
        extra.get("reasoning") or extra.get("reasoning_content") or ""
    response_meta = getattr(resp, "model_extra", None) or {}
    return {"content": choice.message.content or "", "reasoning": reasoning,
            "finish_reason": choice.finish_reason, "usage": _usage(resp),
            "served_model": getattr(resp, "model", None) or spec,
            "provider": response_meta.get("provider")}


def call_gemini(spec: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=spec, contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature,
                                            max_output_tokens=max_tokens))
    return {"content": (resp.text or ""), "reasoning": "", "finish_reason": None, "usage": None}


def call_claude(spec: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"), timeout=180)
    resp = client.messages.create(model=spec, max_tokens=max_tokens, temperature=temperature,
                                  messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return {"content": text, "reasoning": "", "finish_reason": resp.stop_reason, "usage": None}


def _usage(resp) -> dict | None:
    u = getattr(resp, "usage", None)
    if u is None:
        return None
    out = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if hasattr(u, key):
            out[key] = getattr(u, key)
    return out or None


def call_model(entry: dict, prompt: str, max_tokens: int, temperature: float) -> dict:
    backend, spec = entry["backend"], entry["model"]
    effort = entry.get("effort")
    if backend == "local":
        from openai import OpenAI
        client = OpenAI(api_key="local", base_url=entry["base_url"], timeout=600)
        extra = {}
        if entry.get("thinking") != "default":
            extra["chat_template_kwargs"] = {"enable_thinking": entry["thinking"] == "on"}
        if entry.get("thinking_token_budget") is not None:
            extra["thinking_token_budget"] = entry["thinking_token_budget"]
        kwargs = {"reasoning_effort": effort} if effort else {}
        resp = client.chat.completions.create(
            model=spec, messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=temperature, extra_body=extra, **kwargs)
        choice = resp.choices[0]
        msg = choice.message
        return {"content": msg.content or "", "reasoning": getattr(msg, "reasoning_content", None)
                or getattr(msg, "reasoning", None) or "", "finish_reason": choice.finish_reason,
                "usage": _usage(resp), "served_model": resp.model, "provider": "local"}
    if backend == "hf":
        return call_hf(spec, prompt, effort, max_tokens, temperature)
    if backend == "openrouter":
        return call_openai_compatible(spec, prompt, effort,
                                      os.getenv("OPENROUTER_API_KEY", ""),
                                      "https://openrouter.ai/api/v1", "reasoning", max_tokens,
                                      temperature, entry.get("reasoning_token_budget"))
    if backend == "openai":
        return call_openai_compatible(spec, prompt, effort,
                                      os.getenv("OPENAI_API_KEY", ""), None, "reasoning_effort",
                                      max_tokens, temperature)
    if backend == "gemini":
        return call_gemini(spec, prompt, max_tokens, temperature)
    if backend == "claude":
        return call_claude(spec, prompt, max_tokens, temperature)
    raise ValueError(f"Unknown backend: {backend}")


RETRYABLE = ("rate limit", "429", "too many", "overloaded", "503", "502", "500",
             "timeout", "timed out", "temporarily", "connection", "unavailable")


def with_retries(fn, retries: int, base_delay: float):
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            msg = str(e).lower()
            if attempt < retries and any(k in msg for k in RETRYABLE):
                delay = min(60.0, base_delay * 2 ** attempt) * (0.5 + random.random())
                print(f"retry {attempt + 1}/{retries} in {delay:.1f}s: {str(e)[:100]}", flush=True)
                time.sleep(delay)
            else:
                raise


# ── run + resume ────────────────────────────────────────────────
def model_slug(key: str, entry: dict) -> str:
    if key != "custom":
        return key
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"{entry['backend']}_{entry['model']}")


def resolve_models(specs: list[str], group: str) -> list[tuple[str, dict]]:
    if not specs:
        return list(GROUPS[group].items())
    resolved = []
    for spec in specs:
        if spec in MODELS or spec in LEGACY_MODELS:
            resolved.append((spec, MODELS.get(spec, LEGACY_MODELS.get(spec))))
            continue
        backend, _, model = spec.partition(":")
        if backend in BACKENDS and model:
            resolved.append((model_slug("custom", {"backend": backend, "model": model}),
                             {"backend": backend, "model": model}))
        else:
            sys.exit(f"Unknown model '{spec}'. Use a registered key or backend:model "
                     f"(backends: {', '.join(sorted(BACKENDS))})")
    return resolved


def configure_openrouter_reasoning(models: list[tuple[str, dict]], budget: int) -> list[tuple[str, dict]]:
    """Use OpenRouter's model metadata before sending an optional reasoning cap."""
    if budget <= 0 or not any(entry["backend"] == "openrouter" for _, entry in models):
        return models
    request = Request("https://openrouter.ai/api/v1/models")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urlopen(request, timeout=30) as response:
            catalog = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise SystemExit(f"Could not read OpenRouter model capabilities for reasoning budget: {exc}")
    catalog_by_id = {item.get("id"): item for item in catalog.get("data", []) if item.get("id")}
    configured = []
    for key, entry in models:
        current = dict(entry)
        if current["backend"] == "openrouter":
            info = catalog_by_id.get(current["model"])
            if info is None:
                raise SystemExit(f"OpenRouter did not return capability metadata for {current['model']}")
            reasoning = info.get("reasoning")
            if reasoning:
                current["reasoning_token_budget"] = budget
                current["reasoning_budget_mode"] = (
                    "direct" if reasoning.get("supports_max_tokens") else "effort_mapped"
                )
            else:
                current["reasoning_budget_mode"] = "not_advertised"
                print(f"Warning: {current['model']} advertises no OpenRouter reasoning controls; "
                      "no reasoning-token budget will be sent.", flush=True)
        configured.append((key, current))
    return configured


def load_done(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error") is None and rec.get("response"):
                done.add(rec["id"])
    return done


def run_one(key: str, entry: dict, q: dict, args) -> dict:
    prompt = build_prompt(q, args.condition)
    language = "english" if args.condition in {"yo_backtranslated", "en_base", "en_cot"} else "yoruba"
    requested_response_language = {
        "yo_cot": "yoruba", "yo_en_cot": "english", "en_cot": "english",
    }.get(args.condition)
    t0 = time.time()
    try:
        out = with_retries(lambda: call_model(entry, prompt, args.max_tokens, args.temperature),
                           args.retries, args.retry_delay)
        extracted = extract_boxed(out["content"])
        return {
            "id": q["id"], "split": q["split"], "language": language,
            "requested_response_language": requested_response_language,
            "model_key": key, "backend": entry["backend"], "model": entry["model"],
            "served_model": out.get("served_model", entry["model"]),
            "provider": out.get("provider"),
            "local_artifact": entry.get("artifact"), "thinking_mode": entry.get("thinking"),
            "thinking_token_budget": entry.get("thinking_token_budget"),
            "reasoning_token_budget": entry.get("reasoning_token_budget"),
            "reasoning_budget_mode": entry.get("reasoning_budget_mode"),
            "condition": args.condition, "prompt_version": PROMPT_VERSION,
            "temperature": args.temperature, "reasoning_effort": entry.get("effort"),
            "data_variant": DATA_VARIANT,
            "dataset_sha256": DATASET_SHA256, "question_field": q.get("question_field"),
            "prompt": prompt, "response": out["content"], "reasoning": out["reasoning"],
            "expected_answer": q["answer"], "extracted": extracted,
            "correct": is_correct(extracted, q["answer"]),
            "finish_reason": out.get("finish_reason"), "usage": out.get("usage"),
            "max_tokens": args.max_tokens,
            "latency_s": round(time.time() - t0, 2), "error": None,
            "timestamp": datetime.now().isoformat(),
        }
    except Exception as e:
        return {
            "id": q["id"], "split": q["split"], "language": language,
            "requested_response_language": requested_response_language,
            "model_key": key, "backend": entry["backend"], "model": entry["model"],
            "max_tokens": args.max_tokens,
            "thinking_token_budget": entry.get("thinking_token_budget"),
            "reasoning_token_budget": entry.get("reasoning_token_budget"),
            "reasoning_budget_mode": entry.get("reasoning_budget_mode"),
            "condition": args.condition, "prompt_version": PROMPT_VERSION,
            "temperature": args.temperature, "reasoning_effort": entry.get("effort"),
            "data_variant": DATA_VARIANT,
            "dataset_sha256": DATASET_SHA256, "question_field": q.get("question_field"),
            "prompt": prompt, "response": None, "reasoning": None,
            "expected_answer": q["answer"], "extracted": None, "correct": False,
            "finish_reason": None, "usage": None,
            "latency_s": round(time.time() - t0, 2),
            "error": f"{type(e).__name__}: {e}",
            "timestamp": datetime.now().isoformat(),
        }


def rec_status(rec: dict) -> str:
    if rec.get("error"):
        return "ERROR"
    if rec.get("correct"):
        return "OK"
    return "no-box" if rec.get("extracted") is None else "wrong"


def run_model(key: str, entry: dict, questions: list[dict], args) -> Path:
    path = RESULTS_ROOT / DATA_VARIANT / DATASET_SHA256[:12] / args.run_tag / args.condition / f"{key}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if line.strip():
                    try:
                        json.loads(line)
                    except json.JSONDecodeError:
                        raise SystemExit(f"Malformed saved JSONL at {path}:{number}; repair before resuming")
        for previous in load_records(path):
            if any(previous.get(field) != value for field, value in {
                "local_artifact": entry.get("artifact"), "thinking_mode": entry.get("thinking"),
                "thinking_token_budget": entry.get("thinking_token_budget"),
                "reasoning_token_budget": entry.get("reasoning_token_budget"),
                "reasoning_budget_mode": entry.get("reasoning_budget_mode"),
                "prompt_version": PROMPT_VERSION,
                "max_tokens": args.max_tokens, "temperature": args.temperature,
                "reasoning_effort": entry.get("effort"),
            }.items()):
                raise SystemExit("Run settings differ from saved results; use a new --run-tag")
    done = load_done(path)
    todo = [q for q in questions if q["id"] not in done]
    print(f"\n[{key}] {entry['backend']}:{entry['model']}  "
          f"{len(done)} done, {len(todo)} to run, concurrency={args.concurrency}", flush=True)

    with open(path, "a", encoding="utf-8") as f:
        if args.concurrency <= 1:
            for i, q in enumerate(todo, 1):
                rec = run_one(key, entry, q, args)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  [{i}/{len(todo)}] {q['id']} {rec_status(rec)}", flush=True)
                if i < len(todo):
                    time.sleep(args.sleep)
            return path

        from concurrent.futures import ThreadPoolExecutor, as_completed
        from threading import Lock
        done_count = 0
        lock = Lock()

        def worker(q):
            nonlocal done_count
            rec = run_one(key, entry, q, args)
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done_count += 1
                print(f"  [{done_count}/{len(todo)}] {q['id']} {rec_status(rec)}", flush=True)
            return rec

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(worker, q) for q in todo]
            for fut in as_completed(futures):
                fut.result()
    return path


# ── scoring + report ────────────────────────────────────────────
def load_records(path: Path) -> list[dict]:
    records = {}
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[rec["id"]] = rec
    return list(records.values())


def rescore(records: list[dict]) -> list[dict]:
    for rec in records:
        if not rec.get("error"):
            rec["correct"] = is_correct(rec.get("extracted"), rec["expected_answer"])
    return records


def summarize(key: str, records: list[dict]) -> dict:
    stats = {"model_key": key, "n": len(records), "errors": 0, "no_boxed": 0,
             "valid_responses": 0, "scored_answers": 0, "truncated": 0,
             "answer_coverage_pct": None, "accuracy_scored_pct": None,
             "per_level": {}, "overall_acc": None, "dw_acc": None}
    for split in SPLITS:
        rows = [r for r in records if r["split"] == split]
        valid = [r for r in rows if not r.get("error")]
        scored = [r for r in valid if r.get("extracted") is not None]
        n_ok = sum(1 for r in valid if r.get("correct"))
        level_correct = sum(1 for r in scored if r.get("correct"))
        stats["per_level"][split] = {
            "n": len(rows), "errors": len(rows) - len(valid), "valid_responses": len(valid),
            "scored_answers": len(scored), "correct": n_ok,
            "acc": round(100 * n_ok / len(valid), 1) if valid else None,
            "accuracy_scored_pct": round(100 * level_correct / len(scored), 1) if scored else None,
            "answer_coverage_pct": round(100 * len(scored) / len(valid), 1) if valid else None,
        }
    stats["errors"] = sum(1 for r in records if r.get("error"))
    stats["no_boxed"] = sum(1 for r in records if not r.get("error") and r.get("extracted") is None)
    stats["valid_responses"] = stats["n"] - stats["errors"]
    stats["scored_answers"] = sum(1 for r in records if not r.get("error") and r.get("extracted") is not None)
    stats["truncated"] = sum(1 for r in records if r.get("finish_reason") == "length")
    stats["answer_coverage_pct"] = round(100 * stats["scored_answers"] / stats["valid_responses"], 1) if stats["valid_responses"] else None
    stats["accuracy_scored_pct"] = round(100 * sum(1 for r in records if not r.get("error") and r.get("extracted") is not None and r.get("correct")) / stats["scored_answers"], 1) if stats["scored_answers"] else None
    if stats["valid_responses"]:
        stats["overall_acc"] = round(100 * sum(1 for r in records if not r.get("error") and r.get("correct")) / stats["valid_responses"], 1)
        dw = 0.0
        for split in SPLITS:
            pl = stats["per_level"][split]
            dw += SPLIT_WEIGHTS[split] * (pl["acc"] or 0.0)
        stats["dw_acc"] = round(dw / 15, 1)
    return stats


def print_report(summaries: list[dict], max_tokens: int, temperature: float,
                 reasoning_effort: str | None, thinking_token_budget: int | None):
    print(f"\n{'=' * 92}")
    print("YORÙBÁ POLYMATH ZERO-SHOT REPORT")
    print(f"temperature={temperature}  max_completion_tokens={max_tokens}  "
          f"reasoning_effort={reasoning_effort or 'provider-default'}  "
          f"thinking_token_budget={thinking_token_budget if thinking_token_budget is not None else 'none'}")
    print(f"{'=' * 92}")
    header = f"{'model':22s} {'low':>6s} {'medium':>7s} {'high':>6s} {'top':>6s} {'DW-ACC':>7s} {'n':>5s} {'err':>4s} {'no-box':>7s}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        pl = s["per_level"]
        fmt = lambda x: "—" if x is None else f"{x:.1f}"
        print(f"{s['model_key']:22s} {fmt(pl['low']['acc']):>6s} {fmt(pl['medium']['acc']):>7s} "
              f"{fmt(pl['high']['acc']):>6s} {fmt(pl['top']['acc']):>6s} "
              f"{fmt(s['dw_acc']):>7s} {s['n']:>5d} {s['errors']:>4d} {s['no_boxed']:>7d}")


def main():
    ap = argparse.ArgumentParser(description="Zero-shot Yorùbá PolyMath evaluation (PluraMath-aligned conditions)")
    ap.add_argument("--model", action="append", dest="models", default=[],
                    help="Registered model key or openrouter:model (repeatable)")
    ap.add_argument("--variant", choices=("words", "mixed", "both"), default="words")
    ap.add_argument("--group", default="all", choices=list(GROUPS), help="Model group to run")
    ap.add_argument("--local-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--local-artifact", help="Exact checkpoint revision and precision/quantization for local runs")
    ap.add_argument("--local-thinking", choices=("default", "on", "off"), default="default")
    ap.add_argument("--thinking-token-budget", type=int, default=0,
                    help="Per-request reasoning budget for a local vLLM model that supports it; default is disabled")
    ap.add_argument("--reasoning-token-budget", type=int, default=0,
                    help="Optional OpenRouter reasoning cap; checked against live model capabilities")
    ap.add_argument("--condition", required=True, choices=CONDITIONS,
                    help="Prompt/data condition; outputs are isolated by condition and dataset hash")
    ap.add_argument("--run-tag", default="main",
                    help="Output namespace (use a distinct tag such as smoke-20261017 for smoke checks)")
    ap.add_argument("--limit", type=int, help="Questions per difficulty level (smoke tests)")
    ap.add_argument("--sleep", type=float, default=1.0, help="Seconds between requests")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="Parallel requests per model (OpenRouter handles many)")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="Shared maximum completion tokens (default: 8192)")
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                    help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})")
    ap.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default="none",
                    help="Reasoning effort for supporting providers (default: none/provider default)")
    ap.add_argument("--retries", type=int, default=5, help="Retries for transient/rate-limit errors")
    ap.add_argument("--retry-delay", type=float, default=2.0, help="Base backoff delay (doubles)")
    ap.add_argument("--score-only", action="store_true", help="Rescore results, no API calls")
    ap.add_argument("--dry-run", action="store_true", help="Show plan without calling APIs")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_tag):
        ap.error("--run-tag may contain only letters, numbers, period, underscore, and hyphen")

    global DATA_VARIANT, DATASET_SHA256
    if args.variant == "mixed":
        DATA_VARIANT = "yor_num_mixed_v1"
        DATASET_SHA256 = hashlib.sha256(DATASET_PATH.read_bytes() +
            (TRANSLATED_DIR / "yor_all_new.csv").read_bytes()).hexdigest()
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be positive; omit it for all 500 questions")
    if (args.max_tokens <= 0 or args.concurrency <= 0 or args.sleep < 0
            or args.thinking_token_budget < 0 or args.reasoning_token_budget < 0):
        ap.error("Token caps/concurrency must be positive, reasoning budgets nonnegative and sleep nonnegative")
    if ((args.thinking_token_budget and args.thinking_token_budget >= args.max_tokens)
            or (args.reasoning_token_budget and args.reasoning_token_budget >= args.max_tokens)):
        ap.error("A reasoning-token budget must be smaller than --max-tokens to leave room for the final answer")
    if args.variant == "both":
        # Validate both sources before spending on either variant.
        load_questions(args.condition, limit=args.limit)
        DATA_VARIANT = "yor_num_mixed_v1"
        load_questions(args.condition, limit=args.limit)
        DATA_VARIANT = "yor_num_words_v1"
        for variant in ("words", "mixed"):
            child_args = [a for a in sys.argv[1:]]
            for i, arg in enumerate(child_args):
                if arg == "--variant": child_args[i + 1] = variant
                elif arg.startswith("--variant="): child_args[i] = "--variant=" + variant
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *child_args], check=True)
        if not args.dry_run:
            from eval_reports import export_paired
            export_paired(RESULTS_ROOT, args.run_tag, args.condition)
        return
    models = resolve_models(args.models, args.group)
    has_openrouter = any(entry["backend"] == "openrouter" for _, entry in models)
    if args.reasoning_token_budget > 0 and not has_openrouter:
        ap.error("--reasoning-token-budget applies to OpenRouter models; use --thinking-token-budget for supported local vLLM models")
    if args.reasoning_token_budget > 0 and args.reasoning_effort != "none" and has_openrouter:
        ap.error("Use either --reasoning-token-budget or --reasoning-effort for OpenRouter, not both")
    effort = None if args.reasoning_effort == "none" else args.reasoning_effort
    models = [(key, {**entry, "effort": effort}) for key, entry in models]
    models = configure_openrouter_reasoning(models, args.reasoning_token_budget)
    if any(entry["backend"] == "local" for _, entry in models):
        if not args.local_artifact:
            ap.error("Local runs require --local-artifact with checkpoint revision and precision")
        if args.run_tag == "main":
            ap.error("Use a distinct --run-tag for local model/precision/thinking settings")
        models = [(key, {**entry, "base_url": args.local_base_url,
                          "artifact": args.local_artifact, "thinking": args.local_thinking,
                          "thinking_token_budget": (args.thinking_token_budget
                              if args.thinking_token_budget > 0 and args.local_thinking != "off" else None)})
                  for key, entry in models]
    questions = load_questions(args.condition, limit=args.limit)
    print(f"Loaded {len(questions)} questions ({len(set(q['id'] for q in questions))} unique), "
          f"{len(models)} model(s), condition={args.condition}, variant={DATA_VARIANT}, "
          f"dataset_sha256={DATASET_SHA256[:12]}")

    if args.dry_run:
        for key, entry in models:
            result_path = RESULTS_ROOT / DATA_VARIANT / DATASET_SHA256[:12] / args.run_tag / args.condition / f"{key}.jsonl"
            done = load_done(result_path)
            print(f"  {key:22s} {entry['backend']}:{entry['model']}  "
                  f"would run {len(questions) - len(done)}; output={result_path}")
        return

    if not args.dry_run:
        import openpyxl  # Fail before requests if Excel export dependencies are missing.
    if not args.score_only:
        if any(entry["backend"] == "openrouter" for _, entry in models) and not os.getenv("OPENROUTER_API_KEY"):
            sys.exit("OPENROUTER_API_KEY is not set; add it to .env before sending model requests")
        for key, entry in models:
            run_model(key, entry, questions, args)

    summaries = []
    all_records = []
    for key, entry in models:
        result_path = RESULTS_ROOT / DATA_VARIANT / DATASET_SHA256[:12] / args.run_tag / args.condition / f"{key}.jsonl"
        records = rescore(load_records(result_path))
        records = [r for r in records if r["id"] in {q["id"] for q in questions}]
        all_records.extend(records)
        if records:
            summaries.append(summarize(key, records))
    if not summaries:
        sys.exit("No results found. Run without --score-only first.")

    effective_thinking_budget = next((entry.get("thinking_token_budget") for _, entry in models
                                      if entry["backend"] == "local"), None)
    reasoning_budgets = {key: {"tokens": entry.get("reasoning_token_budget"),
                               "mode": entry.get("reasoning_budget_mode")}
                         for key, entry in models if entry["backend"] == "openrouter"}
    results = {"meta": {"temperature": args.temperature, "max_completion_tokens": args.max_tokens,
                        "reasoning_effort": effort,
                        "condition": args.condition, "run_tag": args.run_tag,
                        "prompt_version": PROMPT_VERSION,
                        "thinking_token_budget": effective_thinking_budget,
                        "reasoning_token_budgets": reasoning_budgets,
                        "data_variant": DATA_VARIANT,
                        "dataset_sha256": DATASET_SHA256,
                        "generated": datetime.now().isoformat()},
               "models": summaries}
    out_path = RESULTS_ROOT / DATA_VARIANT / DATASET_SHA256[:12] / args.run_tag / args.condition / "summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    from eval_reports import export_reports
    export_reports(out_path.parent, all_records, len(questions))
    print_report(summaries, args.max_tokens, args.temperature, effort, effective_thinking_budget)
    print(f"\nSummary: {out_path}")


if __name__ == "__main__":
    sys.exit(main())
