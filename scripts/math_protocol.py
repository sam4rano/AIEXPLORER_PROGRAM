"""Shared Yorùbá math prompts, scoring and prediction integrity checks."""
import json
from fractions import Fraction
import re
from pathlib import Path

SCORER_VERSION = "boxed-v2"
YOR_CLOSING = "Ṣe akiyesi: Jọwọ fi idahun ikẹhin sinu $\\boxed{}$"
EN_CLOSING = "Note: Please put the final answer in $\\boxed{}$"

CONDITIONS = ("yo_base", "yo_cot", "yo_en_cot", "yo_backtranslated", "en_base", "en_cot")
PROMPT_VERSION = "yor-polymath-prompts-v2"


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
    if start < 0 or text[idx + len("\\boxed"):start].strip():
        return None
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{" and not _escaped(text, i):
            depth += 1
        elif ch == "}" and not _escaped(text, i):
            depth -= 1
            if depth == 0:
                return text[start + 1:i].strip() or None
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
    s = re.sub(r"\\(?:(?:left|right|displaystyle|textstyle)(?![a-zA-Z])|[!,;: ])", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\(?:text|mathrm|mbox)\{([^{}]*)\}", r"\1", s)
    s = s.replace("{,}", ",").replace("\\%", "%")
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([A-Za-z0-9])\s*([A-Za-z0-9])", r"\\frac{\1}{\2}", s)
    if s.endswith("."):
        s = s[:-1]
    return re.sub(r"\s+", " ", s).strip()


def to_number(text: str) -> Fraction | None:
    # Preserve lists, intervals, percentages, units and other symbolic content.
    scalar = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    frac = re.fullmatch(rf"\\frac\{{({scalar})\}}\{{({scalar})\}}", text)
    try:
        if frac:
            numerator, denominator = (Fraction(x.replace(",", "")) for x in frac.groups())
            return numerator / denominator if denominator else None
        return Fraction(text.replace(",", "")) if re.fullmatch(scalar, text) else None
    except ValueError:
        return None


def is_correct(predicted: str | None, expected: str) -> bool:
    left, right = normalize(predicted), normalize(expected)
    if not left or not right:
        return False
    if left == right:
        return True
    # Accept a single variable assignment for a scalar reference only.
    b = to_number(right)
    if b is None:
        return False
    a = to_number(re.sub(r"^[A-Za-z]\s*=\s*", "", left))
    if a is None:
        return False
    if a == b:
        return True
    return ("." in left or "." in right) and abs(a - b) <= Fraction(1, 1_000_000)


def rescore(records: list[dict]) -> list[dict]:
    """Recompute from raw completion text, including historical JSONL."""
    for r in records:
        r["scorer_version"] = SCORER_VERSION
        r["truncated"] = r.get("finish_reason") == "length"
        r["extracted"] = None if r.get("error") else extract_boxed(r["response"])
        r["correct"] = None if r.get("error") else is_correct(r["extracted"], r["expected_answer"])
    return records


SETTINGS = ("model_key", "backend", "model", "local_api_mode", "local_artifact", "thinking_mode",
            "thinking_token_budget", "reasoning_token_budget", "reasoning_budget_mode",
            "prompt_version", "condition", "max_tokens", "temperature", "reasoning_effort")


def load_records(path: Path) -> list[dict]:
    """One observation per ID. A failed request may be retried, a completion may not."""
    records = {}
    if not path.exists():
        return []
    settings = None
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = row["id"]
                if row.get("backend") == "local":
                    # Historical local runs used the chat-completions endpoint.
                    row.setdefault("local_api_mode", "chat")
                if not key or not row["model_key"] or not row["expected_answer"].strip():
                    raise ValueError("missing ID, model or reference")
                if not row.get("error") and not isinstance(row["response"], str):
                    raise ValueError("missing completion text")
                if row.get("finish_reason") in {"error", "cancelled", "abort"} and not row.get("error"):
                    raise ValueError("unsuccessful finish without request error metadata")
                used = (row.get("usage") or {}).get("completion_tokens")
                if used is not None and (used < 0 or used > row["max_tokens"]):
                    raise ValueError("completion usage outside declared token budget")
                current = tuple(row.get(k) for k in SETTINGS + ("dataset_sha256", "data_variant", "sample_limit", "scorer_version"))
                if settings is not None and settings != current:
                    raise ValueError("mixed experiment settings")
                settings = current
                if key in records:
                    if not records[key].get("error"):
                        raise ValueError(f"duplicate completed ID {key}")
                    if any(row[k] != records[key][k] for k in ("split", "prompt", "expected_answer")):
                        raise ValueError(f"changed retry input for {key}")
                records[key] = row
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return list(records.values())
