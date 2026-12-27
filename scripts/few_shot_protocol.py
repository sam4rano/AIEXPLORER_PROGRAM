"""Versioned, optional few-shot demonstrations for the Yoruba math evaluator."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip()


def load_examples(path: Path):
    raw = path.read_bytes()
    data = json.loads(raw)
    examples = data["examples"]
    if not isinstance(examples, list) or not 1 <= len(examples) <= 8:
        raise ValueError("Expected 1–8 examples")
    seen = set()
    for ex in examples:
        for field in ("id", "question_yoruba", "solution_yoruba", "solution_english", "answer"):
            if not isinstance(ex.get(field), str) or not ex[field].strip():
                raise ValueError(f"Missing or empty example field {field}")
        if ex["id"] in seen:
            raise ValueError("Duplicate demonstration ID")
        seen.add(ex["id"])
        if "\\boxed" in ex["solution_yoruba"] or "\\boxed" in ex["solution_english"]:
            raise ValueError("Solutions should omit the final box; it is added automatically")
    return examples, hashlib.sha256(raw).hexdigest()


def validate_separation(examples, questions):
    # Exact normalized matches are blocked. Semantic duplicates require review.
    targets = {normalized(q[k]) for q in questions for k in
               ("question_tgt", "question_en", "question_yor_num_words") if q.get(k)}
    if any(normalized(ex["question_yoruba"]) in targets for ex in examples):
        raise ValueError("A demonstration exactly matches an evaluation question")


def render_prompt(base_prompt, examples, language):
    field = {"yoruba": "solution_yoruba", "english": "solution_english"}[language]
    blocks = ["Worked examples. Solve the final question independently."]
    for i, ex in enumerate(examples, 1):
        blocks.append(f"Example {i}\nQuestion: {ex['question_yoruba']}\n"
                      f"Solution: {ex[field]}\nFinal answer: $\\boxed{{{ex['answer']}}}$")
    blocks.append(f"Final question\n{base_prompt}")
    return "\n\n".join(blocks)
