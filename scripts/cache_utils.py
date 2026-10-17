#!/usr/bin/env python3
"""Shared cache helpers for the DeepMath translation pipeline."""

import json
from pathlib import Path


def load_cache(path: Path) -> dict[str, str]:
    """Load the translation cache, handling both JSONL (new) and
    tab-separated (legacy) formats. Legacy multi-line entries are reconstructed
    by buffering lines without a tab; unreadable lines are skipped."""
    translations: dict[str, str] = {}
    if not path.exists():
        return translations
    pending: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            if not stripped:
                pending.append(line)
                continue
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    rec = json.loads(stripped)
                    if "s" in rec and "t" in rec:
                        translations[rec["s"]] = rec["t"]
                        continue
                except json.JSONDecodeError:
                    pass
            if "\t" in line:
                text_part, yor = line.split("\t", 1)
                text = "\n".join(pending + [text_part])
                translations[text] = yor
                pending = []
            else:
                pending.append(line)
    return translations


def append_cache(path: Path, text: str, yor: str) -> None:
    """Append one entry to a JSONL cache file."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"s": text, "t": yor}, ensure_ascii=False) + "\n")
