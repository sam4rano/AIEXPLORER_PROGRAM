#!/usr/bin/env python3
"""Build OmniVoice's data config from completed tokenization chunks only."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence


class DataConfigError(ValueError):
    """Raised when the tokenized data is incomplete or inconsistent."""


def _data_list(path: Path, expected_records: int) -> list[str]:
    if not path.is_file():
        raise DataConfigError(f"missing OmniVoice data.lst: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise DataConfigError(f"empty OmniVoice data.lst: {path}")
    total_records = 0
    for line_number, line in enumerate(lines, start=1):
        fields = line.split()
        if len(fields) != 4:
            raise DataConfigError(f"{path}:{line_number}: expected tar path, JSONL path, count, duration")
        tar_path, jsonl_path, raw_count, raw_duration = fields
        try:
            count = int(raw_count)
            duration = float(raw_duration)
        except ValueError as exc:
            raise DataConfigError(f"{path}:{line_number}: invalid count or duration") from exc
        if count < 1 or not math.isfinite(duration) or duration <= 0:
            raise DataConfigError(f"{path}:{line_number}: count and duration must be positive")
        total_records += count
        for output in (Path(tar_path), Path(jsonl_path)):
            if not output.is_file() or output.stat().st_size == 0:
                raise DataConfigError(f"{path}:{line_number}: output missing or empty: {output}")
    if total_records != expected_records:
        raise DataConfigError(
            f"{path}: expected {expected_records} records, found {total_records}"
        )
    return lines


def _successful_attempts(token_root: Path, split: str, chunk_id: int) -> list[Path]:
    token_split = "dev" if split == "val" else split
    chunk_dir = token_root / token_split / f"chunk-{chunk_id:06d}"
    return sorted(
        (attempt for attempt in chunk_dir.glob("attempt-*") if (attempt / "SUCCESS").is_file()),
        key=lambda path: path.name,
    )


def build_data_config(prepared_dir: Path, token_root: Path, output_path: Path) -> dict[str, object]:
    if output_path.exists():
        raise DataConfigError(f"output already exists; choose a new path to preserve the previous config: {output_path}")
    audit_path = prepared_dir / "data_audit.json"
    if not audit_path.is_file():
        raise DataConfigError(f"prepared data audit not found: {audit_path}")
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        chunk_counts = audit["tokenization_chunks"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DataConfigError(f"invalid prepared data audit: {audit_path}") from exc

    config: dict[str, object] = {}
    for split, config_split in (("train", "train"), ("val", "dev")):
        try:
            expected_chunks = int(chunk_counts[split])
        except (KeyError, TypeError, ValueError) as exc:
            raise DataConfigError(f"audit has no valid chunk count for {split}") from exc
        if expected_chunks < 1:
            raise DataConfigError(f"audit reports no {split} chunks")
        manifest_paths: list[str] = []
        for chunk_id in range(expected_chunks):
            attempts = _successful_attempts(token_root, split, chunk_id)
            if not attempts:
                raise DataConfigError(f"no successful tokenization for {split} chunk {chunk_id:06d}")
            if len(attempts) > 1:
                raise DataConfigError(
                    f"multiple successful attempts for {split} chunk {chunk_id:06d}; "
                    "choose one explicitly before building the training config"
                )
            attempt = attempts[0]
            chunk_manifest = prepared_dir / "chunks" / split / f"chunk-{chunk_id:06d}.jsonl"
            if not chunk_manifest.is_file():
                raise DataConfigError(f"prepared chunk manifest not found: {chunk_manifest}")
            with chunk_manifest.open(encoding="utf-8") as handle:
                expected_records = sum(1 for line in handle if line.strip())
            _data_list(attempt / "data.lst", expected_records)
            manifest_paths.append(str((attempt / "data.lst").resolve()))
        config[config_split] = [{"language_id": "yo", "manifest_path": manifest_paths, "repeat": 1}]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(
        f"Data config ready: {len(config['train'][0]['manifest_path'])} train chunk manifests, "
        f"{len(config['dev'][0]['manifest_path'])} dev chunk manifests → {output_path}",
        flush=True,
    )
    return config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--token-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        build_data_config(args.prepared_dir, args.token_root, args.output)
    except (DataConfigError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
