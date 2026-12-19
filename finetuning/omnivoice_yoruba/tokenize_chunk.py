#!/usr/bin/env python3
"""Tokenize one JSONL chunk with OmniVoice and mark it complete only after validation."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence


class TokenizeError(ValueError):
    """Raised when a chunk cannot be safely tokenized or verified."""


ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


CONDITIONING_FIELDS = ("emotion", "instruct")


def _input_metadata(path: Path) -> tuple[int, dict[str, dict[str, object]]]:
    expected: dict[str, dict[str, object]] = {}
    conditioning_keys: set[str] | None = None
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TokenizeError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            for required in ("id", "audio_path", "text", "language_id"):
                if not row.get(required):
                    raise TokenizeError(f"{path}:{line_number}: missing non-empty {required!r}")
            sample_id = str(row["id"])
            if sample_id in expected:
                raise TokenizeError(f"{path}:{line_number}: duplicate ID {sample_id!r}")
            fields = {key: row[key] for key in CONDITIONING_FIELDS if key in row}
            if "instruct" in fields and (not isinstance(fields["instruct"], str) or not fields["instruct"].strip()):
                raise TokenizeError(f"{path}:{line_number}: empty 'instruct' conditioning value")
            if conditioning_keys is None:
                conditioning_keys = set(fields)
            elif set(fields) != conditioning_keys:
                raise TokenizeError(
                    f"{path}:{line_number}: inconsistent emotion/instruct fields across chunk"
                )
            expected[sample_id] = fields
    if not expected:
        raise TokenizeError(f"chunk manifest is empty: {path}")
    return len(expected), expected


def _jsonl_count(path: Path) -> int:
    return _input_metadata(path)[0]


def _validate_output(
    attempt_dir: Path,
    expected: int,
    expected_metadata: dict[str, dict[str, object]] | None = None,
) -> None:
    data_list = attempt_dir / "data.lst"
    error_log = attempt_dir / "errors.jsonl"
    if not data_list.is_file():
        raise TokenizeError(f"OmniVoice did not create data.lst in {attempt_dir}")
    if error_log.is_file() and error_log.stat().st_size:
        raise TokenizeError(f"OmniVoice reported tokenization errors in {error_log}")
    lines = [line.split() for line in data_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise TokenizeError(f"OmniVoice wrote an empty data.lst in {attempt_dir}")
    tokenized = 0
    observed_ids: set[str] = set()
    for line_number, fields in enumerate(lines, start=1):
        if len(fields) != 4:
            raise TokenizeError(f"{data_list}:{line_number}: expected four data.lst fields")
        tar_path, metadata_path = Path(fields[0]), Path(fields[1])
        try:
            sample_count = int(fields[2])
            duration = float(fields[3])
        except ValueError as exc:
            raise TokenizeError(f"{data_list}:{line_number}: invalid sample count/duration") from exc
        if sample_count < 1 or not math.isfinite(duration) or duration <= 0:
            raise TokenizeError(f"{data_list}:{line_number}: invalid sample count/duration")
        if not tar_path.is_file() or tar_path.stat().st_size == 0:
            raise TokenizeError(f"{data_list}:{line_number}: missing/empty token archive {tar_path}")
        if not metadata_path.is_file() or metadata_path.stat().st_size == 0:
            raise TokenizeError(f"{data_list}:{line_number}: missing/empty shard metadata {metadata_path}")
        if expected_metadata is not None:
            with metadata_path.open(encoding="utf-8") as metadata_handle:
                for metadata_line, raw in enumerate(metadata_handle, start=1):
                    if not raw.strip():
                        continue
                    try:
                        metadata = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise TokenizeError(
                            f"{metadata_path}:{metadata_line}: invalid JSON metadata"
                        ) from exc
                    sample_id = str(metadata.get("id", ""))
                    if sample_id not in expected_metadata:
                        raise TokenizeError(
                            f"{metadata_path}:{metadata_line}: unexpected metadata ID {sample_id!r}"
                        )
                    if sample_id in observed_ids:
                        raise TokenizeError(
                            f"{metadata_path}:{metadata_line}: duplicate metadata ID {sample_id!r}"
                        )
                    observed_ids.add(sample_id)
                    for key, value in expected_metadata[sample_id].items():
                        if metadata.get(key) != value:
                            raise TokenizeError(
                                f"{metadata_path}:{metadata_line}: conditioning metadata {key!r} "
                                f"missing or changed for {sample_id!r}"
                            )
        tokenized += sample_count
    if tokenized != expected:
        raise TokenizeError(f"tokenized {tokenized} records, expected {expected}")
    if expected_metadata is not None and observed_ids != set(expected_metadata):
        missing = sorted(set(expected_metadata) - observed_ids)
        raise TokenizeError(
            f"conditioning metadata is missing for {len(missing)} input records; examples: {missing[:5]}"
        )


def tokenize_chunk(
    prepared_dir: Path,
    token_root: Path,
    omnivoice_dir: Path,
    split: str,
    chunk_id: int,
    attempt_id: str,
    tokenizer_path: str = "eustlb/higgs-audio-v2-tokenizer",
    workers_per_gpu: int = 2,
) -> Path:
    if split not in {"train", "val"}:
        raise TokenizeError("split must be train or val")
    if chunk_id < 0:
        raise TokenizeError("chunk ID must be nonnegative")
    if not ID_RE.fullmatch(attempt_id):
        raise TokenizeError("attempt ID may contain only letters, digits, dot, underscore, and hyphen")
    if workers_per_gpu < 1:
        raise TokenizeError("workers per GPU must be positive")
    source = prepared_dir / "chunks" / split / f"chunk-{chunk_id:06d}.jsonl"
    if not source.is_file():
        raise TokenizeError(f"chunk manifest not found: {source}")
    expected, expected_metadata = _input_metadata(source)
    token_split = "dev" if split == "val" else split
    chunk_root = token_root / token_split / f"chunk-{chunk_id:06d}"
    completed = sorted(
        path for path in chunk_root.glob("attempt-*")
        if path.is_dir() and (path / "SUCCESS").is_file()
    )
    if len(completed) > 1:
        raise TokenizeError(f"multiple successful attempts already exist for {split} chunk {chunk_id:06d}")
    if completed:
        _validate_output(completed[0], expected, expected_metadata)
        print(f"Chunk already complete, reusing {completed[0]}", flush=True)
        return completed[0]

    attempt_dir = chunk_root / f"attempt-{attempt_id}"
    if attempt_dir.exists():
        raise TokenizeError(f"attempt directory already exists without a success marker: {attempt_dir}")
    if not (omnivoice_dir / "omnivoice" / "scripts" / "extract_audio_tokens.py").is_file():
        raise TokenizeError(f"OmniVoice checkout is missing tokenization code: {omnivoice_dir}")
    audio_dir = attempt_dir / "audios"
    metadata_dir = attempt_dir / "txts"
    tar_pattern = str(audio_dir / "shard-%06d.tar")
    jsonl_pattern = str(metadata_dir / "shard-%06d.jsonl")
    invocation = {
        "input_jsonl": str(source.resolve()),
        "expected_records": expected,
        "tokenizer_path": tokenizer_path,
        "workers_per_gpu": workers_per_gpu,
        "min_num_shards": 1,
        "attempt_id": attempt_id,
    }
    attempt_dir.mkdir(parents=True)
    (attempt_dir / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n", encoding="utf-8")
    command = [
        sys.executable, "-m", "omnivoice.scripts.extract_audio_tokens",
        "--input_jsonl", str(source.resolve()),
        "--tar_output_pattern", tar_pattern,
        "--jsonl_output_pattern", jsonl_pattern,
        "--tokenizer_path", tokenizer_path,
        "--nj_per_gpu", str(workers_per_gpu),
        "--min_num_shards", "1",
        "--shuffle", "True",
        "--shuffle-seed", "42",
    ]
    print(f"Tokenizing {split} chunk {chunk_id:06d}: {expected} utterances", flush=True)
    result = subprocess.run(command, cwd=omnivoice_dir, check=False)
    if result.returncode != 0:
        raise TokenizeError(f"OmniVoice tokenization exited with status {result.returncode}; outputs kept at {attempt_dir}")
    _validate_output(attempt_dir, expected, expected_metadata)
    (attempt_dir / "SUCCESS").write_text(f"{expected} records\n", encoding="utf-8")
    print(f"Completed {split} chunk {chunk_id:06d}: {expected} utterances → {attempt_dir}", flush=True)
    return attempt_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--token-root", type=Path, required=True)
    parser.add_argument("--omnivoice-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--chunk-id", type=int, required=True)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--tokenizer-path", default="eustlb/higgs-audio-v2-tokenizer")
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        tokenize_chunk(args.prepared_dir, args.token_root, args.omnivoice_dir,
                       args.split, args.chunk_id, args.attempt_id,
                       args.tokenizer_path, args.workers_per_gpu)
    except (TokenizeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
