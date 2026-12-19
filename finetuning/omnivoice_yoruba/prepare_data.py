#!/usr/bin/env python3
"""Audit the COMA Wazobia Yorùbá index and create speaker-safe OmniVoice JSONL splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


class DatasetError(ValueError):
    """Raised when an index cannot safely be used for training."""


@dataclass(frozen=True)
class Record:
    sample_id: str
    speaker_id: str
    text: str
    audio_path: Path
    duration_seconds: float
    emotion: str


REQUIRED_COLUMNS = {"speakerId", "transcript", "filename"}
EMOTION_INSTRUCTIONS = {
    "PROFESSIONAL": "Speak in a neutral, professional tone.",
    "HAPPY": "Speak happily in a warm, upbeat tone.",
    "EMPATHETIC": "Speak with calm empathy, warmth, and attentive customer-service delivery.",
}
CONDITIONING_MODES = ("baseline", "emotion")


def _resolve_audio_path(data_root: Path, filename: str, row_number: int) -> Path:
    relative = Path(filename.strip())
    if not filename.strip() or relative.is_absolute() or ".." in relative.parts:
        raise DatasetError(f"row {row_number}: unsafe or empty filename {filename!r}")
    root = data_root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise DatasetError(f"row {row_number}: filename escapes data root: {filename!r}")
    return path


def read_index(index_path: Path, data_root: Path) -> list[Record]:
    """Read the Wazobia TSV columns and verify each row points to one local WAV."""
    if not index_path.is_file():
        raise DatasetError(f"index file not found: {index_path}")
    records: list[Record] = []
    seen_paths: set[str] = set()
    missing_audio: list[tuple[int, str]] = []
    with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise DatasetError(f"index has no header: {index_path}")
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_columns:
            raise DatasetError(f"index missing required columns: {', '.join(sorted(missing_columns))}")
        for row_number, row in enumerate(reader, start=2):
            speaker_id = (row.get("speakerId") or "").strip()
            text = unicodedata.normalize("NFC", (row.get("transcript") or "").strip())
            filename = row.get("filename") or ""
            if not speaker_id:
                raise DatasetError(f"row {row_number}: empty speakerId")
            if not text:
                raise DatasetError(f"row {row_number}: empty transcript")
            audio_path = _resolve_audio_path(data_root, filename, row_number)
            relative = audio_path.relative_to(data_root.resolve()).as_posix()
            if relative in seen_paths:
                raise DatasetError(f"row {row_number}: duplicate sample ID/audio path {relative!r}")
            seen_paths.add(relative)
            if not audio_path.is_file():
                missing_audio.append((row_number, filename.strip()))
            raw_duration = (row.get("duration_seconds") or "").strip()
            try:
                duration = float(raw_duration) if raw_duration else 0.0
            except ValueError as exc:
                raise DatasetError(f"row {row_number}: invalid duration_seconds {raw_duration!r}") from exc
            if not math.isfinite(duration) or duration < 0:
                raise DatasetError(f"row {row_number}: invalid duration_seconds {raw_duration!r}")
            records.append(Record(
                sample_id=relative.removesuffix(".wav"),
                speaker_id=speaker_id,
                text=text,
                audio_path=audio_path,
                duration_seconds=duration,
                emotion=(row.get("emotion") or "").strip(),
            ))
            if (row_number - 1) % 25000 == 0:
                print(f"Read {row_number - 1:,} index rows", flush=True)
    if missing_audio:
        examples = ", ".join(f"row {row}: {name}" for row, name in missing_audio[:10])
        remaining = len(missing_audio) - min(10, len(missing_audio))
        suffix = f"; and {remaining} more" if remaining else ""
        raise DatasetError(f"{len(missing_audio)} missing audio files: {examples}{suffix}")
    if not records:
        raise DatasetError(f"index contains no usable rows: {index_path}")
    return records


def _speaker_splits(records: Sequence[Record], seed: int) -> dict[str, str]:
    speakers: dict[str, int] = {}
    for record in records:
        speakers[record.speaker_id] = speakers.get(record.speaker_id, 0) + 1
    if len(speakers) < 3:
        raise DatasetError("at least three distinct speakers are required for train/val/test splits")

    rng = random.Random(seed)
    groups = list(speakers.items())
    rng.shuffle(groups)
    groups.sort(key=lambda item: item[1], reverse=True)
    proportions = {"train": 0.90, "val": 0.05, "test": 0.05}
    targets = {name: len(records) * proportion for name, proportion in proportions.items()}
    assigned = {name: 0 for name in proportions}
    split_by_speaker: dict[str, str] = {}
    for speaker_id, size in groups:
        # Fill the split furthest below its target, while keeping speakers intact.
        target_split = max(proportions, key=lambda name: (targets[name] - assigned[name]) / targets[name])
        split_by_speaker[speaker_id] = target_split
        assigned[target_split] += size
    if set(split_by_speaker.values()) != set(proportions):
        raise DatasetError("speaker counts cannot populate all three splits; add speakers or adjust split policy")
    return split_by_speaker


def _count_audio_files(audio_root: Path) -> int:
    if not audio_root.is_dir():
        raise DatasetError(f"audio directory not found: {audio_root}")
    total = 0
    for path in audio_root.rglob("*.wav"):
        if path.is_file():
            total += 1
            if total % 50000 == 0:
                print(f"Found {total:,} WAV files on disk", flush=True)
    return total


def _write_chunks(rows: list[dict[str, object]], chunk_dir: Path, chunk_size: int) -> int:
    if chunk_size < 1:
        raise DatasetError("chunk size must be a positive integer")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for start in range(0, len(rows), chunk_size):
        chunk_path = chunk_dir / f"chunk-{count:06d}.jsonl"
        with chunk_path.open("w", encoding="utf-8") as handle:
            for row in rows[start:start + chunk_size]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        count += 1
    return count


def _emotion_audit(
    records: Sequence[Record], split_map: dict[str, str]
) -> tuple[dict[str, int], dict[str, int], dict[str, dict[str, int]]]:
    emotion_counts: Counter[str] = Counter()
    speakers_by_emotion: dict[str, set[str]] = defaultdict(set)
    split_counts: dict[str, Counter[str]] = {
        split: Counter() for split in ("train", "val", "test")
    }
    for record in records:
        label = record.emotion.strip().upper() or "<blank>"
        emotion_counts[label] += 1
        if label != "<blank>":
            speakers_by_emotion[label].add(record.speaker_id)
        split_counts[split_map[record.speaker_id]][label] += 1
    return (
        dict(sorted(emotion_counts.items())),
        {label: len(speakers) for label, speakers in sorted(speakers_by_emotion.items())},
        {
            split: dict(sorted(counts.items()))
            for split, counts in split_counts.items()
        },
    )


def prepare_manifests(
    index_path: Path,
    data_root: Path,
    output_dir: Path,
    seed: int = 42,
    chunk_size: int = 5000,
    conditioning_mode: str = "baseline",
) -> dict[str, object]:
    if chunk_size < 1:
        raise DatasetError("chunk size must be a positive integer")
    if conditioning_mode not in CONDITIONING_MODES:
        raise DatasetError(f"conditioning mode must be one of: {', '.join(CONDITIONING_MODES)}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise DatasetError(
            f"output directory is not empty; choose a new run directory to avoid mixing stale artifacts: {output_dir}"
        )
    report_path = output_dir / "data_audit.json"
    on_disk_count = _count_audio_files(data_root / "audio")
    records = read_index(index_path, data_root)
    split_map = _speaker_splits(records, seed)
    emotion_counts, emotion_speakers, split_emotion_counts = _emotion_audit(records, split_map)
    if conditioning_mode == "emotion":
        for record in records:
            label = record.emotion.strip().upper()
            if not label:
                raise DatasetError(f"emotion label is blank for sample {record.sample_id!r}")
            if label not in EMOTION_INSTRUCTIONS:
                raise DatasetError(
                    f"unsupported emotion label {record.emotion!r} for sample {record.sample_id!r}; "
                    f"expected one of: {', '.join(EMOTION_INSTRUCTIONS)}"
                )
        for split, counts in split_emotion_counts.items():
            missing = set(EMOTION_INSTRUCTIONS) - set(counts)
            if missing:
                raise DatasetError(
                    f"emotion labels missing from {split} split: {', '.join(sorted(missing))}; "
                    "keep speaker-disjoint splits and revise the split seed or data"
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    split_rows: dict[str, list[dict[str, object]]] = {name: [] for name in ("train", "val", "test")}
    for split in ("train", "val", "test"):
        destination = output_dir / f"{split}.jsonl"
        with destination.open("w", encoding="utf-8") as handle:
            for record in records:
                if split_map[record.speaker_id] != split:
                    continue
                row = {
                    "id": record.sample_id,
                    "audio_path": str(record.audio_path),
                    "text": record.text,
                    "language_id": "yo",
                    "speaker_id": record.speaker_id,
                    "duration_seconds": record.duration_seconds,
                    "emotion": record.emotion,
                }
                if conditioning_mode == "emotion":
                    row["instruct"] = EMOTION_INSTRUCTIONS[record.emotion.strip().upper()]
                split_rows[split].append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    chunk_counts = {
        split: _write_chunks(split_rows[split], output_dir / "chunks" / split, chunk_size)
        for split in ("train", "val")
    }

    indexed_audio = {record.audio_path for record in records}
    index_digest = hashlib.sha256()
    with index_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            index_digest.update(block)
    report: dict[str, object] = {
        "index_path": str(index_path.resolve()),
        "data_root": str(data_root.resolve()),
        "seed": seed,
        "index_sha256": index_digest.hexdigest(),
        "records": len(records),
        "speakers": len(split_map),
        "duration_hours_from_index": round(sum(r.duration_seconds for r in records) / 3600, 3),
        "wav_files_on_disk": on_disk_count,
        "indexed_audio_files": len(indexed_audio),
        "unindexed_wav_files": max(0, on_disk_count - len(indexed_audio)),
        "split_records": {
            split: sum(1 for record in records if split_map[record.speaker_id] == split)
            for split in ("train", "val", "test")
        },
        "split_speakers": {
            split: sum(1 for value in split_map.values() if value == split)
            for split in ("train", "val", "test")
        },
        "split_policy": "deterministic speaker-disjoint 90/5/5 by seed",
        "conditioning_mode": conditioning_mode,
        "emotion_counts": emotion_counts,
        "emotion_speakers": emotion_speakers,
        "split_emotion_counts": split_emotion_counts,
        "emotion_instruction_map": EMOTION_INSTRUCTIONS if conditioning_mode == "emotion" else {},
        "tokenization_chunk_size": chunk_size,
        "tokenization_chunks": chunk_counts,
        "training_uses_test_split": False,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Prepared {len(records)} indexed utterances from {len(split_map)} speakers. "
        f"WAV files on disk: {on_disk_count}. Unindexed WAVs: {report['unindexed_wav_files']}."
    )
    for split, count in report["split_records"].items():
        print(f"{split}: {count} utterances, {report['split_speakers'][split]} speakers")
    if conditioning_mode == "emotion":
        for label, count in emotion_counts.items():
            print(f"emotion {label}: {count:,} utterances, {emotion_speakers[label]} speakers")
    print(f"Manifests and audit report: {output_dir.resolve()}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="COMA directory containing audio/ and line_index_Yoruba.tsv")
    parser.add_argument("--index", type=Path, default=None,
                        help="TSV index path (default: DATA_ROOT/line_index_Yoruba.tsv)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory for JSONL manifests and audit report")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=5000,
                        help="Utterances per resumable tokenization chunk (default: 5000)")
    parser.add_argument("--conditioning-mode", choices=CONDITIONING_MODES, default="baseline",
                        help="baseline preserves current training inputs; emotion adds validated instruct labels")
    args = parser.parse_args(argv)
    try:
        prepare_manifests(args.index or args.data_root / "line_index_Yoruba.tsv",
                          args.data_root, args.output_dir, args.seed, args.chunk_size,
                          args.conditioning_mode)
    except (DatasetError, OSError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
