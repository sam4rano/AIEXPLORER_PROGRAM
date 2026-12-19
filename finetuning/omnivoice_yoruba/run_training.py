#!/usr/bin/env python3
"""Launch OmniVoice fine-tuning and resume from the newest complete checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence


class TrainingConfigError(ValueError):
    """Raised when a run cannot safely start or resume."""


CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
REQUIRED_CHECKPOINT_FILES = ("optimizer.bin", "scheduler.bin", "random_states_0.pkl")


def _checkpoint_step(path: Path) -> int | None:
    match = CHECKPOINT_RE.fullmatch(path.name)
    return int(match.group(1)) if match else None


def _is_complete_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_model = any((path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))
    has_runtime_state = all((path / name).is_file() for name in REQUIRED_CHECKPOINT_FILES)
    return has_model and has_runtime_state


def snapshot_run_inputs(template_path: Path, data_config_path: Path, run_dir: Path) -> None:
    """Keep immutable source configs with a run and reject changed resume inputs."""
    for source, name, label in (
        (template_path, "source_train_config.json", "training config"),
        (data_config_path, "source_data_config.json", "data config"),
    ):
        if not source.is_file():
            raise TrainingConfigError(f"{label} not found: {source}")
        destination = run_dir / name
        content = source.read_bytes()
        if destination.exists():
            if destination.read_bytes() != content:
                raise TrainingConfigError(f"{label} changed for existing run: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        print(f"Saved {label} snapshot: {destination}", flush=True)


def prepare_runtime_config(template_path: Path, run_dir: Path) -> Path:
    if not template_path.is_file():
        raise TrainingConfigError(f"training config not found: {template_path}")
    try:
        config = json.loads(template_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrainingConfigError(f"invalid training config JSON: {template_path}") from exc
    total_steps = config.get("steps")
    if type(total_steps) is not int or total_steps < 1:
        raise TrainingConfigError("training config must set positive integer 'steps'")
    save_steps = config.get("save_steps")
    if type(save_steps) is not int or save_steps < 1:
        raise TrainingConfigError("save_steps must be a positive integer")

    checkpoints = [path for path in run_dir.iterdir() if _checkpoint_step(path) is not None] if run_dir.exists() else []
    complete = [path for path in checkpoints if _is_complete_checkpoint(path)]
    incomplete = [path for path in checkpoints if not _is_complete_checkpoint(path)]
    if checkpoints and not complete:
        raise TrainingConfigError(
            f"run has checkpoint directories but no complete checkpoint to resume: {run_dir}"
        )
    latest = max(complete, key=lambda path: _checkpoint_step(path) or -1, default=None)
    if latest is not None:
        latest_step = _checkpoint_step(latest)
        newer_incomplete = [
            path for path in incomplete
            if (_checkpoint_step(path) or -1) > (latest_step or -1)
        ]
        if newer_incomplete:
            archive_root = run_dir / "incomplete-checkpoints"
            archive_root.mkdir(exist_ok=True)
            for path in newer_incomplete:
                archived = archive_root / path.name
                if archived.exists():
                    raise TrainingConfigError(
                        f"incomplete checkpoint archive already exists; inspect manually: {archived}"
                    )
                os.replace(path, archived)
                print(f"Archived incomplete checkpoint {path.name} → {archived}", flush=True)
        if latest_step is not None and latest_step >= total_steps:
            raise TrainingConfigError(
                f"run already reached configured steps ({latest_step} >= {total_steps})"
            )
        config["resume_from_checkpoint"] = str(latest.resolve())
        print(f"Resuming from complete checkpoint {latest.name}", flush=True)
    else:
        config["resume_from_checkpoint"] = None
        print("Starting a new training run", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = run_dir / "active_train_config.json"
    runtime_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return runtime_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omnivoice-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    args = parser.parse_args(argv)

    train_entry = args.omnivoice_dir / "omnivoice" / "cli" / "train.py"
    if not train_entry.is_file():
        print(f"ERROR: OmniVoice checkout is incomplete: {train_entry} not found", file=sys.stderr)
        return 2
    if not args.data_config.is_file():
        print(f"ERROR: data config not found: {args.data_config}", file=sys.stderr)
        return 2
    accelerate = shutil.which("accelerate")
    if not accelerate:
        print("ERROR: accelerate is not installed in the active environment", file=sys.stderr)
        return 2
    try:
        snapshot_run_inputs(args.train_config, args.data_config, args.run_dir)
        runtime_config = prepare_runtime_config(args.train_config, args.run_dir)
    except (TrainingConfigError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2

    command = [
        accelerate, "launch", "--num_processes", "1", "-m", "omnivoice.cli.train",
        "--train_config", str(runtime_config), "--data_config", str(args.data_config.resolve()),
        "--output_dir", str(args.run_dir.resolve()),
    ]
    print("Launching OmniVoice with one Slurm-allocated GPU", flush=True)
    result = subprocess.run(command, cwd=args.omnivoice_dir, check=False)
    if result.returncode == 0:
        print("OmniVoice training process completed successfully", flush=True)
    else:
        print(f"ERROR: OmniVoice exited with status {result.returncode}", file=sys.stderr, flush=True)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
