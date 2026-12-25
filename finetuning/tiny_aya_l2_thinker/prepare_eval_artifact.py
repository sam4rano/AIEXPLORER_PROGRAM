#!/usr/bin/env python3
"""Pin the Tiny Aya base revision and fingerprint a finished full checkpoint.

Called under the launcher study lock. Prints revision and fingerprint as TSV.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

BASE = "CohereLabs/tiny-aya-l2-thinker"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("base", "full"))
    parser.add_argument("revision_file", type=Path)
    parser.add_argument("training_run", help="Training run directory, or - for a new base study")
    args = parser.parse_args()
    run = None if args.training_run == "-" else Path(args.training_run).resolve()
    config = json.loads((run / "full_training_config.json").read_text()) if run else None
    if config and config.get("model_id") != BASE:
        raise SystemExit("Training run uses a different base model")
    if args.role == "full" and not run:
        parser.error("full requires a completed training run directory")
    requested = config.get("revision") if config else os.environ.get("AYA_BASE_REVISION")
    pinned = args.revision_file.read_text().strip() if args.revision_file.exists() else None
    if requested and pinned and requested != pinned:
        raise SystemExit("Training and study base revisions differ. Use a new study tag with the training run.")
    revision = pinned or requested
    if not revision:
        from huggingface_hub import model_info
        revision = model_info(BASE).sha
    if not re.fullmatch(r"[a-f0-9]{40}", revision or ""):
        raise SystemExit("Expected a 40-character base revision")
    fingerprint = "base"
    if args.role == "full":
        state = json.loads((run / "trainer_state.json").read_text())
        if (not state.get("best_model_checkpoint") or not state.get("max_steps")
                or state.get("global_step", 0) < state["max_steps"]):
            raise SystemExit("Training has not finished and selected its best checkpoint")
        model = run / "model"
        if not (model / "config.json").is_file() or not (model / "tokenizer_config.json").is_file():
            raise SystemExit("Missing exported model or tokenizer")
        if not list(model.glob("*.safetensors")):
            raise SystemExit("Missing full model safetensors")
        digest = hashlib.sha256()
        for path in sorted(p for p in model.rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(model)).encode() + b"\0")
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            digest.update(b"\0")
        fingerprint = digest.hexdigest()
    if not pinned:
        args.revision_file.parent.mkdir(parents=True, exist_ok=True)
        with args.revision_file.open("x") as handle:
            handle.write(revision + "\n")
    print(revision, fingerprint, sep="\t")


if __name__ == "__main__":
    main()
