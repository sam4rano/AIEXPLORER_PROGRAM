#!/bin/bash
#SBATCH --job-name=ov-yo-train
#SBATCH --partition=compute
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:30:00
#SBATCH --output=logs/ov-yo-train-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

SCRIPT_DIR=finetuning/omnivoice_yoruba
RUN_TAG=${1:?Usage: sbatch train.sbatch RUN_TAG}
[[ "$RUN_TAG" =~ ^[A-Za-z0-9._-]+$ && "$RUN_TAG" != . && "$RUN_TAG" != .. ]] || {
  echo "ERROR: RUN_TAG may contain only letters, digits, dot, underscore, and hyphen" >&2
  exit 2
}

OMNIVOICE_DIR=${OMNIVOICE_DIR:?Set OMNIVOICE_DIR to the pinned OmniVoice checkout}
DATA_CONFIG=${DATA_CONFIG:?Set DATA_CONFIG to the generated data_config.json}
PERSISTENT_ROOT=${PERSISTENT_ROOT:-$HOME/nobackup}
PYTHON=${PYTHON:-python3}
TRAIN_CONFIG=${TRAIN_CONFIG:-$SCRIPT_DIR/config/train_config_finetune_sdpa.json}

if [[ "$PYTHON" == */* ]]; then
  [[ -x "$PYTHON" ]] || { echo "ERROR: Python executable not found: $PYTHON" >&2; exit 2; }
else
  command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python executable not found on PATH: $PYTHON" >&2; exit 2; }
fi
"$PYTHON" --version
[[ -d "$OMNIVOICE_DIR/.git" ]] || { echo "ERROR: OmniVoice checkout not found: $OMNIVOICE_DIR" >&2; exit 2; }
[[ -f "$DATA_CONFIG" ]] || { echo "ERROR: data config not found: $DATA_CONFIG" >&2; exit 2; }
[[ -f "$TRAIN_CONFIG" ]] || { echo "ERROR: training config not found: $TRAIN_CONFIG" >&2; exit 2; }
[[ -d "$PERSISTENT_ROOT" ]] || {
  echo "ERROR: persistent storage directory does not exist: $PERSISTENT_ROOT" >&2
  echo "Set PERSISTENT_ROOT to the existing COMA nobackup mount." >&2
  exit 2
}
STORAGE_MOUNT=$(findmnt -n -o TARGET --target "$PERSISTENT_ROOT") || {
  echo "ERROR: cannot determine filesystem mount for $PERSISTENT_ROOT" >&2; exit 2;
}
[[ "$STORAGE_MOUNT" == */storage/nobackup ]] || {
  echo "ERROR: $PERSISTENT_ROOT resolves to mount $STORAGE_MOUNT, expected COMA /storage/nobackup" >&2
  exit 2
}

RUN_DIR="$PERSISTENT_ROOT/omnivoice_yoruba/runs/$RUN_TAG"
mkdir -p "$RUN_DIR"
echo "OmniVoice Yorùbá fine-tuning: run=$RUN_TAG, job=$SLURM_JOB_ID, started=$(date -Is)"
echo "Persistent mount: $STORAGE_MOUNT"
echo "Run directory: $RUN_DIR"
df -h "$PERSISTENT_ROOT"
nvidia-smi
"$PYTHON" -m pip freeze > "$RUN_DIR/environment-${SLURM_JOB_ID}.txt"
git -C "$OMNIVOICE_DIR" rev-parse HEAD > "$RUN_DIR/omnivoice-commit-${SLURM_JOB_ID}.txt"
"$PYTHON" "$SCRIPT_DIR/run_training.py" \
  --omnivoice-dir "$OMNIVOICE_DIR" \
  --run-dir "$RUN_DIR" \
  --train-config "$TRAIN_CONFIG" \
  --data-config "$DATA_CONFIG"
echo "Training process finished at $(date -Is)"
