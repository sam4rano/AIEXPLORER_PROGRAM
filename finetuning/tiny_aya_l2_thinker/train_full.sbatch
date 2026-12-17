#!/bin/bash
#SBATCH --job-name=tiny-aya-full
#SBATCH --partition=compute
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/tiny-aya-full-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

AYA=finetuning/tiny_aya_l2_thinker
RUN_TAG=${1:?Usage: sbatch train_full.sbatch RUN_TAG [training args...]}
shift
[[ "$RUN_TAG" =~ ^[A-Za-z0-9._-]+$ && "$RUN_TAG" != "." && "$RUN_TAG" != ".." ]] || {
  echo 'Invalid run tag' >&2
  exit 1
}
[[ -x .venv-tiny-aya/bin/python ]] || {
  echo 'Create .venv-tiny-aya and install finetuning/tiny_aya_l2_thinker/requirements-full.txt first.' >&2
  exit 1
}

mkdir -p logs
RUN_DIR="$AYA/runs/$RUN_TAG"
ARGS=(--data-dir "$AYA/data/deepmath-v1" --output-dir "$RUN_DIR")
if [[ -d "$RUN_DIR" ]]; then
  checkpoint=$(find "$RUN_DIR" -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V | tail -n 1)
  if [[ -n "$checkpoint" && ! -d "$RUN_DIR/model" ]]; then
    ARGS+=(--resume-from-checkpoint "$checkpoint")
  elif [[ -n "$(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Run directory is not resumable or already finished: $RUN_DIR" >&2
    exit 1
  fi
fi

echo "Full-parameter Tiny Aya training, run=$RUN_TAG, job=$SLURM_JOB_ID"
nvidia-smi
.venv-tiny-aya/bin/python -m pip freeze > "logs/tiny-aya-full-environment-${SLURM_JOB_ID}.txt"
.venv-tiny-aya/bin/python "$AYA/train_full.py" "${ARGS[@]}" "$@"
