#!/bin/bash
#SBATCH --job-name=ov-yo-tokenize
#SBATCH --partition=compute
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:30:00
#SBATCH --output=logs/ov-yo-tokenize-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

SCRIPT_DIR=finetuning/omnivoice_yoruba
SPLIT=${1:?Usage: sbatch --array=0-N%1 tokenize_chunk.sbatch train|val}
PREPARED_DIR=${PREPARED_DIR:?Set PREPARED_DIR to the prepared dataset directory}
TOKEN_ROOT=${TOKEN_ROOT:?Set TOKEN_ROOT to a persistent token output directory}
OMNIVOICE_DIR=${OMNIVOICE_DIR:?Set OMNIVOICE_DIR to the pinned OmniVoice checkout}
PYTHON=${PYTHON:-python3}
TOKENIZER_PATH=${TOKENIZER_PATH:-eustlb/higgs-audio-v2-tokenizer}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}

if [[ "$PYTHON" == */* ]]; then
  [[ -x "$PYTHON" ]] || { echo "ERROR: Python executable not found: $PYTHON" >&2; exit 2; }
else
  command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python executable not found on PATH: $PYTHON" >&2; exit 2; }
fi
"$PYTHON" --version
[[ "$SPLIT" == train || "$SPLIT" == val ]] || { echo "ERROR: split must be train or val" >&2; exit 2; }
[[ "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]+$ ]] || {
  echo "ERROR: submit this as a Slurm array job so SLURM_ARRAY_TASK_ID is set" >&2
  exit 2
}
[[ -f "$PREPARED_DIR/chunks/$SPLIT/chunk-$(printf '%06d' "$SLURM_ARRAY_TASK_ID").jsonl" ]] || {
  echo "ERROR: chunk does not exist for split=$SPLIT id=$SLURM_ARRAY_TASK_ID" >&2
  exit 2
}
[[ -f "$OMNIVOICE_DIR/omnivoice/scripts/extract_audio_tokens.py" ]] || {
  echo "ERROR: OmniVoice tokenization script missing under $OMNIVOICE_DIR" >&2
  exit 2
}

ATTEMPT_ID="job-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
echo "Tokenizing $SPLIT chunk $SLURM_ARRAY_TASK_ID at $(date -Is), job=$SLURM_JOB_ID"
echo "GPU: ${CUDA_VISIBLE_DEVICES:-scheduler assigned}; token output: $TOKEN_ROOT"
"$PYTHON" "$SCRIPT_DIR/tokenize_chunk.py" \
  --prepared-dir "$PREPARED_DIR" \
  --token-root "$TOKEN_ROOT" \
  --omnivoice-dir "$OMNIVOICE_DIR" \
  --split "$SPLIT" \
  --chunk-id "$SLURM_ARRAY_TASK_ID" \
  --attempt-id "$ATTEMPT_ID" \
  --tokenizer-path "$TOKENIZER_PATH" \
  --workers-per-gpu "$WORKERS_PER_GPU"
echo "Tokenization finished at $(date -Is)"
