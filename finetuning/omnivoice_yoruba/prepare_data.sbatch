#!/bin/bash
#SBATCH --job-name=ov-yo-prepare
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=23:30:00
#SBATCH --output=logs/ov-yo-prepare-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

SCRIPT_DIR=finetuning/omnivoice_yoruba
DATA_ROOT=${1:?Usage: sbatch prepare_data.sbatch DATA_ROOT OUTPUT_DIR [CHUNK_SIZE] [baseline|emotion]}
OUTPUT_DIR=${2:?Usage: sbatch prepare_data.sbatch DATA_ROOT OUTPUT_DIR [CHUNK_SIZE] [baseline|emotion]}
CHUNK_SIZE=${3:-5000}
CONDITIONING_MODE=${4:-baseline}
PYTHON=${PYTHON:-python3}

if [[ "$PYTHON" == */* ]]; then
  [[ -x "$PYTHON" ]] || { echo "ERROR: Python executable not found: $PYTHON" >&2; exit 2; }
else
  command -v "$PYTHON" >/dev/null 2>&1 || { echo "ERROR: Python executable not found on PATH: $PYTHON" >&2; exit 2; }
fi
"$PYTHON" --version
[[ -d "$DATA_ROOT/audio" ]] || { echo "ERROR: audio directory missing: $DATA_ROOT/audio" >&2; exit 2; }
[[ -f "$DATA_ROOT/line_index_Yoruba.tsv" ]] || {
  echo "ERROR: expected index missing: $DATA_ROOT/line_index_Yoruba.tsv" >&2
  exit 2
}
[[ "$CHUNK_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: chunk size must be a positive integer" >&2; exit 2; }
[[ "$CONDITIONING_MODE" == baseline || "$CONDITIONING_MODE" == emotion ]] || {
  echo "ERROR: conditioning mode must be baseline or emotion" >&2
  exit 2
}
[[ -e "$OUTPUT_DIR" && -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]] && {
  echo "ERROR: output directory is not empty: $OUTPUT_DIR" >&2
  exit 2
}

echo "Preparing OmniVoice Yorùbá manifests at $(date -Is)"
echo "Host: $(hostname), CPUs: ${SLURM_CPUS_PER_TASK:-unknown}, memory: ${SLURM_MEM_PER_NODE:-scheduler default}"
echo "Data root: $DATA_ROOT"
echo "Output directory: $OUTPUT_DIR"
echo "Conditioning mode: $CONDITIONING_MODE"
"$PYTHON" "$SCRIPT_DIR/prepare_data.py" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_DIR" \
  --chunk-size "$CHUNK_SIZE" \
  --conditioning-mode "$CONDITIONING_MODE"
echo "Manifest preparation finished at $(date -Is)"
