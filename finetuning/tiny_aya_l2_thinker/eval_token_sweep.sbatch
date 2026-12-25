#!/bin/bash
# Evaluate the base or exported full Tiny Aya checkpoint on the paired benchmark.
# Usage from repo root: sbatch this_file base|full STUDY_TAG TRAIN_RUN_DIR|- [LIMIT]
# LIMIT is questions per difficulty, with 0 selecting all 500 per variant.
#SBATCH --job-name=tiny-aya-cap
#SBATCH --partition=compute
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/tiny-aya-cap-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
ROLE=${1:?Provide base or full}
STUDY=${2:?Provide a study tag}
TRAIN_RUN=${3:--}
LIMIT=${4:-0}
[[ $ROLE == base || $ROLE == full ]] || { echo 'Role must be base or full' >&2; exit 2; }
[[ $STUDY =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo 'Invalid study tag' >&2; exit 2; }
[[ $LIMIT =~ ^(0|[1-9][0-9]{0,2})$ ]] && (( LIMIT <= 125 )) || { echo 'Invalid limit' >&2; exit 2; }
[[ -x .venv/bin/python && -x .venv/bin/vllm ]] || { echo 'Missing .venv evaluation environment' >&2; exit 1; }
mkdir -p logs
AYA=finetuning/tiny_aya_l2_thinker
TAG=$STUDY-$ROLE
BASE=CohereLabs/tiny-aya-l2-thinker
exec 9>"logs/$TAG.lock"
flock -n 9 || { echo 'Another job is using this study and role' >&2; exit 1; }
exec 8>"logs/$STUDY-revision.lock"
flock 8
artifact_info=$(.venv/bin/python "$AYA/prepare_eval_artifact.py" "$ROLE" \
  "logs/$STUDY-base-revision.txt" "$TRAIN_RUN")
IFS=$'\t' read -r REV FINGERPRINT <<< "$artifact_info"
exec 8>&-
[[ $REV =~ ^[a-f0-9]{40}$ ]] || { echo 'Invalid revision' >&2; exit 1; }
if [[ $ROLE == base ]]; then
  MODEL=$BASE
  SERVE_REV=(--revision "$REV")
  ARTIFACT="$BASE@$REV BF16"
else
  MODEL=$(cd "$TRAIN_RUN/model" && pwd -P)
  SERVE_REV=()
  ARTIFACT="$BASE@$REV full-sha256:$FINGERPRINT BF16"
fi
echo "Study=$STUDY role=$ROLE revision=$REV fingerprint=$FINGERPRINT limit=$LIMIT job=$SLURM_JOB_ID"
git rev-parse HEAD
.venv/bin/python -m pip freeze > "logs/$TAG-environment-$SLURM_JOB_ID.txt"
export TMPDIR
TMPDIR=$(mktemp -d "/tmp/tiny-aya-eval-${SLURM_JOB_ID}.XXXXXXXX")
PORT=$(.venv/bin/python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
.venv/bin/vllm serve "$MODEL" "${SERVE_REV[@]}" --served-model-name Tiny-Aya-L2-Thinker \
  --host 127.0.0.1 --port "$PORT" --dtype bfloat16 --max-model-len 32768 \
  --gpu-memory-utilization 0.85 > "logs/$TAG-server-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  rmdir "$TMPDIR" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for ((attempt=0; attempt<180; attempt++)); do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo 'Model server exited; inspect server log' >&2; exit 1; }
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then ready=1; break; fi
  sleep 10
done
(( ready == 1 )) || { echo 'Model startup timed out' >&2; exit 1; }
LIMIT_ARGS=()
if (( LIMIT > 0 )); then LIMIT_ARGS=(--limit "$LIMIT"); fi
for cap in 5000 10000 15000; do
  echo "Evaluating $TAG-t$cap"
  .venv/bin/python scripts/13_evaluate_zeroshot.py \
    --model local:Tiny-Aya-L2-Thinker --local-base-url "http://127.0.0.1:$PORT/v1" \
    --local-artifact "$ARTIFACT" --local-api-mode tiny-aya-chat --local-thinking on \
    --variant both --condition yo_cot --run-tag "$TAG-t$cap" \
    --temperature 0.1 --max-tokens "$cap" --concurrency 4 --sleep 0 "${LIMIT_ARGS[@]}"
  if (( LIMIT > 0 )); then
    .venv/bin/python scripts/cluster/check_eval_smoke.py "$TAG-t$cap" "$LIMIT" \
      --max-tokens "$cap" yo_cot
  fi
done
expected=500
if (( LIMIT > 0 )); then expected=$((4 * LIMIT)); fi
.venv/bin/python scripts/cluster/summarize_token_sweep.py "$TAG" --expected "$expected"
