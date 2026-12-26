#!/bin/bash
#SBATCH --job-name=yor-small-eval
#SBATCH --partition=compute
#SBATCH --gres=gpu:nvidia:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
MODEL_ID=${1:-Qwen/Qwen3-4B}
RUN_TAG=${2:?Usage: sbatch script MODEL_ID RUN_TAG [LIMIT_PER_LEVEL] [CONDITION ...]}
LIMIT=${3:-1}
THINKING_MODE=${THINKING_MODE:-}
THINKING_TOKEN_BUDGET=${THINKING_TOKEN_BUDGET:-}
LOCAL_API_MODE=${LOCAL_API_MODE:-}
# Set TOKEN_CAPS to a space separated list to run a completion cap study.
CAP_STUDY=${TOKEN_CAPS:+yes}
read -r -a CAPS <<< "${TOKEN_CAPS:-5000}"
declare -A SEEN_CAPS=()
for cap in "${CAPS[@]}"; do
  [[ "$cap" =~ ^[1-9][0-9]{0,4}$ ]] && (( cap <= 32768 )) || { echo 'Invalid completion cap' >&2; exit 1; }
  [[ -z "${SEEN_CAPS[$cap]:-}" ]] || { echo 'Duplicate completion cap' >&2; exit 1; }
  SEEN_CAPS[$cap]=1
done
if (( $# >= 3 )); then shift 3; else set --; fi
CONDITIONS=("$@")
if (( ${#CONDITIONS[@]} == 0 )); then CONDITIONS=(yo_base yo_cot yo_en_cot); fi
case "$MODEL_ID" in
  Qwen/Qwen3-4B|Qwen/Qwen3-8B)
    SERVING_ARGS=(--max-model-len 16384 --reasoning-parser qwen3)
    PROFILE_THINKING=on
    PROFILE_THINKING_BUDGET=3000
    PROFILE_API_MODE=chat
    PRECISION_LABEL=BF16
    ;;
  McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1)
    # This Qwen3.5 checkpoint has no vision weights. Its model card requires
    # the language-only path and documents a 12,288-token context.
    SERVING_ARGS=(--language-model-only --max-model-len 12288 --reasoning-parser qwen3)
    PROFILE_THINKING=on
    PROFILE_THINKING_BUDGET=3000
    PROFILE_API_MODE=chat
    PRECISION_LABEL=BF16
    ;;
  Sunbird/Sunflower-Qwen3.5-9B)
    # The model card lists Yorùbá support and recommends disabling thinking.
    SERVING_ARGS=(--max-model-len 8192 --quantization fp8 --reasoning-parser qwen3)
    PROFILE_THINKING=off
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=chat
    PRECISION_LABEL=FP8
    ;;
  McGill-NLP/AfriqueGemma-4B)
    # Base checkpoint: use raw text completions as in the model card's quickstart.
    SERVING_ARGS=(--max-model-len 8192)
    PROFILE_THINKING=default
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=completion
    PRECISION_LABEL=BF16
    ;;
  nvidia/Nemotron-Cascade-14B-Thinking)
    # Its chat template adds the required /think suffix when enabled.
    SERVING_ARGS=(--max-model-len 32768 --reasoning-parser qwen3)
    PROFILE_THINKING=on
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=chat
    PRECISION_LABEL=BF16
    ;;
  mistralai/Ministral-3-14B-Reasoning-2512)
    SERVING_ARGS=(--max-model-len 32768 --tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral)
    PROFILE_THINKING=default
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=chat
    PRECISION_LABEL=BF16
    ;;
  openai/gpt-oss-20b)
    # The checkpoint supplies its native MXFP4 weights and Harmony template.
    SERVING_ARGS=(--max-model-len 32768 --reasoning-parser openai_gptoss)
    PROFILE_THINKING=default
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=chat
    PRECISION_LABEL=MXFP4
    ;;
  google/gemma-4-31B-it)
    SERVING_ARGS=(--max-model-len 32768 --reasoning-parser gemma4)
    PROFILE_THINKING=on
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=chat
    PRECISION_LABEL=BF16
    ;;
  Qwen/Qwen3.8-27B)
    SERVING_ARGS=(--max-model-len 32768 --language-model-only --reasoning-parser qwen3)
    PROFILE_THINKING=on
    PROFILE_THINKING_BUDGET=0
    PROFILE_API_MODE=chat
    PRECISION_LABEL=BF16
    ;;
  *) echo "Unsupported local model: $MODEL_ID; see scripts/cluster/submit_next_five.sh" >&2; exit 1 ;;
esac
if [[ -n ${MODEL_CONTEXT:-} ]]; then
  [[ "$MODEL_CONTEXT" =~ ^[1-9][0-9]{3,5}$ ]] || { echo 'Invalid MODEL_CONTEXT' >&2; exit 1; }
  # Replace the profile context while retaining its other serving arguments.
  adjusted=()
  for ((i=0; i<${#SERVING_ARGS[@]}; i++)); do
    if [[ ${SERVING_ARGS[i]} == --max-model-len ]]; then ((i+=1)); continue; fi
    adjusted+=("${SERVING_ARGS[i]}")
  done
  SERVING_ARGS=("${adjusted[@]}" --max-model-len "$MODEL_CONTEXT")
fi
THINKING_MODE=${THINKING_MODE:-$PROFILE_THINKING}
THINKING_TOKEN_BUDGET=${THINKING_TOKEN_BUDGET:-$PROFILE_THINKING_BUDGET}
LOCAL_API_MODE=${LOCAL_API_MODE:-$PROFILE_API_MODE}
[[ "$RUN_TAG" =~ ^[A-Za-z0-9._-]+$ && "$RUN_TAG" != "." && "$RUN_TAG" != ".." ]] || { echo 'Invalid run tag'; exit 1; }
[[ "$LIMIT" =~ ^(0|[1-9][0-9]{0,2})$ ]] || { echo 'Limit must be >=0'; exit 1; }
(( LIMIT == 0 || LIMIT <= 125 )) || { echo 'Limit per difficulty must be 0 or at most 125'; exit 1; }
case "$THINKING_MODE" in on|off|default) ;; *) echo 'THINKING_MODE must be on, off, or default'; exit 1;; esac
case "$LOCAL_API_MODE" in chat|completion) ;; *) echo 'LOCAL_API_MODE must be chat or completion'; exit 1;; esac
[[ "$THINKING_TOKEN_BUDGET" =~ ^(0|[1-9][0-9]{0,4})$ ]] || { echo 'Invalid thinking budget'; exit 1; }
for cap in "${CAPS[@]}"; do
  (( THINKING_TOKEN_BUDGET < cap )) || { echo 'Thinking budget must be below every completion cap' >&2; exit 1; }
  if [[ -n ${MODEL_CONTEXT:-} ]]; then
    (( cap < MODEL_CONTEXT )) || { echo 'Completion cap must be below model context' >&2; exit 1; }
  fi
done
if [[ "$THINKING_MODE" == off ]]; then THINKING_TOKEN_BUDGET=0; fi
if [[ "$LOCAL_API_MODE" == completion && ( "$THINKING_MODE" != default || "$THINKING_TOKEN_BUDGET" != 0 ) ]]; then
  echo 'Raw completion mode does not support chat-template thinking controls' >&2
  exit 1
fi
for condition in "${CONDITIONS[@]}"; do
  case "$condition" in yo_base|yo_cot|yo_en_cot|yo_backtranslated|en_base|en_cot) ;;
    *) echo "Unknown condition: $condition"; exit 1;; esac
done
mkdir -p logs
# Avoid other users' vLLM lock files on shared nodes.
export TMPDIR
TMPDIR=$(mktemp -d "/tmp/yor-eval-${SLURM_JOB_ID}.XXXXXXXX")
exec 9>"logs/${RUN_TAG}.lock"
flock -n 9 || { echo "Another job is using run tag $RUN_TAG" >&2; exit 1; }
nvidia-smi
# Reuse the pinned revision if the same run is resumed after an allocation ends.
REV_FILE="logs/${RUN_TAG}-revision.txt"
if [[ ! -s "$REV_FILE" ]]; then
  .venv/bin/python -c 'import sys; from huggingface_hub import model_info; print(model_info(sys.argv[1]).sha)' "$MODEL_ID" > "$REV_FILE"
fi
MODEL_REV=$(cat "$REV_FILE")
[[ "$MODEL_REV" =~ ^[a-f0-9]{40}$ ]] || { echo "Invalid pinned checkpoint revision"; exit 1; }
echo "Model $MODEL_ID@$MODEL_REV $PRECISION_LABEL, api_mode=$LOCAL_API_MODE, thinking=$THINKING_MODE, job=$SLURM_JOB_ID"
git rev-parse HEAD
.venv/bin/python -m pip freeze > "logs/${RUN_TAG}-environment-${SLURM_JOB_ID}.txt"
PORT=$(.venv/bin/python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
.venv/bin/vllm serve "$MODEL_ID" --revision "$MODEL_REV" \
  --served-model-name "${MODEL_ID##*/}" --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --gpu-memory-utilization 0.85 "${SERVING_ARGS[@]}" \
  > "logs/${RUN_TAG}-server-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
echo "Server log: logs/${RUN_TAG}-server-${SLURM_JOB_ID}.log"
cleanup() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  rmdir "$TMPDIR" 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for ((attempt=0; attempt<180; attempt++)); do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo 'Model server exited; inspect server log'; exit 1; }
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null; then ready=1; break; fi
  sleep 10
done
(( ready == 1 )) || { echo 'Model startup timed out'; exit 1; }
LIMIT_ARGS=()
if (( LIMIT > 0 )); then LIMIT_ARGS=(--limit "$LIMIT"); fi
for MAX_TOKENS in "${CAPS[@]}"; do
  EVAL_TAG=$RUN_TAG
  if [[ -n $CAP_STUDY ]]; then EVAL_TAG="${RUN_TAG}-t${MAX_TOKENS}"; fi
  echo "Evaluating $EVAL_TAG with max_tokens=$MAX_TOKENS thinking=$THINKING_MODE thinking_budget=$THINKING_TOKEN_BUDGET"
for condition in "${CONDITIONS[@]}"; do
  VARIANT=both
  case "$condition" in en_base|en_cot|yo_backtranslated) VARIANT=words ;; esac
  .venv/bin/python scripts/13_evaluate_zeroshot.py \
    --model "local:${MODEL_ID##*/}" --local-base-url "http://127.0.0.1:$PORT/v1" \
    --local-artifact "$MODEL_ID@$MODEL_REV $PRECISION_LABEL" --local-thinking "$THINKING_MODE" \
    --local-api-mode "$LOCAL_API_MODE" \
    --variant "$VARIANT" --condition "$condition" --run-tag "$EVAL_TAG" \
    --temperature 0.1 --max-tokens "$MAX_TOKENS" --thinking-token-budget "$THINKING_TOKEN_BUDGET" \
    --concurrency 4 --sleep 0 \
    "${LIMIT_ARGS[@]}"
done
if (( LIMIT > 0 )); then
  .venv/bin/python scripts/cluster/check_eval_smoke.py \
    "$EVAL_TAG" "$LIMIT" --max-tokens "$MAX_TOKENS" "${CONDITIONS[@]}"
fi
done
if [[ ${TOKEN_CAPS:-} == '5000 10000 15000' && ${#CONDITIONS[@]} == 1 && ${CONDITIONS[0]} == yo_cot && $LIMIT == 0 ]]; then
  .venv/bin/python scripts/cluster/summarize_token_sweep.py "$RUN_TAG"
fi
