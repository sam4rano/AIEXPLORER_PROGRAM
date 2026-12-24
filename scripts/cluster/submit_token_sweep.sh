#!/usr/bin/env bash
# Submit one COMA allocation per model. Each runs all completion caps in order.
# From the repository root: bash scripts/cluster/submit_token_sweep.sh [--submit]
# Without --submit, print the plan. Repeat the same jobs/tags to resume.
set -euo pipefail

mode=${1:---dry-run}
[[ $# -le 1 && ( $mode == --dry-run || $mode == --submit ) ]] || {
  echo 'Usage: bash scripts/cluster/submit_token_sweep.sh [--dry-run|--submit]' >&2; exit 2;
}
launcher=scripts/cluster/eval_small_model.sbatch
[[ -f $launcher ]] || { echo 'Run from the repository root' >&2; exit 2; }
if [[ $mode == --submit ]]; then
  command -v sbatch >/dev/null || { echo 'sbatch not found' >&2; exit 1; }
  [[ -x .venv/bin/python && -x .venv/bin/vllm ]] || { echo 'Missing COMA evaluation environment' >&2; exit 1; }
  mkdir -p logs
fi

models=(Qwen/Qwen3-4B Qwen/Qwen3-8B
  McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1
  Sunbird/Sunflower-Qwen3.5-9B McGill-NLP/AfriqueGemma-4B)
tags=(qwen3-4b qwen3-8b afriqueqwen3.5-9b sunflower-qwen3.5-9b afriquegemma-4b)
for i in "${!models[@]}"; do
  model=${models[i]}
  tag=${tags[i]}-yocot-capstudy-v1
  thinking=on
  api=chat
  if [[ $model == McGill-NLP/AfriqueGemma-4B ]]; then thinking=default; api=completion; fi
  printf '%s  %s  caps=5000,10000,15000 thinking=%s\n' "$model" "$tag" "$thinking"
  if [[ $mode == --submit ]]; then
    TOKEN_CAPS='5000 10000 15000' MODEL_CONTEXT=32768 \
      THINKING_MODE=$thinking THINKING_TOKEN_BUDGET=0 LOCAL_API_MODE=$api \
      sbatch --export=ALL --job-name="yor-cap-${tags[i]}" "$launcher" "$model" "$tag" 0 yo_cot
  fi
done
