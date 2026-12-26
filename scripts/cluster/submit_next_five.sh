#!/usr/bin/env bash
# Submit one COMA job per new local model for the 5k/10k/15k yo_cot study.
# Run from the repository root. Default is a dry run.
# --smoke submits 1 item per difficulty per variant and cap.
# --submit submits all 500 per variant per cap. Save job IDs from sbatch.
set -euo pipefail
mode=${1:---dry-run}
[[ $# -le 1 && ( $mode == --dry-run || $mode == --smoke || $mode == --submit ) ]] || {
  echo 'Usage: bash scripts/cluster/submit_next_five.sh [--dry-run|--smoke|--submit]' >&2
  exit 2
}
launcher=scripts/cluster/eval_small_model.sbatch
[[ -f $launcher ]] || { echo 'Run from the repository root' >&2; exit 2; }
models=(nvidia/Nemotron-Cascade-14B-Thinking
  mistralai/Ministral-3-14B-Reasoning-2512 openai/gpt-oss-20b
  google/gemma-4-31B-it Qwen/Qwen3.8-27B)
tags=(nemotron-cascade-14b ministral3-14b-reasoning gpt-oss-20b gemma4-31b qwen3.8-27b)
limit=0
phase=full
if [[ $mode == --smoke ]]; then limit=1; phase=smoke; fi
if [[ $mode != --dry-run ]]; then
  command -v sbatch >/dev/null || { echo 'sbatch not found' >&2; exit 1; }
  [[ -x .venv/bin/python && -x .venv/bin/vllm ]] || {
    echo 'Missing .venv evaluation environment' >&2; exit 1;
  }
  mkdir -p logs
fi
for i in "${!models[@]}"; do
  model=${models[i]}
  tag=${tags[i]}-yocot-capstudy-v1-$phase
  echo "$model -> $tag (limit=$limit; caps=5000,10000,15000)"
  if [[ $mode != --dry-run ]]; then
    # Clear inherited thinking overrides so each model uses its own profile.
    unset THINKING_MODE THINKING_TOKEN_BUDGET LOCAL_API_MODE
    TOKEN_CAPS='5000 10000 15000' MODEL_CONTEXT=32768 \
      sbatch --parsable --export=ALL --job-name="yor-cap-${tags[i]}" \
      "$launcher" "$model" "$tag" "$limit" yo_cot
  fi
done
