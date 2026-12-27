#!/usr/bin/env bash
# Submit matched zero-shot and two few-shot pilots on COMA.
# From the repo root: bash scripts/cluster/submit_few_shot_pilot.sh [--dry-run|--submit]
set -euo pipefail
mode=${1:---dry-run}
[[ $# -le 1 && ( $mode == --dry-run || $mode == --submit ) ]] || {
  echo 'Usage: submit_few_shot_pilot.sh [--dry-run|--submit]' >&2; exit 2;
}
launcher=scripts/cluster/eval_small_model.sbatch
examples=scripts/cluster/few_shot_examples_v1.json
run_id=${RUN_ID:-fewshot-pilot-v1}
limit=${LIMIT_PER_LEVEL:-5}
[[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && $limit =~ ^([1-9]|[1-9][0-9]|1[01][0-9]|12[0-5])$ ]] || {
  echo 'Invalid RUN_ID or LIMIT_PER_LEVEL (1–125)' >&2; exit 2;
}
[[ -f $launcher && -f $examples ]] || { echo 'Run from repository root' >&2; exit 1; }
if [[ $mode == --submit ]]; then
  command -v sbatch >/dev/null && [[ -x .venv/bin/python && -x .venv/bin/vllm ]] || {
    echo 'COMA sbatch and .venv with vLLM are required' >&2; exit 1;
  }
  mkdir -p logs
fi
models=(Qwen/Qwen3-8B McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1)
names=(qwen3-8b afriqueqwen3.5-9b)
for i in "${!models[@]}"; do
  for condition in zero yoruba english; do
    tag=${names[i]}-${run_id}-${condition}
    file= language=
    if [[ $condition != zero ]]; then file=$examples; language=$condition; fi
    printf '%s  %s  examples=%s  limit_per_level=%s\n' "${models[i]}" "$tag" "${language:-none}" "$limit"
    if [[ $mode == --submit ]]; then
      TOKEN_CAPS= MODEL_CONTEXT= THINKING_MODE=on THINKING_TOKEN_BUDGET=0 LOCAL_API_MODE=chat \
        FEW_SHOT_FILE=$file FEW_SHOT_LANGUAGE=$language \
        sbatch --export=ALL --job-name="yor-fs-${names[i]}-${condition}" \
        "$launcher" "${models[i]}" "$tag" "$limit" yo_cot
    fi
  done
done
