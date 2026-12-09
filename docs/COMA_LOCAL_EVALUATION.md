# COMA local model evaluation

The evaluator accepts `--model local:SERVED_MODEL_NAME` for an OpenAI-compatible
inference server. All six existing conditions and the four difficulty levels
use the same dataset, prompts and scoring as OpenRouter. Local results use
separate backend-prefixed filenames. No OpenRouter key is needed for local-only runs.
The runtime must support the exact checkpoint architecture, tokenizer and
reasoning parser. Do not substitute a different instruction/reasoning variant.

## Environment

Run on COMA, from the cloned project. Use Python 3.11 or 3.12, if available;
do not reuse the earlier Python 3.14 training environment for vLLM.

```bash
cd ~/AIEXPLORER_PROGRAM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install vllm openai python-dotenv huggingface_hub
mkdir -p logs
python -m pip freeze > logs/eval-environment.txt
```

Use an available Python 3.11/3.12 binary if `python3.12` is not installed.
One `.venv` serves both the model server and evaluator.

Authenticate with `hf auth login` if the selected checkpoint is gated/private.
Use your approved cluster storage for HF_HOME if model caches exceed your home
quota. Preserve dataset hashes and copy `translated/yor_all_eval_v1.csv` from
the project; local PolyMath evaluation does not require the DeepMath training CSV.

## Allocate a GPU inside tmux

On the login node:

```bash
tmux new -s yor-eval
salloc -p compute --gres gpu:nvidia:1 -c 8 --mem 64G -t 12:00:00
hostname
nvidia-smi
cd ~/AIEXPLORER_PROGRAM
```

COMA documents that salloc opens a shell on the allocated node. Run the server
and evaluator in that shell. The compute partition uses H100/H200 nodes; inspect
`nvidia-smi` rather than assuming A10G hardware. Jobs have a 24-hour maximum;
tmux preserves terminal sessions, not expired Slurm allocations.

## First serve a small model

This Qwen3-4B example checks the pipeline; it does not replace the eight-model
research selection. Resolve an immutable revision before starting:

```bash
source .venv/bin/activate
MODEL_REV=$(python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen3-4B").sha)')
printf '%s\n' "$MODEL_REV" > logs/qwen3-4b-revision.txt
vllm serve Qwen/Qwen3-4B --revision "$MODEL_REV" \
  --served-model-name qwen3-4b-local \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3 > logs/qwen3-4b-server.log 2>&1 &
SERVER_PID=$!
```

Check startup with `tail -n 40 logs/qwen3-4b-server.log` and:

```bash
curl --fail http://127.0.0.1:8000/v1/models
```

Wait for startup to finish; do not start evaluation if this fails. Do not expose
the unauthenticated endpoint on 0.0.0.0. Completion limits must leave room for
the prompt within the server context length. Adjust the parser for other model
families using their runtime documentation; qwen3 is not a universal parser.

## Smoke evaluation then full run

Use the same environment while the server runs in the background:

```bash
source .venv/bin/activate
python scripts/13_evaluate_zeroshot.py \
  --model local:qwen3-4b-local --condition yo_cot --limit 1 \
  --local-artifact "Qwen/Qwen3-4B@$MODEL_REV BF16" --local-thinking on \
  --max-tokens 4096 --temperature 0.1 --concurrency 2 --sleep 0 \
  --run-tag local-qwen3-4b-bf16-thinking-smoke
```

`--limit 1` selects one question per difficulty, four questions total. Inspect
responses, separated reasoning, token counts and finish reasons before scaling.
`--reasoning-effort none` means no effort parameter is sent; it does not disable
thinking. Local thinking is controlled separately with `--local-thinking`.

For all 500 questions in one condition, omit `--limit`:

```bash
set -o pipefail
python scripts/13_evaluate_zeroshot.py \
  --model local:qwen3-4b-local --condition yo_cot \
  --local-artifact "Qwen/Qwen3-4B@$MODEL_REV BF16" --local-thinking on \
  --max-tokens 4096 --temperature 0.1 --concurrency 4 --sleep 0 \
  --run-tag local-qwen3-4b-bf16-thinking-500 \
  2>&1 | tee logs/local-qwen3-4b-yo-cot.log
```

Repeat with `yo_base`, `yo_en_cot`, or another intended condition. Conditions
are separate directories; do not confuse four difficulty levels with prompt
conditions. Keep the same generation cap and thinking policy when comparing
conditions; a base prompt need not disable the model's native thinking.

Detach with Ctrl-B then D. Reconnect with `tmux attach -t yor-eval`. On completion,
`kill "$SERVER_PID"` stops the server and `exit` releases the GPU allocation.
On resubmission start the same checkpoint server and rerun the same evaluation
command/tag to resume completed responses. Do not change the checkpoint,
quantization or generation settings within a run tag.

## Results and model selection

Outputs are under:
`translated/eval_zeroshot_v1/yor_num_words_v1/<hash>/<run-tag>/<condition>/`.
JSONL records retain prompts, final responses, reasoning, correctness, usage,
finish reason, latency, artifact identity and thinking settings. The existing
summary reports accuracy per difficulty, DW-ACC, errors and missing boxes.
This change does not add an XLSX exporter or a bulk Tiny Aya adapter backend.
A model-specific local server is still needed for the original/adapter comparison.

Choose additional models after checking GPU VRAM, checkpoint size, quantization
and runtime support. One H100/H200 can handle more than the previously discussed
24 GB A10G, but a 235B checkpoint may still require two GPUs or quantization.
Record local precision because it can differ from API-hosted variants.

References: https://docs.coma-cluster.de/running-jobs/ ;
https://recipes.vllm.ai/Qwen/Qwen3-4B ;
https://docs.vllm.ai/en/stable/cli/serve/

## Recommended small-local / large-OpenRouter workflow

Use `scripts/cluster/eval_small_model.sbatch` to start a Qwen3-4B or Qwen3-8B
server and evaluate it in the same GPU allocation. These are explicit small
baseline additions; the eight previously selected models are mostly larger
than 8B total parameters. Keep those larger models on OpenRouter as planned.
Active MoE parameter counts are not model storage sizes.

From the cloned repository on COMA, after installing the environment above:

```bash
source .venv/bin/activate
python -m pip install -r scripts/cluster/requirements-eval.txt
mkdir -p logs
tmux new -s yor-eval
# Four questions per condition, three conditions; default is thinking enabled.
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-4B qwen3-4b-local-smoke 1
squeue -u "$USER"
```

The third argument is questions per difficulty; **0 means all 500**, while 1
means four questions total per condition. Defaults are yo_base, yo_cot and
yo_en_cot. Optional condition arguments override those defaults:

```bash
# Full base-prompt evaluation only:
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-4B qwen3-4b-local-full 0 yo_base
# Same model, all three default conditions (1,500 responses):
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-4B qwen3-4b-local-full 0
# Smoke-check the 8B model before its full run:
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-8B qwen3-8b-local-smoke 1
```

Inspect `logs/yor-small-eval-JOBID.out` and the run-specific server log. Batch
jobs survive SSH disconnection without tmux; tmux is useful for monitoring.
Re-submit identical arguments to resume a run after its allocation ends.
The launcher pins the checkpoint revision, saves the serving environment,
uses BF16, enables thinking and separates parsed reasoning from final text.
The 4,096 output-token budget covers generated reasoning plus the final answer;
it can still truncate hard problems. Count length finishes and missing answers.

For larger models, run the existing OpenRouter backend from `.venv`:

```bash
python scripts/13_evaluate_zeroshot.py \
  --model ministral-3-14b-reasoning --condition yo_base \
  --max-tokens 4096 --temperature 0.1 --concurrency 4 \
  --run-tag larger-openrouter-4k
```

Set OPENROUTER_API_KEY in the project's ignored .env file. No key is needed for
local runs. `--reasoning-effort none` sends no explicit reasoning-effort control
on OpenRouter; provider defaults may differ from local thinking mode, so retain
that distinction in comparisons. This launcher does not add provider pinning.
