# COMA local model evaluation

The evaluator accepts `--model local:SERVED_MODEL_NAME` for an OpenAI-compatible
inference server. All six existing conditions and the four difficulty levels
use the same dataset, prompts and scoring as OpenRouter. Local results use
separate backend-prefixed filenames. No OpenRouter key is needed for local-only runs.
The runtime must support the exact checkpoint architecture, tokenizer and
reasoning parser. Do not substitute a different instruction/reasoning variant.

## Preflight the 20-model roster before wiring new checkpoints

The active checkpoint list is in `scripts/cluster/model_roster.json`. Run the
preflight inside the COMA GPU allocation after installing the evaluation
environment. It inspects GPU memory, installed vLLM/llama.cpp runtimes, model
architecture registrations, Hugging Face access and checkpoint file sizes. It
does not download weights or start model servers.

```bash
cd ~/AIEXPLORER_PROGRAM
source .venv/bin/activate
mkdir -p logs
set -o pipefail
python scripts/cluster/preflight_local_models.py --include-cloud 2>&1 | tee logs/local-model-preflight.log
```

The machine-readable report is saved to `logs/local-model-preflight.json`; the
console log is `logs/local-model-preflight.log`. A
`ready_for_pinned_server_smoke` result only means the metadata, runtime and
rough weight budget look suitable. It is not proof that the server starts or
that the model answers well. Run one pinned one-question smoke for that model;
only after its technical gate passes should it receive a model-specific
launcher profile. The hardware estimate reserves 30% of VRAM for runtime and
KV cache and also accounts for currently free VRAM; borderline candidates
remain marked for manual review. Exit code 0 means the report was completed
with GPU and repository metadata available; exit code 1 means a report was
written but GPU or repository checks need attention; exit code 2 means the
preflight could not initialize or save its report.

The launcher `scripts/cluster/eval_small_model.sbatch` serves Qwen3-4B,
Qwen3-8B, and `McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1`. The
AfriqueQwen3.5 profile uses vLLM's language-only mode, a 12,288-token context,
the Qwen3 reasoning parser, and BF16. The model card states that this checkpoint
has no vision weights and requires `--language-model-only`. The current COMA
vLLM installation must still pass the roster preflight and successfully start
the pinned server before it is considered runnable. Other vLLM architectures
and the MiniCPM GGUF checkpoint are not wired into this launcher. MiniCPM
requires a separate `llama.cpp` OpenAI-compatible server profile. Do not change
the model alias to another backend or silently swap checkpoint precision within
an existing run tag.

## Environment

Run on COMA, from the cloned project. Use Python 3.11 or 3.12, if available;
do not reuse the earlier Python 3.14 training environment for vLLM.

```bash
cd ~/AIEXPLORER_PROGRAM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install vllm openai python-dotenv huggingface_hub openpyxl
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
  --max-tokens 5000 --thinking-token-budget 3000 \
  --temperature 0.1 --concurrency 2 --sleep 0 \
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
  --max-tokens 5000 --thinking-token-budget 3000 \
  --temperature 0.1 --concurrency 4 --sleep 0 \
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
server and evaluate it in the same GPU allocation. This launcher is specific
to Qwen3; the evaluator and smoke checker below work with any registered model
or OpenAI-compatible local server. The active 20-model roster separates local
candidates from OpenRouter models; a larger checkpoint is not automatically
an API-only model if it passes the local preflight and server smoke. Active MoE
parameter counts are not model storage sizes.

From the cloned repository on COMA, after installing the environment above:

```bash
source .venv/bin/activate
python -m pip install -r scripts/cluster/requirements-eval.txt
mkdir -p logs
tmux new -s yor-eval
# Four questions per condition, three conditions; 3,000-token reasoning cap.
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-4B qwen3-4b-local-smoke 1
squeue -u "$USER"
```

For a separate diagnostic run with Qwen3 thinking disabled, use a fresh tag and
set both controls together:

```bash
THINKING_MODE=off THINKING_TOKEN_BUDGET=0 sbatch scripts/cluster/eval_small_model.sbatch \
  Qwen/Qwen3-4B qwen3-4b-local-no-think-smoke 1
```

Treat thinking-on and thinking-off as separate model settings in every report.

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

# Smoke-check the AfriqueQwen3.5 African-language instruction model:
sbatch scripts/cluster/eval_small_model.sbatch \
  McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1 \
  afriqueqwen3.5-9b-yocot-smoke 1 yo_cot
```

Inspect `logs/yor-small-eval-JOBID.out` and the run-specific server log. Batch
jobs survive SSH disconnection without tmux; tmux is useful for monitoring.
Re-submit identical arguments to resume a run after its allocation ends.
The launcher pins the checkpoint revision, saves the serving environment,
uses BF16, enables thinking and separates parsed reasoning from final text.
The 5,000 output-token budget covers generated reasoning plus the final answer.
For local Qwen3, the launcher caps reasoning at 3,000 tokens so it can continue
to the answer within the same completion. For OpenRouter, pass
`--reasoning-token-budget 3000`; the evaluator checks live model metadata and
uses the advertised direct or effort-mapped control. Models without advertised
reasoning controls receive no separate reasoning cap. This does not guarantee correctness. Count
length finishes and missing boxes; the smoke job runs a technical gate that
requires complete, paired, boxed, untruncated, error-free outputs. That gate
does not grade answer quality. Review Yorùbá language compliance and math
validity before starting a full run. vLLM documents the per-request control as
[`thinking_token_budget`](https://docs.vllm.ai/en/stable/features/reasoning_outputs/#thinking-budget-control).

For larger models, run the existing OpenRouter backend from `.venv`:

```bash
python scripts/13_evaluate_zeroshot.py \
  --model ministral-3-14b-reasoning --variant both --condition yo_base --limit 1 \
  --max-tokens 5000 --reasoning-token-budget 3000 \
  --temperature 0.1 --concurrency 4 --run-tag larger-openrouter-5k-smoke
python scripts/cluster/check_eval_smoke.py larger-openrouter-5k-smoke 1 \
  --max-tokens 5000 yo_base
```

The shared smoke checker reads any model's JSONL outputs. It verifies coverage,
paired IDs and labels, boxed answers, truncation and request errors; it does not
score language compliance or mathematical reasoning.

Set OPENROUTER_API_KEY in the project's ignored .env file. No key is needed for
local runs. `--reasoning-effort none` sends no explicit reasoning-effort control
on OpenRouter; provider defaults may differ from local thinking mode, so retain
that distinction in comparisons. This launcher does not add provider pinning.

## tmux and the 5,000-token budget

Start all interactive work in `tmux new -s yor-eval` (or reattach with
`tmux attach -t yor-eval`). Submit jobs and follow logs from that session.
Detach with Ctrl-B then D. Slurm owns the batch process, so it also survives
a terminal disconnect independently of tmux. The launcher requests a maximum
of 5,000 generated tokens per response, including thinking and final answer.
Changing the launcher does not change jobs already submitted: cancel the old
job and resubmit with a fresh tag containing `5k` to avoid mixing budgets.

## Paired numeral evaluation and shareable reports

The batch launcher now uses `--variant both` automatically. Each condition runs
500 word-version questions and the same 500 mixed-version questions (1,000
responses per condition). A smoke with limit 1 runs 8 responses per condition,
24 across the three default conditions. Single variants are `--variant words`
and `--variant mixed`. The default for direct evaluator calls remains words
for compatibility with previous commands.

Both sources must be present: `translated/yor_all_eval_v1.csv` (the cleaned
word version) and `translated/yor_all_new.csv` (original `question_yor`).
The source has 501 rows; the evaluator selects only the prepared benchmark's
500 IDs and checks paired answers, ID uniqueness and per-level counts. The
mixed version already includes some Yorùbá number words; it is not digits-only.

Install report support inside `.venv` before running:

```bash
python -m pip install -r scripts/cluster/requirements-eval.txt
```

Each variant/condition directory gets `evaluation.xlsx`, `Summary.csv`,
`By_level.csv`, `Predictions.csv`, `Notes.csv`, plus raw JSONL and summary JSON.
The workbook freezes headers, enables filters and wraps text. CSV files retain
full responses; Excel's 32,767-character cell limit can clip long text, so raw
JSONL remains the audit source. Formula-like text is escaped on export.

A comparison workbook and CSV tables are saved to
`translated/eval_zeroshot_v1/paired_reports/RUN_TAG/CONDITION/` after both finish.
They show paired answers, correctness, errors and counts of questions where
only one variant succeeds. New mixed-version outputs use a combined hash of
both input files. Original word-version paths remain compatible.

Use a fresh tag for the paired 5k run. Re-running identical settings resumes;
changing temperature, token cap, prompt version, artifact identity or thinking
mode requires a new tag. Malformed JSONL is rejected before append. Independent
processes must not write the same run/model/condition concurrently.

For example, from tmux on COMA:

```bash
mkdir -p logs
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-4B paired-qwen3-4b-5k-smoke 1
# After inspecting smoke outputs, all 500 pairs, yo_base only:
sbatch scripts/cluster/eval_small_model.sbatch Qwen/Qwen3-4B paired-qwen3-4b-5k-full 0 yo_base
```

For larger models use the same pairing option with OpenRouter:

```bash
python scripts/13_evaluate_zeroshot.py --model ministral-3-14b-reasoning \
  --variant both --condition yo_base --max-tokens 5000 --temperature 0.1 \
  --concurrency 4 --run-tag paired-ministral-5k
```
