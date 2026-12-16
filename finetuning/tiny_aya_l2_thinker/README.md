# Tiny Aya Yorùbá DeepMath fine-tuning

This pipeline prepares `translation_deepmath.csv` for supervised fine-tuning
(SFT) of `CohereLabs/tiny-aya-l2-thinker`, trains a QLoRA adapter on an NVIDIA
GPU, and loads the adapter for a custom prompt. The previous full run was
**answer-only**. The revised trainer requires approved reasoning traces and
defaults to a deterministic 50% of the v2 training split and Yorùbá
thinking. It does not
overwrite the source CSV or upload model files.

## What the data teaches

The DeepMath CSV supplies translated questions and final answers. An expert
must verify the translation, solution and answer. Following the
[Tiny Aya template](https://huggingface.co/CohereLabs/tiny-aya-l2-thinker#chat-template-behavior),
the trainer puts the approved reasoning in `thinking` and one to three
approved visible steps plus the boxed target in `content`. Prompt and
padding tokens are masked. The evaluation prompt comes from the same
`scripts/math_protocol.py` module. Never infer good reasoning from a correct box.

`prepare_data.py` checks both PolyMath inputs for normalized exact overlap,
groups shared English or Yorùbá prompts before splitting, and excludes conflicting
labels. Paraphrases and translation errors still require human checks. In this
snapshot of 101,020 rows, 2 benchmark overlaps, 2 missing answers, 19 duplicate
rows and 4 conflicting rows were removed. A further 139 examples with different
math spans were quarantined for review. That flag can reflect formatting.
The retained splits contain 80,672 training, 10,179 validation and 10,003 test
items. All retained IDs stayed in the same split as v1. Preserve v1 for historical
work. The new trainer validates all three split hashes and disjointness, then
uses only train and validation for supervision and selection.

## Environment and gated model access

The Hub repository requires accepting its terms before the weights can be
downloaded. The model card identifies a 3.35B model, a 32K context, and a
CC-BY-NC license with Cohere Labs' acceptable-use policy. This is a
non-commercial research setup. Check the license before redistributing an
adapter or using it commercially.

Run training in a Linux environment with an NVIDIA CUDA GPU. QLoRA uses the
NF4 4-bit base weights, gradient checkpointing, and LoRA adapters over linear
layers. A Mac can prepare the data, but this training script intentionally
stops without CUDA; use a CUDA GPU server or notebook. GPU memory and runtime
depend on sequence lengths, batch settings, and the selected GPU.

```bash
python -m venv .venv-tiny-aya
source .venv-tiny-aya/bin/activate
python -m pip install -r finetuning/tiny_aya_l2_thinker/requirements.txt
hf auth login
```

First accept the model terms at
<https://huggingface.co/CohereLabs/tiny-aya-l2-thinker>, then authenticate in
the training environment. Do not put the Hugging Face token in a script or
commit it.

## Prepare and review

From the repository root:

```bash
python finetuning/tiny_aya_l2_thinker/prepare_data.py
```

Preparation requires a fresh output directory. If already prepared, reuse
`data/deepmath-v2/` and retain `manifest.json`, `quarantine.jsonl` and
`review_sample.csv` with the splits. These local files are ignored by Git.

## Create and review supervision before allocating a GPU

From the repository root, generate a pending queue once. Reuse an existing
queue instead of overwriting review work.

```bash
AYA=finetuning/tiny_aya_l2_thinker
python "$AYA/train_qlora.py" --review-queue "$AYA/data/deepmath-v2/review-steps-smoke.jsonl" \
  --max-train-samples 128 --max-eval-samples 32
# For the full default selection, omit both limits
python "$AYA/train_qlora.py" --review-queue "$AYA/data/deepmath-v2/review-steps-full.jsonl"
```

For each queue, save a separate reviewed copy. Keep the ID, source fields
and `example_sha256` unchanged. Fill `reasoning_yoruba` with the checked
solution trace and `steps_yoruba` with a list of one to three concise strings
for the reader. Omit the final box from the steps. The trainer appends it from
the verified target. Set `review_status` to `approved` only after review.
The English fields are `reasoning_english` and `steps_english`.
Fix an incorrect source in a new data version and regenerate its queue.
Do not include any test IDs. The full default queue needs 40,336 training
and 10,179 validation examples before length filtering. A complete reviewed
file can also supply the smoke subset. The smoke subset alone cannot supply
a full run. Neither queue generation nor schema validation confers approval.

## Smoke run, then full training

In `mixed` mode,
a stable hash of seed and ID chooses Yorùbá or English per example; the selected
trace must be present. Use `yoruba` or `english` for a single-language run.
The L2-Thinker template itself requests reasoning in the prompt language, so
Yorùbá reasoning is the primary configuration for Yorùbá questions. English
or mixed reasoning with this base model is an exploratory condition and must
be reported separately; its template instruction can conflict with the English
step instruction. The appended user instructions are the same as the
`yo_cot` and `yo_en_cot` conditions in `scripts/13_evaluate_zeroshot.py`.
The script selects exactly half of the training split by a stable hash before
applying optional smoke limits. Validation is not halved. Save the trace file
and `reasoning_run_config.json` with experiment results. The exact selected
training IDs are saved as `selected_train_ids.txt`.

Validate the reviewed copy on CPU first. This checks the data contract only.

```bash
AYA=finetuning/tiny_aya_l2_thinker
python "$AYA/train_qlora.py" --validate-only \
  --reasoning-jsonl "$AYA/data/deepmath-v2/approved-smoke.jsonl" \
  --max-train-samples 128 --max-eval-samples 32
```

For full validation, substitute `approved-full.jsonl` and omit both limits.
Then start with a small GPU run to check the template, retained IDs, loss,
memory and adapter export.

```bash
python finetuning/tiny_aya_l2_thinker/train_qlora.py \
  --reasoning-jsonl finetuning/tiny_aya_l2_thinker/data/deepmath-v2/approved-smoke.jsonl \
  --thinking-language yoruba --train-fraction 0.5 \
  --max-train-samples 128 \
  --max-eval-samples 32 \
  --eval-save-steps 2 \
  --output-dir finetuning/tiny_aya_l2_thinker/runs/reasoning-smoke
```

After the smoke run completes and its logs show a saved adapter, train on the
prepared split:

```bash
python finetuning/tiny_aya_l2_thinker/train_qlora.py \
  --reasoning-jsonl finetuning/tiny_aya_l2_thinker/data/deepmath-v2/approved-full.jsonl \
  --thinking-language yoruba --train-fraction 0.5 \
  --eval-save-steps 2500 \
  --output-dir finetuning/tiny_aya_l2_thinker/runs/tiny-aya-reasoning-yoruba-v2
```

The default is three epochs, 4,096 maximum sequence tokens, per-device batch size
1, gradient accumulation 16, learning rate `2e-4`, and 50% of training rows.
The script masks the system/user context and trains the reasoning trace,
thinking/response boundary, visible steps and boxed assistant answer. Rows that
exceed the token cap are skipped, counted, and listed by ID in a run-specific
`rejected_long_*.csv`. The adapter
and tokenizer are saved under the run's `adapter/` directory. The internal
test split is held back for final evaluation; validation loss during training
is not a substitute for scoring that test split or the separate 500-question
Yorùbá benchmark. If a run is interrupted, resume explicitly with
`--resume-from-checkpoint path/to/checkpoint-N`; the script refuses to silently
overwrite an output directory that already contains checkpoints.

Compare the recorded revision, package versions, data and template hashes
in `reasoning_run_config.json` before resuming. A resume needs the original
run settings and intact checkpoint files. Use a new directory for a changed
experiment. The trainer selects the lowest validation loss among saved
checkpoints, including a final evaluation even for short runs.

## Compare the frozen base and selected adapter

On one CUDA GPU, run a matched validation check after the smoke run.

```bash
AYA=finetuning/tiny_aya_l2_thinker
RUN="$AYA/runs/reasoning-smoke"
python "$AYA/evaluate_adapter.py" --run-dir "$RUN" \
  --output-dir "$RUN/validation-check" --split validation --limit 8
```

Use the full run directory and omit `--limit` for full validation. Freeze the
checkpoint, language and scoring rules before running `--split test` once
with a fresh output folder. Keep PolyMath separate from checkpoint tuning.
The evaluator reuses pinned NF4 weights with the adapter disabled and enabled,
matching prompts, per-ID seeds, temperature 0.1 and 5,000 generated tokens.
This Transformers run has no separate 3,000-token vLLM reasoning budget.
Save `settings.json`, `pairs.jsonl` and `summary.json`. Inspect completion
counts, truncations, missing boxes and the accuracy difference in percentage
points. Rerun the same command after interruption to resume complete pairs.
Use a separate output folder for a changed configuration. The prior answer-only
adapter lacks this v2 provenance.

## Run a later prompt

First check the original Tiny Aya L2-Thinker without an adapter. Its model card
describes thinking in the prompt language, including Yorùbá. This baseline
does not require any new reasoning traces or training:

```bash
python finetuning/tiny_aya_l2_thinker/run_prompt.py \
  --thinking-language yoruba \
  --prompt 'Yanjú ìdọ́gba $|y-6| + 2y = 9$ fún $y$.'
```

Replace the adapter path with the completed reasoning run's `adapter` directory:

```bash
python finetuning/tiny_aya_l2_thinker/run_prompt.py \
  --adapter finetuning/tiny_aya_l2_thinker/runs/tiny-aya-reasoning-yoruba-v2/adapter \
  --thinking-language yoruba \
  --prompt 'Yanjú ìdọ́gba $|y-6| + 2y = 9$ fún $y$.'
```

For a long prompt, save it as UTF-8 text and use `--prompt-file path/to/prompt.txt`.
The runner defaults to thinking mode, prints the trace and final answer, and
has a 5,000-token generation cap. Use `--thinking-language english` for English
reasoning on the same Yorùbá question, `--final-only` to hide the trace, or
`--no-thinking` for an answer-only comparison. The runner appends the matching
evaluation condition instruction to a bare question. Use `--prompt-is-complete`
when passing a prompt that already includes the instruction. Results are generated locally
and are not automatically added to the zero-shot evaluation workbook.
