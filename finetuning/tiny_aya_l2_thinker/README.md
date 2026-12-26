# Tiny Aya full-parameter fine-tuning

`train_full.py` updates **all parameters** of `CohereLabs/tiny-aya-l2-thinker`
using ordinary BF16/FP16 training, AdamW and gradient checkpointing. It does
not use QLoRA, LoRA, PEFT, 4-bit weights or bitsandbytes. The older
`train_qlora.py` and adapter artifacts are retained as separate historical
experiments.

## Frozen initial split

The run uses the original split in `data/deepmath-v1/` without regenerating or
reshuffling it:

| Split | Rows | Use |
|---|---:|---|
| Train | 80,780 | Full training set |
| Validation | 10,190 | Validation loss and checkpoint selection |
| Test | 10,025 | Held out until final evaluation |

The v1 JSONL contains Yorùbá prompts and boxed final answers; it has no
reasoning traces. This experiment trains on those original answers and does not
claim to supervise chain-of-thought. The loader checks the source and benchmark
exclusion hashes, split counts, unique IDs, and normalized Yorùbá prompt overlap
before loading a model. Test rows are never passed to the trainer.

## Access and environment

The model repository requires accepted access terms and Hugging Face
authentication. Its license is CC-BY-NC-4.0, with Cohere Labs' acceptable-use
policy. This is a non-commercial research setup. [Model card](https://huggingface.co/CohereLabs/tiny-aya-l2-thinker).

On COMA, use a dedicated environment rather than the vLLM inference
environment:

```bash
python -m venv .venv-tiny-aya
.venv-tiny-aya/bin/python -m pip install -r \
  finetuning/tiny_aya_l2_thinker/requirements-full.txt
hf auth login
```

Full fine-tuning needs one CUDA GPU, GPU memory for BF16 weights, gradients,
optimizer states and activations, plus enough project storage for full
checkpoints. COMA's H200 memory should accommodate this 3.35B model, but the
GPU smoke must confirm peak use and throughput before the full run.

## Validate data and run a GPU smoke

Check the frozen split on CPU first:

```bash
.venv-tiny-aya/bin/python finetuning/tiny_aya_l2_thinker/train_full.py \
  --validate-data-only
```

Before allocating a GPU, check the actual chat template and answer masks on
the same rows as the smoke. This loads the tokenizer from Hugging Face and
uses CPU only. Use the same pinned revision for validation and training.

```bash
AYA_REV=$(.venv-tiny-aya/bin/python -c 'from huggingface_hub import model_info; print(model_info("CohereLabs/tiny-aya-l2-thinker").sha)')
.venv-tiny-aya/bin/python finetuning/tiny_aya_l2_thinker/train_full.py \
  --validate-tokenization-only --revision "$AYA_REV" \
  --max-train-samples 128 --max-eval-samples 32
```

Remove the two sample limits to check every training and validation row.
This checks the same generation boundary, prompt masking and sequence lengths
used by training. The original failure at `deepmath_000000` came from an
empty thinking field being omitted by the chat template. The trainer now
uses a whitespace-only thinking field and checks the rendered boundary.
The GPU smoke still needs to verify loss, optimizer and checkpoint loading.

Then submit a bounded smoke. It still updates every model parameter, but uses
128 train rows and 32 validation rows to confirm loading, the loss path,
checkpoint writing and inference:

```bash
mkdir -p logs
sbatch finetuning/tiny_aya_l2_thinker/train_full.sbatch \
  tiny-aya-full-smoke --max-train-samples 128 --max-eval-samples 32 \
  --eval-save-steps 2 --num-train-epochs 1 --revision "$AYA_REV"
```

Inspect `logs/tiny-aya-full-JOBID.out`. Confirm the trainable/total parameter
counts match, loss and validation metrics are finite, and the saved
`runs/tiny-aya-full-smoke/model` loads for a prompt check. Smoke outputs are
separate from the full run.

## Submit the full run

The default run uses all 80,780 train rows and all 10,190 validation rows for
three epochs, a maximum sequence length of 4,096, BF16 when supported (FP16
otherwise), batch size 1, gradient accumulation 16 and learning rate `2e-5`.
The trainer refuses to silently discard any overlength row. If a row exceeds
the length limit, inspect the report and choose an appropriate limit before
starting a fresh run.

```bash
mkdir -p logs
sbatch finetuning/tiny_aya_l2_thinker/train_full.sbatch \
  tiny-aya-full-yoruba-v1
```

The Slurm wrapper requests one GPU, 8 CPUs, 64 GB host RAM and 24 hours. If the
allocation ends, resubmit with the same run tag to resume its newest intact
checkpoint. Each allocation writes its own Slurm log and environment record.
Keep the run config, initial split manifest, checkpoint and logs together.

The output `model/` is a complete fine-tuned model and tokenizer, not an
adapter. Validation selects the checkpoint; the 10,025-row test split remains
untouched during training. After selecting the checkpoint, evaluate it once on
that held-out test split and compare with the base model using matched prompts,
decoding settings and answer scoring. `run_prompt.py` can load a full checkpoint
with `--base-model path/to/run/model` and `--no-4bit`.

## Compare the base and full model at 5k, 10k and 15k tokens

The evaluation uses the same `yo_cot` benchmark, both variants, temperature
0.1 and thinking enabled. Each cap includes thinking and final answer tokens.
The launcher serves the exported model with vLLM and extracts text inside
Tiny Aya's response markers for scoring. Raw generated text is saved in JSONL.
The original training targets contain answers only, so inspect reasoning length
and language alongside accuracy. The 10,025-row DeepMath test split is a
separate evaluation from this PolyMath benchmark.

On COMA, start in the repository root on the study branch. The commands use
the existing `.venv` vLLM evaluation environment and gated Hugging Face access.
Check the environment and identify the actual training directory first.

```bash
git status --short --branch
mkdir -p logs
find finetuning/tiny_aya_l2_thinker/runs -name full_training_config.json -print
.venv/bin/python -c 'import openai, openpyxl, huggingface_hub; print("Evaluation dependencies available")'
.venv/bin/vllm --version
```

Set `AYA_RUN` to the actual training run directory, the parent of
`full_training_config.json`. If training has started, use that directory for
both evaluations. It pins the original model revision to the training revision.

```bash
AYA_RUN=finetuning/tiny_aya_l2_thinker/runs/tiny-aya-full-yoruba-v1
```

First submit a small check for the base model. The last argument selects one
question per difficulty, per variant, at each cap.

```bash
sbatch finetuning/tiny_aya_l2_thinker/eval_token_sweep.sbatch \
  base tiny-aya-cap-smoke-v1 "$AYA_RUN" 1
squeue -u "$USER"
```

Inspect `logs/tiny-aya-cap-JOBID.out` using the submitted job ID. Inspect the
summary under `translated/eval_zeroshot_v1/paired_reports/tiny-aya-cap-smoke-v1-base/`.
The JSONL files contain `response`, `reasoning` and `raw_response`. Confirm
the server retained Tiny Aya's markers and that answers appear in `response`.
If all responses lack markers, inspect the server log and raw output before
launching the full evaluation. Missing answers and truncations are also model
outcomes and are retained in the reports.

To check whether the base evaluation has completed, inspect its summary:

```bash
find translated/eval_zeroshot_v1/paired_reports \
  -path '*tiny-aya*-base/token_sweep_summary.csv' -print -exec cat {} \;
squeue -u "$USER" --name=tiny-aya-cap
ls -lt logs/tiny-aya-cap-*.out
```

A complete base sweep has six rows, with 500 predictions and zero request
errors per row. If no summary exists, inspect the matching log for progress
or errors. A base run can proceed before training. Submit it with the same
revision used for training and a fresh study tag:

```bash
AYA_BASE_REVISION="$AYA_REV" sbatch --export=ALL \
  finetuning/tiny_aya_l2_thinker/eval_token_sweep.sbatch \
  base tiny-aya-capstudy-v1 - 0
```

If the base study was already submitted, inspect its revision file and reuse
that revision for training. Avoid a duplicate active submission.

After training finishes and its log says `Saved full model and tokenizer`,
submit the full checkpoint evaluation using the same study tag. You can
also smoke check it first with role `full`, study `tiny-aya-cap-smoke-v1`
and limit `1`.

```bash
sbatch finetuning/tiny_aya_l2_thinker/eval_token_sweep.sbatch \
  full tiny-aya-capstudy-v1 "$AYA_RUN" 0
squeue -u "$USER"
```

Each job runs the three caps in sequence. It writes separate reports and
resumes saved responses if the 12-hour allocation ends. Resubmit the same
command with the same study tag to resume. The full checkpoint is fingerprinted
and changes to the saved model or tokenizer invalidate a resume.

When both jobs finish, generate the paired comparison.

```bash
.venv/bin/python finetuning/tiny_aya_l2_thinker/compare_token_sweep.py tiny-aya-capstudy-v1
cat translated/eval_zeroshot_v1/paired_reports/tiny-aya-capstudy-v1-before-after/comparison.csv
```

For the small check, use `tiny-aya-cap-smoke-v1 --expected 4` with the
comparison script after both smoke jobs finish. The comparison checks paired
IDs, prompts, settings and base revision. It also writes `paired_predictions.csv`
with per-question changes. Report accuracy, DW-ACC, truncation and missing
answers for each variant and cap. Review language and mathematical validity
from the saved responses.

If no training run exists yet, use `-` in place of `"$AYA_RUN"` for the base
job. It pins the Hub revision in `logs/<study>-base-revision.txt`. Start full
training with `--revision "$(cat logs/tiny-aya-capstudy-v1-base-revision.txt)"`
to ensure it uses that same revision. Use the actual training directory for
the later `full` evaluation.
