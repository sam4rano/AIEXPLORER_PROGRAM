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

Then submit a bounded smoke. It still updates every model parameter, but uses
128 train rows and 32 validation rows to confirm loading, the loss path,
checkpoint writing and inference:

```bash
mkdir -p logs
sbatch finetuning/tiny_aya_l2_thinker/train_full.sbatch \
  tiny-aya-full-smoke --max-train-samples 128 --max-eval-samples 32 \
  --eval-save-steps 2 --num-train-epochs 1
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
