# Tiny Aya Yorùbá DeepMath fine-tuning

This pipeline prepares `translation_deepmath.csv` for supervised fine-tuning
(SFT) of `CohereLabs/tiny-aya-l2-thinker`, trains a QLoRA adapter on an NVIDIA
GPU, and loads the adapter for a custom prompt. It does not overwrite the source
CSV or upload model files.

## What the data teaches

Each example uses the Yorùbá `transcription_yoruba` as the user prompt and the
provided `final_answer` as the assistant target, wrapped in `\boxed{...}` when
it is not already boxed. The source has answer labels but no reasoning traces,
so this SFT run teaches Yorùbá math question/answer behavior and answer format;
it cannot directly teach Yorùbá chain-of-thought. The base model is a reasoning
model, and the prompt runner can enable its thinking mode, but that is not the
same as training on reviewed reasoning steps.

`prepare_data.py` requires the evaluation CSV and its English/Yorùbá question
columns; it fails closed if the leakage-exclusion file is missing or malformed.
It excludes exact prompt matches against the current `translated/yor_all_new.csv`
evaluation set. It collapses duplicate supervision pairs, excludes identical
Yorùbá prompts with conflicting labels, normalizes prompts and labels to NFC,
and groups matching English or Yorùbá prompts before assigning deterministic
80/10/10 train/validation/test splits. It writes a manifest with source hashes
and a 100-row sample at `data/deepmath-v1/review_sample.csv`. Inspect the
sample for translation, math meaning, and answer alignment before a full run.
The 4,532 prose-number flags in the translation audit are mechanical flags,
not verified errors; this pipeline does not treat them as automatic exclusions.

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

Read `finetuning/tiny_aya_l2_thinker/data/deepmath-v1/manifest.json` and review
`review_sample.csv` before training. The train, validation, and test JSONL files
are generated locally and ignored by Git. Keep the manifest with the experiment
results so the source snapshot and exclusions remain traceable.

## Smoke run, then full training

Start with a small run to confirm gated model access, tokenizer/chat-template
compatibility, GPU memory, and adapter saving:

```bash
python finetuning/tiny_aya_l2_thinker/train_qlora.py \
  --max-train-samples 128 \
  --max-eval-samples 32 \
  --eval-save-steps 2 \
  --output-dir finetuning/tiny_aya_l2_thinker/runs/smoke
```

After the smoke run completes and its logs show a saved adapter, train on the
prepared split:

```bash
python finetuning/tiny_aya_l2_thinker/train_qlora.py \
  --output-dir finetuning/tiny_aya_l2_thinker/runs/tiny-aya-yor-sft-v1
```

The default is three epochs, 4,096 maximum sequence tokens, per-device batch size
1, gradient accumulation 16, and learning rate `2e-4`. The script masks user
system/user context from the loss and trains the response marker and boxed
assistant answer. Rows that
exceed the token cap are skipped, counted, and listed by ID in a run-specific
`rejected_long_*.csv`. The adapter
and tokenizer are saved under the run's `adapter/` directory. The internal
test split is held back for final evaluation; validation loss during training
is not a substitute for scoring that test split or the separate 500-question
Yorùbá benchmark. If a run is interrupted, resume explicitly with
`--resume-from-checkpoint path/to/checkpoint-N`; the script refuses to silently
overwrite an output directory that already contains checkpoints.

Three epochs means three passes over the training split. Watch validation loss
and benchmark performance for overfitting; the selected checkpoint is the one
with the best validation loss, while the test set remains untouched during
training.

## Run a later prompt

Replace the adapter path with the completed run's `adapter` directory:

```bash
python finetuning/tiny_aya_l2_thinker/run_prompt.py \
  --adapter finetuning/tiny_aya_l2_thinker/runs/tiny-aya-yor-sft-v1/adapter \
  --prompt 'Fi ìdáhùn ikẹhin sí ìṣòro yìí sínú $\\boxed{}$: ...'
```

For a long prompt, save it as UTF-8 text and use `--prompt-file path/to/prompt.txt`.
The runner defaults to no-think mode and a 1,024-token generation cap. Add
`--thinking` if your prompt is testing the model's reasoning mode. Results are
generated locally and are not automatically added to the zero-shot evaluation
workbook.
