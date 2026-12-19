# OmniVoice Yorùbá fine-tuning on COMA

This folder prepares the Wazobia Yorùbá audio index, creates speaker-disjoint
train/validation/test manifests, tokenizes train and validation audio into
OmniVoice WebDataset shards, and launches resumable one-GPU fine-tuning jobs.
All generated data, token shards, Slurm logs, and checkpoints belong on COMA's
shared `/storage/nobackup/$USER` filesystem. The repository contains scripts
and configuration only.

The training settings are a conservative starting point adapted from the
OmniVoice SDPA fine-tuning example and the earlier Yorùbá notebook. They are
not a measured throughput or GPU-memory guarantee. Run the bounded smoke
described below before launching the full 5,000-step run.

## 1. Put the code on COMA and prepare the environment

Run the batch commands from the repository root on a COMA login node. Create
the `logs/` directory before submitting jobs because Slurm opens each output
file before the script starts.

```bash
mkdir -p logs
python3 -m venv .venv-omnivoice-yoruba
.venv-omnivoice-yoruba/bin/python -m pip install --upgrade pip
git clone https://github.com/k2-fsa/OmniVoice.git "$HOME/OmniVoice"
.venv-omnivoice-yoruba/bin/python -m pip install -e "$HOME/OmniVoice"
git -C "$HOME/OmniVoice" rev-parse HEAD
```

Record the printed OmniVoice commit in the experiment notes. Use the same
checkout and Python environment for tokenization and training. The current
COMA documentation determines the available partition, GPU type, job time
limit, and resource syntax. These wrappers follow the `compute` partition and
one-GPU directive already used by this repository. Check `sinfo` and COMA's
current batch-job page before submitting if those settings have changed.

Check the current data mount and free space:

```bash
df -h "$HOME/nobackup"
findmnt -T "$HOME/nobackup"
```

The scripts refuse to write model checkpoints unless the training run path is
on a filesystem whose mount target ends in `/storage/nobackup`. The discovered
Wazobia input data is under the home directory, while prepared manifests,
token shards, and checkpoints should go under `nobackup`. The scripts read
input data in place and write generated artifacts to the supplied output
paths. The current input layout is:

```text
$HOME/yor_tts_data/Yoruba/
```

Set `DATA_ROOT` to the actual location if yours differs. The current TSV uses
`speakerId`, `transcript`, `filename`, and `duration_seconds`. Each filename is
resolved beneath `DATA_ROOT`, so paths that escape the dataset root are
rejected.

## 2. Prepare and audit the dataset

Choose a new run-specific output directory. The script audits every indexed
audio path, reports missing rows together, counts WAV files on disk, normalizes
transcripts to Unicode NFC, and writes the exact index SHA-256 and split counts
to `data_audit.json`. It makes deterministic speaker-disjoint 90/5/5
train/validation/test splits. Test audio is not tokenized or used for training.

```bash
DATA_ROOT="$HOME/yor_tts_data/Yoruba"
PREPARED_DIR="$HOME/nobackup/omnivoice_yoruba/prepared/yoruba-v1"
export PYTHON="$PWD/.venv-omnivoice-yoruba/bin/python"
sbatch finetuning/omnivoice_yoruba/prepare_data.sbatch \
  "$DATA_ROOT" "$PREPARED_DIR" 5000
```

Track the job with `squeue --me` and inspect the path printed as the Slurm log.
Preparation prints row and WAV scan progress every 25,000 to 50,000 files.
Do not continue unless the job exits successfully, `data_audit.json` exists,
and `unindexed_wav_files` plus the split counts make sense for this dataset.
Any missing indexed audio causes preparation to fail with example filenames.

`prepare_data.py` is safe to rerun only into an empty output directory. Use a
new versioned directory if the input index or split seed changes. It does not
overwrite an earlier manifest set.

## 3. Tokenize train and validation in restartable chunks

By default the preparer divides each split into 5,000-row chunks. Read the
actual counts from `data_audit.json` and submit one array per split. `%1` keeps
the array to one active GPU task, so tokenization does not create a burst of
competing GPU jobs. A killed or failed task leaves its partial attempt without
a `SUCCESS` marker; resubmit that array range to retry the chunk. A completed
chunk is validated against its input row count and reused on resubmission.

```bash
export PREPARED_DIR="$HOME/nobackup/omnivoice_yoruba/prepared/yoruba-v1"
export TOKEN_ROOT="$HOME/nobackup/omnivoice_yoruba/tokens/yoruba-v1"
export OMNIVOICE_DIR="$HOME/OmniVoice"
export PYTHON="$PWD/.venv-omnivoice-yoruba/bin/python"
mkdir -p logs
```

For example, if the audit reports 55 train chunks and 4 validation chunks:

```bash
sbatch --export=ALL --array=0-54%1 \
  finetuning/omnivoice_yoruba/tokenize_chunk.sbatch train
sbatch --export=ALL --array=0-3%1 \
  finetuning/omnivoice_yoruba/tokenize_chunk.sbatch val
```

Wait for both arrays to finish. Each successful attempt has a `SUCCESS` marker,
`data.lst`, shard archives, metadata, and an `invocation.json`. Failed or
skipped rows are not silently accepted. The builder checks that every expected
train and validation chunk succeeded and rejects duplicate successful
attempts.

## 4. Build the training data config

```bash
.venv-omnivoice-yoruba/bin/python \
  finetuning/omnivoice_yoruba/build_data_config.py \
  --prepared-dir "$PREPARED_DIR" \
  --token-root "$TOKEN_ROOT" \
  --output "$TOKEN_ROOT/data_config.json"
```

The resulting config points only at successful train and `dev` token shards.
It reports how many manifests were included. Keep this config with the
tokenized data and checkpoint run.

## 5. Run a bounded GPU smoke, then the full fine-tune

The shipped config initializes from `k2-fsa/OmniVoice`, uses Qwen3-0.6B,
BF16, SDPA, 8,192 batch tokens, and saves checkpoints every 250 steps. This
uses the current OmniVoice SDPA example as a baseline. It requires a GPU that
supports BF16 and enough GPU/host memory. Confirm the allocated GPU with
`nvidia-smi`. If the COMA allocation differs, make a versioned config and
adjust it after a short monitored smoke.

For a smoke, make a copied config with a small `steps` value such as 3, plus
short save/evaluation intervals such as 1. Store it beside the experiment
config, then submit it with a distinct run tag:

```bash
export OMNIVOICE_DIR="$HOME/OmniVoice"
export DATA_CONFIG="$TOKEN_ROOT/data_config.json"
export PERSISTENT_ROOT="$HOME/nobackup"
export TRAIN_CONFIG="$HOME/nobackup/omnivoice_yoruba/configs/smoke.json"
mkdir -p "$(dirname "$TRAIN_CONFIG")" logs
```

Create `smoke.json` by copying
`finetuning/omnivoice_yoruba/config/train_config_finetune_sdpa.json`, then set
`steps` to 3, `save_steps` to 1, and `eval_steps` to 1. Submit:

```bash
sbatch --export=ALL finetuning/omnivoice_yoruba/train.sbatch yoruba-smoke-v1
```

Check that loss and evaluation are finite and a complete checkpoint with model,
optimizer, scheduler, and RNG state appears under
`$HOME/nobackup/omnivoice_yoruba/runs/yoruba-smoke-v1/`. The smoke is a runtime
check, not evidence of better speech quality.

Then use the shipped full config and a fresh run tag:

```bash
export TRAIN_CONFIG="$PWD/finetuning/omnivoice_yoruba/config/train_config_finetune_sdpa.json"
sbatch --export=ALL finetuning/omnivoice_yoruba/train.sbatch yoruba-v1
```

The wrapper requests one GPU for 23.5 hours, below the 24-hour limit recorded
for COMA batch jobs. If the allocation ends, submit the same run tag again.
`run_training.py` selects the latest complete checkpoint and resumes optimizer,
scheduler, and RNG state. If Slurm stopped while a newer checkpoint was being
written, the incomplete directory is moved to `incomplete-checkpoints/` and
the latest complete checkpoint is used. If no complete checkpoint exists, the
script stops with an error instead of starting from scratch in the same run.

## 6. What to check after jobs

- Preparation: job exit code, manifest counts, missing indexed audio,
  unindexed WAV count, speaker counts, index hash, and split separation.
- Tokenization: all expected train and validation chunks have exactly one
  `SUCCESS` marker; each chunk's `data.lst` count matches its input JSONL.
- Training: Slurm exit code and log, GPU model and memory, finite train/eval
  metrics, and complete checkpoints under the shared `nobackup` mount.
- Speech quality: synthesize a fixed validation text set from the final
  checkpoint, listen for pronunciation, tone/diacritics, truncation, clipping,
  and naturalness, and compare with the base OmniVoice model. ASR WER alone
  does not measure naturalness or pronunciation quality.

No actual COMA job, CUDA smoke, or dataset-wide audio decode has been run by
this repository change. The real-data GPU smoke and listening check remain
required before treating the training setup as validated.

## Script reference

- `prepare_data.py`: TSV validation, speaker-disjoint split, progress output,
  chunk manifests, and reproducible dataset audit.
- `tokenize_chunk.py`: one retryable OmniVoice tokenization attempt with
  output-count checks and completion marker.
- `build_data_config.py`: validates all expected chunk outputs before
  creating OmniVoice's train/dev JSON config.
- `run_training.py`: validates its inputs, starts training, reports status,
  resumes complete checkpoints, and preserves incomplete checkpoints for
  inspection.
- `prepare_data.sbatch`, `tokenize_chunk.sbatch`, `train.sbatch`: COMA batch
  wrappers with input checks, one-GPU training/tokenization requests, time
  limits, Slurm output logs, and visible job context.

Official references: [OmniVoice data preparation](https://github.com/k2-fsa/OmniVoice/blob/master/docs/data_preparation.md), [OmniVoice training and checkpoint resume](https://github.com/k2-fsa/OmniVoice/blob/master/docs/training.md), [OmniVoice SDPA fine-tuning config](https://github.com/k2-fsa/OmniVoice/blob/master/examples/config/train_config_finetune_sdpa.json), and [OmniVoice fine-tuning launch example](https://github.com/k2-fsa/OmniVoice/blob/master/examples/run_finetune.sh).
