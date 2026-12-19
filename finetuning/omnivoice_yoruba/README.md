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

For example, if the audit reports 55 train chunks and 4 validation chunks,
submit the train array first:

```bash
sbatch --export=ALL --array=0-54%1 \
  finetuning/omnivoice_yoruba/tokenize_chunk.sbatch train
```

Wait for the train array to finish (`squeue --me` shows no remaining tasks),
then submit validation. `%1` limits tasks within one array; it does not limit
two separate arrays submitted at the same time.

```bash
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

## 7. Emotion-conditioned Yorùbá training

The emotion experiment is maintained on branch
`codex/omnivoice-yoruba-emotion`, based on `codex/omnivoice-yoruba` at
`13efe33`. It is an additional experiment: the baseline preparation mode and
`config/train_config_finetune_sdpa.json` remain unchanged.

The current index audit, reported from COMA, contains 305,200 clips:

| Index label | Clips | Speakers | Training instruction |
| --- | ---: | ---: | --- |
| `PROFESSIONAL` | 133,305 | 91 | `Speak in a neutral, professional tone.` |
| `HAPPY` | 95,494 | 91 | `Speak happily in a warm, upbeat tone.` |
| `EMPATHETIC` | 76,401 | 91 | `Speak with calm empathy, warmth, and attentive customer-service delivery.` |

For this experiment, `PROFESSIONAL` means neutral/professional delivery.
`APATHETIC` is not an accepted label; the corpus label is `EMPATHETIC`. The
emotion preparation mode requires every row to have one of the three supported
labels and requires all three labels in every split. It keeps the original
speaker-disjoint split policy and reports per-label row and speaker counts.

The preparation step writes `emotion` and the mapped `instruct` into every
manifest row. OmniVoice's token extractor carries the full JSON label into its
paired shard metadata. Our wrapper verifies each emitted sample ID and checks
that the `emotion` and `instruct` values survived tokenization before it writes
the chunk `SUCCESS` marker. The separate
`config/train_config_finetune_emotion_sdpa.json` sets `instruct_ratio` to 1.0
and `only_instruct_ratio` to 0.5. This follows OmniVoice's instruction-training
recipe while keeping both instruction-only voice design and prompted examples
in the experiment. It is an experimental Yorùbá style-control run; a smoke and
listening evaluation are still required.

### Update COMA without disturbing the existing checkout

Push the reviewed feature branch from the development machine:

```bash
git push -u origin codex/omnivoice-yoruba-emotion
```

On COMA, keep the existing checkout intact and create a separate worktree so
active jobs or unrelated local changes are not disturbed.
Use the repository path that already contains the COMA checkout:

```bash
export BASE_REPO="$HOME/AIEXPLORER_PROGRAM"
export EMOTION_REPO="$HOME/AIEXPLORER_PROGRAM-omnivoice-emotion"
git -C "$BASE_REPO" status --short --branch
squeue --me
git -C "$BASE_REPO" fetch origin \
  codex/omnivoice-yoruba-emotion:refs/remotes/origin/codex/omnivoice-yoruba-emotion
git -C "$BASE_REPO" worktree add --track \
  -b codex/omnivoice-yoruba-emotion \
  "$EMOTION_REPO" origin/codex/omnivoice-yoruba-emotion
cd "$EMOTION_REPO"
git status --short --branch
mkdir -p logs
```

If that branch already exists as a COMA worktree, inspect its status and use
`git pull --ff-only` only when it is clean. Do not switch or update the old
checkout while its jobs are running. Keep the data and all generated artifacts
on their established paths; this change does not copy or move the corpus.

Use a new prepared directory and token root. The existing `yoruba-v1`
manifests and token shards were made without the instruction field and are not
valid emotion-training inputs.

```bash
export DATA_ROOT="$HOME/yor_tts_data/Yoruba"
export PREPARED_DIR="$HOME/nobackup/omnivoice_yoruba/prepared/yoruba-emotion-v1"
export TOKEN_ROOT="$HOME/nobackup/omnivoice_yoruba/tokens/yoruba-emotion-v1"
export OMNIVOICE_DIR="$HOME/OmniVoice"
export PYTHON="$HOME/AIEXPLORER_PROGRAM/.venv-omnivoice-yoruba/bin/python"
export PERSISTENT_ROOT="$HOME/nobackup"
export DATA_CONFIG="$TOKEN_ROOT/data_config.json"
export TRAIN_CONFIG="$EMOTION_REPO/finetuning/omnivoice_yoruba/config/train_config_finetune_emotion_sdpa.json"
test -x "$PYTHON" && "$PYTHON" --version
test -f "$OMNIVOICE_DIR/omnivoice/scripts/extract_audio_tokens.py"
git -C "$OMNIVOICE_DIR" rev-parse HEAD
df -h "$PERSISTENT_ROOT"
findmnt -T "$PERSISTENT_ROOT"+sinfo
squeue --me
```

The Python path must exist before submitting. A previous preparation attempt
failed because `.venv-omnivoice-yoruba/bin/python` was missing; these checks
make that visible in the login shell before Slurm queues work. If the check
fails, point `PYTHON` to the actual installed environment and verify OmniVoice
is installed there before submitting tokenization or training.

Prepare and check the emotion audit before submitting any GPU array:

```bash
sbatch finetuning/omnivoice_yoruba/prepare_data.sbatch \
  "$DATA_ROOT" "$PREPARED_DIR" 5000 emotion
squeue --me
```

`sbatch` prints the job ID. Use it to follow the preparation log live:

```bash
PREP_JOB=JOB_ID_FROM_SBATCH
tail -F "logs/ov-yo-prepare-${PREP_JOB}.out"
```

When the preparation job finishes successfully, verify the audit and manifests:

```bash
"$PYTHON" - "$PREPARED_DIR/data_audit.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    audit = json.load(f)
print("records:", audit["records"])
print("conditioning mode:", audit["conditioning_mode"])
print("emotion counts:", audit["emotion_counts"])
print("emotion speakers:", audit["emotion_speakers"])
print("split emotion counts:", audit["split_emotion_counts"])
print("tokenization chunks:", audit["tokenization_chunks"])
PY
```

Expected source counts are 305,200 total, with labels `PROFESSIONAL`, `HAPPY`,
and `EMPATHETIC`. Stop if `conditioning_mode` is not `emotion`, a class is
missing from a split, or the counts differ from the data revision you intend
to train on.

Tokenize one chunk first and inspect its output metadata before launching all
chunks. For the reported split sizes this is 55 train chunks and 4 validation
chunks. The arrays below must run one after the other because each array can
use one GPU task:

```bash
export PREPARED_DIR TOKEN_ROOT OMNIVOICE_DIR PYTHON
sbatch --export=ALL --array=0-0%1 \
  finetuning/omnivoice_yoruba/tokenize_chunk.sbatch train
```

Check the first task's `SUCCESS` marker and inspect its paired label JSONL for
non-empty `emotion` and `instruct` values. Find and inspect the completed shard
metadata with:

```bash
find "$TOKEN_ROOT/train/chunk-000000" -path '*/txts/*.jsonl' -type f -print
```

The wrapper performs the ID and conditioning checks for every tokenized
chunk. After the smoke chunk succeeds, submit the remaining train array and
wait for it to finish before submitting validation:

```bash
sbatch --export=ALL --array=0-54%1 \
  finetuning/omnivoice_yoruba/tokenize_chunk.sbatch train
```

After the train array has completed (`squeue --me` shows no remaining tasks),
submit validation:

```bash
sbatch --export=ALL --array=0-3%1 \
  finetuning/omnivoice_yoruba/tokenize_chunk.sbatch val
```

For live array feedback, use the array job ID printed by `sbatch` and the task
ID in the Slurm log name:

```bash
TOKEN_ARRAY_JOB=ARRAY_JOB_ID_FROM_SBATCH
tail -F "logs/ov-yo-tokenize-${TOKEN_ARRAY_JOB}_0.out"
```

Wait for both arrays to finish, then build the data config:

```bash
"$PYTHON" finetuning/omnivoice_yoruba/build_data_config.py \
  --prepared-dir "$PREPARED_DIR" \
  --token-root "$TOKEN_ROOT" \
  --output "$DATA_CONFIG"
```

Run a separate three-step smoke with the emotion config, fresh config and run
paths, and confirm finite training/validation metrics plus a complete resumable
checkpoint:

```bash
export TRAIN_CONFIG="$HOME/nobackup/omnivoice_yoruba/configs/yoruba-emotion-smoke.json"
mkdir -p "$(dirname "$TRAIN_CONFIG")"
cp "$EMOTION_REPO/finetuning/omnivoice_yoruba/config/train_config_finetune_emotion_sdpa.json" "$TRAIN_CONFIG"
"$PYTHON" - "$TRAIN_CONFIG" <<'PY'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    config = json.load(f)
config.update(steps=3, save_steps=1, eval_steps=1)
with open(path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
    f.write("\n")
PY
sbatch --export=ALL finetuning/omnivoice_yoruba/train.sbatch yoruba-emotion-smoke-v1
```

If smoke metrics and checkpoint load/save are clean, submit the full run with a
new run tag and the dedicated emotion config:

```bash
export TRAIN_CONFIG="$EMOTION_REPO/finetuning/omnivoice_yoruba/config/train_config_finetune_emotion_sdpa.json"
sbatch --export=ALL finetuning/omnivoice_yoruba/train.sbatch yoruba-emotion-v1
```

The training wrapper retains its one-GPU, 64 GB RAM, 23.5-hour Slurm request
and resumable checkpoint behavior. Training still needs a held-out synthesis
and listening pass. Compare the same test texts using each of the three
instructions; assess Yorùbá intelligibility with ASR separately from whether
listeners hear the intended neutral, happy, or empathetic delivery. Also test
both instruction-only and reference-audio-plus-instruction inference before
claiming speaker-preserving emotion control.

The instruction ratios follow OmniVoice's [maintainer fine-tuning guidance](https://github.com/k2-fsa/OmniVoice/issues/119),
which describes using annotated instructions with and without reference audio.
That guidance is not a Yorùbá emotion-quality result; measure it with the
smoke, matched synthesis set, and listener review above.

### Change record and deployment status

- Local feature branch: `codex/omnivoice-yoruba-emotion`, created from
  `codex/omnivoice-yoruba` at `13efe33`.
- Baseline config and default preparation mode remain unchanged.
- Emotion mappings, fail-fast label/split checks, per-label audit, tokenization
  metadata validation, and a separate emotion training config are included.
- Tests are run locally before the branch is published.
- The COMA worktree, Slurm jobs, tokenization, GPU smoke, and training have not
  been executed by this local change. Record the COMA commit, OmniVoice commit,
  Slurm job IDs, logs, config, and prepared-data audit with the resulting run.

## Script reference

- `prepare_data.py`: TSV validation, speaker-disjoint split, progress output,
  chunk manifests, reproducible dataset audit, and optional emotion instructions.
- `tokenize_chunk.py`: one retryable OmniVoice tokenization attempt with
  output-count and conditioning-metadata checks before its completion marker.
- `build_data_config.py`: validates all expected chunk outputs before
  creating OmniVoice's train/dev JSON config.
- `run_training.py`: validates its inputs, starts training, reports status,
  resumes complete checkpoints, and preserves incomplete checkpoints for
  inspection.
- `prepare_data.sbatch`, `tokenize_chunk.sbatch`, `train.sbatch`: COMA batch
  wrappers with input checks, one-GPU training/tokenization requests, time
  limits, Slurm output logs, and visible job context.

Official references: [OmniVoice data preparation](https://github.com/k2-fsa/OmniVoice/blob/master/docs/data_preparation.md), [OmniVoice training and checkpoint resume](https://github.com/k2-fsa/OmniVoice/blob/master/docs/training.md), [OmniVoice SDPA fine-tuning config](https://github.com/k2-fsa/OmniVoice/blob/master/examples/config/train_config_finetune_sdpa.json), and [OmniVoice fine-tuning launch example](https://github.com/k2-fsa/OmniVoice/blob/master/examples/run_finetune.sh).
