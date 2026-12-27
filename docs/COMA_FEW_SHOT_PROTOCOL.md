# Few-shot follow-up for the Yoruba evaluation

Few-shot examples can demonstrate the expected language, mathematical method and
boxed answer format. Their effect on these models is unknown until measured.
This is a proposed experiment. No few-shot results have been generated here.

## Pilot launcher

The optional launcher now supports a matched pilot on Qwen3-8B and AfriqueQwen
3.5 9B. It submits six jobs, covering zero-shot, two Yoruba worked examples,
and the same two examples with English solutions for each model. All three
conditions request Yoruba output. Each job evaluates five questions per
difficulty in each numeral variant, at a 5,000-token completion cap.

The examples in `scripts/cluster/few_shot_examples_v1.json` are original
synthetic drafts. Their Yoruba wording needs speaker review. Exact normalized
question overlap is checked automatically. Semantic overlap still needs review.
The pilot uses the first IDs per difficulty, so its estimates are exploratory.

From the repository root on COMA after syncing the changes

```bash
bash scripts/cluster/submit_few_shot_pilot.sh --dry-run
bash scripts/cluster/submit_few_shot_pilot.sh --submit
squeue -u "$USER" -o "%.18i %.35j %.9T %.10M %R"
ls -lt logs/yor-fs-*.out
```

After all six jobs complete, compare each model separately

```bash
for MODEL in qwen3-8b afriqueqwen3.5-9b; do
  .venv/bin/python scripts/cluster/compare_few_shot.py \
    --baseline "$MODEL-fewshot-pilot-v1-zero" \
    --yoruba "$MODEL-fewshot-pilot-v1-yoruba" \
    --english "$MODEL-fewshot-pilot-v1-english" \
    --output "reports/few-shot/$MODEL-pilot-v1.csv"
done
```

The CSV reports paired accuracy changes in percentage points, bootstrap
intervals, gains and regressions, missing answers and truncation. Each numeral
variant is reported separately. Inspect the per-run JSONL for prompts and
available reasoning. The comparison rejects mismatched settings or incomplete
runs. Existing output CSVs are never overwritten.

Use `RUN_ID` for a new experiment namespace and `LIMIT_PER_LEVEL=125` for
all 500 questions per variant after freezing reviewed examples and the
analysis plan. Full runs have a substantially larger compute cost. Use
`--expected-per-level 125` when comparing them. Reuse the same run ID and
settings to resume failed jobs.

## Conditions

1. Zero-shot control with the existing prompt.
2. Two worked examples with Yoruba questions and expert-checked Yoruba explanations.
3. Two worked examples with Yoruba questions and English explanations, with the
   same mathematical content as condition 2.

Use the same held-out questions, model revision, decoding settings, thinking mode,
output token cap and scorer in each condition. Record input tokens and output
tokens separately. Check the context window after adding demonstrations.
Keep the requested response language consistent across conditions. If comparing
English and Yoruba output, run that as a separate factor.

## Prepare and evaluate

- Choose demonstrations from a separate training or development split. Exclude
  exact and near-duplicate questions, including alternate numeral versions of
  evaluation items. Keep a record of example IDs and translations.
- Have a Yoruba speaker and a math reviewer check the demonstrations. Include
  short worked solutions and final boxed answers. Freeze the examples before
  evaluating the held-out set.
- Pilot on development questions first. Then evaluate the same 500 question IDs
  for both variants, preserving model outputs, available reasoning fields,
  prompt versions, example IDs, finish reasons and token usage.
- Compare paired accuracy and percentage-point change, answer extraction,
  truncation, language quality and mathematical validity. Report per-difficulty
  results and paired uncertainty. Inspect examples where results changed.
- Avoid selecting the winning prompt or token cap on the final test set. If
  using the existing 500 for exploration, label the results exploratory and
  confirm on a fresh held-out set.

## Trace files

The comparison workbook's Trace index gives paths relative to the workbook.
Each text file contains the saved prompt, expected answer, reasoning field and
response for 500 unique IDs. Duplicate source IDs use the last saved row in
these exports. Original JSONL files remain the authoritative record.
An empty reasoning field means no separate trace was saved. Response text can
still contain a worked explanation. Neither field establishes the model's
internal reasoning or mathematical correctness.

## Rebuild

Run `python3 scripts/cluster/export_eval_traces.py --help` for export options.
Use new output paths to preserve existing exports. The workbook builder accepts
the generated trace index as its optional third argument.
