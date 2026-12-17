# Yorùbá Mathematical Reasoning Evaluation

This project evaluates how language models solve mathematical word problems in Yorùbá, with a focus on number representation, reasoning-language prompts, and errors that ordinary final-answer accuracy can hide. The core benchmark is the 500-item English PolyMath set translated into Yorùbá and divided across four difficulty levels.

The study follows PluraMath's benchmark structure and scoring, then adds Yorùbá-focused analyses. It does not claim to be the first evaluation of Yorùbá mathematical reasoning: existing work includes Yorùbá numerical probes and the multilingual MGSM-Pro benchmark.

## Research questions

1. How does mathematical accuracy vary across low, medium, high, and top difficulty in Yorùbá compared with the English source?
2. How accurately do models solve Yorùbá mathematical word problems when numbers are expressed as Yorùbá number words?
3. How do Base, Yorùbá-reasoning, English-reasoning, and backtranslated-English prompts affect accuracy, language use, and consistency?
4. Which failures come from understanding the Yorùbá number phrase, extracting operands, choosing an operation, calculating, interpreting units, or formatting the final answer?
5. Are answers and visible explanations stable across Yorùbá prompts and the paired English source items?

## Benchmark and active data field

`translated/yor_all_new.csv` contains the 500 standard IDs and a supplementary `low-en-500` row. The evaluator pairs its mixed `question_yor` text with the cleaned number-word view by ID and checks the English source and answer.

Run the preparation script to build an explicit evaluation view:

```bash
python scripts/17_prepare_yoruba_eval.py
```

It writes:

- `translated/yor_all_eval_v1.csv` — exactly 500 standard IDs, 125 per level, with the active Yorùbá field named `question_yor_num_words`.
- `translated/yor_all_eval_v1_cleaning_report.json` — excluded IDs and every text cleanup recorded.

The evaluation file contains:

| Field | Source | Meaning |
|---|---|---|
| `question_yor_num_words` | `yor_num_translated` | Active Yorùbá evaluation input, with exact repeated Yorùbá word glosses in parentheses removed. |
| `question_en` | `question` | English reference condition. |

The preparation step cleans only text derived from `yor_num_translated`; it removes an immediately repeated Yorùbá word in parentheses, such as `méjì (méjì)`. It keeps mathematical parentheses, LaTeX, English glosses, and other parenthetical text. It does not modify either source Yorùbá column in `yor_all_new.csv`. The report records three duplicate word-gloss removals and excludes `low-en-500`.

Only **183 of 500** paired questions differ in wording (117 low, 36 medium, 21 high and 9 top). The other 317 have identical prompts. Report all 500 for each variant, and report comparisons separately by difficulty and prompt group. Disagreement on identical inputs can arise from sampling. The changed group is skewed toward low difficulty and may include other wording changes. A controlled numeral effect requires linguistic review.

## Prompt protocol

The prompts follow PluraMath's Base and language-pivot comparisons, with Yorùbá-CoT added to separate the effect of asking for steps from the requested reasoning language. The condition names below are the evaluator's CLI values.

| Condition | Problem text | Reasoning instruction |
|---|---|---|
| Base (`yo_base`) | Yorùbá | No language constraint; observe the language the model uses. |
| Yorùbá-CoT (`yo_cot`) | Yorùbá | Ask for brief solution steps in Yorùbá. |
| English-CoT (`yo_en_cot`) | Yorùbá | Ask for brief solution steps in English. |
| Backtranslated (`yo_backtranslated`) | Yorùbá input translated to English using a fixed documented MT system | English prompt; no extra reasoning-language constraint. Requires `question_en_backtranslated`. |
| English baseline (`en_base`, `en_cot`) | Original English source | Run Base-style and English-CoT-style instructions. |

Keep the final-answer instruction and answer extraction convention consistent across conditions. The English-CoT and Yorùbá-CoT instructions should differ only in the requested reasoning language. Compare the original English item with its backtranslation to expose translation effects.

`scripts/13_evaluate_zeroshot.py` defaults to 5,000 generated tokens. The COMA launcher requests thinking on and a 3,000-token thinking budget within that cap. Record provider settings separately. Choose `--model` or explicitly request `--group openrouter`. For paired Yorùbá inputs use `--variant both`. Run English and backtranslated references once with `--variant words`. Script 18 writes a separate `yor_all_eval_v1_backtranslated.csv` and hash report.

Prepare the active dataset and, when running the backtranslated condition, generate the optional English backtranslation column:

```bash
venv/bin/python scripts/17_prepare_yoruba_eval.py
venv/bin/python scripts/18_backtranslate_yoruba_eval.py  # needed only for yo_backtranslated
```

Use a separate smoke tag to keep engineering samples out of the main evaluation outputs:

```bash
venv/bin/python scripts/13_evaluate_zeroshot.py --condition yo_base --model gpt-oss-20b --limit 1 --run-tag smoke
```

The runner writes item-level JSONL and a condition summary under `translated/eval_zeroshot_v1/`. The default `main` tag is reserved for the evaluation run.

## Yorùbá-focused analyses

These additions extend the shared benchmark protocol while keeping the model roster capped at 20 distinct zero-shot models. See [`model_to_eval.md`](model_to_eval.md) for the proposed roster and backend assignments.

### 1. Yorùbá-specific error taxonomy

For a reviewed sample of wrong or malformed answers, annotate the main failure type:

- Yorùbá numeral phrase interpreted incorrectly
- Number or operand omitted/misread
- Mathematical operation selected incorrectly
- Calculation error
- Unit, currency, decimal, or fraction error
- Correct result obscured by answer-format or `\\boxed{}` extraction failure

Keep model answer accuracy separate from these human error labels.

### 2. Robustness and consistency

Use matched IDs to measure whether each model remains correct across prompt conditions and the English source. Report answer consistency separately from correctness: identical answers can still be identically wrong. Treat number-form comparisons as exploratory until expert review.

### 3. Yorùbá-speaker review of visible explanations

Have Yorùbá speakers assess a stratified subset for language compliance, number interpretation, mathematical validity of the displayed steps, and consistency between the displayed explanation and final answer. Use independent reviewers with adjudication for disagreements, and report agreement. These labels describe generated explanations; they do not establish access to a model's internal reasoning.

## Models

The [20-checkpoint roster](model_to_eval.md) covers 13 local candidates and seven OpenRouter models. See the [COMA runbook](docs/COMA_LOCAL_EVALUATION.md) for launch profiles and offline rescoring. [Tiny Aya SFT](finetuning/tiny_aya_l2_thinker/README.md) documents full-parameter fine-tuning on the preserved initial DeepMath split; the earlier QLoRA adapter experiment remains separate.

## Metrics and workbook

Primary scores:

- Accuracy per level: low, medium, high, and top.
- Overall `boxed-v2` accuracy uses the last nonempty, balanced `\boxed{...}` at the final box position. An empty or malformed last box fails extraction. Compare normalized text and exact scalar values, allowing an absolute tolerance of 10⁻⁶ for decimal answers.
- Difficulty-weighted accuracy: `DW-ACC = (a_low + 2*a_medium + 4*a_high + 8*a_top) / 15`.

Report coverage, missing boxed answers, truncations, and API failures alongside accuracy. Do not silently count API failures as wrong answers or silently remove them from the denominator: report attempted items, valid responses, and scored responses separately. Human explanation/error labels are separate from automated boxed-answer metrics.

The workbook should include:

1. **Overview:** model × condition summaries with four per-level accuracies, overall accuracy, and DW-ACC.
2. **Level scores:** one row per condition and difficulty, with each model as a column.
3. **Item results:** one row per ID × model × data variant × prompt condition, with expected/extracted answer, correctness, status, truncation, and run metadata.
4. **Human review:** the reviewed sample, rubric labels, annotator IDs, adjudication, and agreement summary.
5. **Protocol:** model/checkpoint IDs, provider, prompt version, dataset version, token cap, and run timestamps.

Keep raw model responses in JSONL and link them by run/item ID from the workbook.

## Offline verification

From the repository root run `python scripts/test_math_pipeline.py -v` with
the evaluation requirements installed. This uses the current benchmark CSVs,
mocked completions and temporary report directories. CUDA, provider access
and human review are separate checks.

## Evaluation stages

1. **Prepare and identify data.** Generate `yor_all_eval_v1.csv`, verify all 500 IDs and the active `question_yor_num_words` field, and record the dataset hash. A full language audit is deferred for this initial run and must be disclosed.
2. **Freeze the protocol.** Finalize model IDs, prompt text, backtranslation system for the backtranslation condition, token cap, scoring rules, and human rubric before looking at the sealed evaluation scores.
3. **Smoke test.** Use a small, difficulty-balanced sample to verify model access, each selected prompt path, answer extraction, scoring, and JSONL output. Treat these results as engineering checks.
4. **Pilot.** Run a preselected small model subset and sample size across all planned conditions. Label results exploratory; use the pilot to find pipeline or rubric issues, not to select a winning prompt on the final test items.
5. **Full evaluation.** Run the frozen conditions on all 500 IDs for selected models, keep item-level outputs, and report paired prompt and language-reference differences with uncertainty intervals.
6. **Analyze and write up.** Include model/level scores, prompt effects, human-reviewed error categories, limitations, and data provenance.

## Experiment status (2026-12-16)

COMA logs show 500 responses per variant for Qwen3-4B and Qwen3-8B on `yo_cot`.
Preserve original responses. Rescore both offline before comparing with new runs.
The benchmark awaits Yorùbá expert review. The Tiny Aya v2 split is prepared
locally and requires approved supervision before training.

## Related research and positioning

- [PluraMath](https://arxiv.org/abs/2607.05992) — four-level benchmark, three prompting settings, exact-match boxed-answer accuracy, and DW-ACC.
- [MGSM-Pro](https://arxiv.org/abs/2601.21225) — multilingual robustness to digit/name/context instantiations; includes Yorùbá.
- [Yorùbá Numerical Probes](https://www.mdpi.com/2076-3417/15/8/4459) — direct prior work on Yorùbá arithmetic and number-system probes.
- [Linguistic analysis of Yorùbá numerals](https://doi.org/10.1080/10228195.2013.857362) — describes Yorùbá numeral structure and counting patterns.
- [Multilingual CoT faithfulness and consistency evaluation](https://aclanthology.org/2026.findings-eacl.276/) — motivates separating answer accuracy, language compliance, consistency, and explanation assessment.

## Scripts

| Script | Purpose |
|---|---|
| `01_download_datasets.py` | Download PolyMath English and AfriMGSM Yorùbá references |
| `02_convert_to_csv.py` | Convert source datasets to CSV |
| `03_translate_polymath_to_yoruba.py` | Initial Google Translate pass |
| `04_translate_with_hf.py` | Hugging Face translation experiments |
| `05_validate_latex.py` | Check math delimiters and LaTeX preservation |
| `06_evaluate_models.py` | Early prompt proof-of-concept |
| `07_restore_latex.py` | Earlier Google Translate LaTeX restoration workflow |
| `08_extract_latex.py`–`12_cleanup_degenerate.py` | DeepMath extraction, translation, assembly, and cleanup |
| `19_translate_deepmath_openrouter_batch.py` | Resumable, LaTeX-protected OpenRouter Batch API translation to `transcription_yoruba` |
| `13_evaluate_zeroshot.py` | Zero-shot harness for prepared data, six explicit prompt conditions, resumable per-condition outputs |
| `14_retranslate_polymath_openrouter.py` | Placeholder-protected OpenRouter translation |
| `17_prepare_yoruba_eval.py` | Prepare 500-row evaluation view with `question_yor_num_words` and cleanup report |
| `18_backtranslate_yoruba_eval.py` | Add a cached, LaTeX-protected Google Translate backtranslation column |

### DeepMath Yorùbá batch translation

The batch pipeline translates only the English `question` field in
`translation_deepmath.csv`; the existing `question_yor` is not used. It follows
the orthography and contextual number-word patterns in `yor_num_translated`,
masks delimited LaTeX before sending requests, reuses exact duplicate questions,
and maps completed responses back by stable request ID. Ordinary prose counts,
quantities, and percentages are requested in Yorùbá number words; exact decimal
money precision and conventional technical labels are preserved. Number forms
are selected by grammatical role: counted items use a cardinal after the noun,
currency uses the number word with the currency noun, frequency uses a frequency
expression (for example, `ìgbà méje`), and ordinals use forms such as `ìkẹta`
or `ọjọ́ kẹta` after a noun. The prompt explicitly distinguishes `àádọ́ta`
(50) from `ọgọ́ta` (60). These are translation instructions, not a guarantee
that every form is correct; the outputs still need Yorùbá-speaker review. The script
adds placeholder instructions only when a question contains protected math and
rejects any leftover placeholder marker. It also audits for digits left in
ordinary prose. The default export stops when either check flags a row; the
explicit `--drop-invalid` option creates a subset. These mechanical checks do
not establish translation quality by themselves. The final CSV has
`id`, `question`, `transcription_yoruba`, and `final_answer`. The source CSV is
backed up under `translated/deepmath_work/` before replacement.

Start with a 50-question pilot, then submit the remaining unique questions:

```bash
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action prepare --pilot 50 --batch-size 50 --run-dir translated/deepmath_work/openrouter_batch/pilot_v4
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action submit --pilot 50 --run-dir translated/deepmath_work/openrouter_batch/pilot_v4
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action poll --pilot 50 --run-dir translated/deepmath_work/openrouter_batch/pilot_v4
```

After reviewing the pilot outputs, prepare and submit the full run. Repeat
`--action poll` until all parts complete, then export and validate:

```bash
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action prepare --batch-size 1000 --reuse-cache translated/deepmath_work/openrouter_batch/pilot_v4/translations_cache.jsonl
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action submit --max-submit-parts 20
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action poll
venv/bin/python scripts/19_translate_deepmath_openrouter_batch.py --action export
```

The API key is read from `OPENROUTER_API_KEY` or `.env` and is never printed.
Batch IDs, request IDs, per-request outputs, token usage, and validation reports
are retained locally for resumability. OpenRouter batch records are remote and
expire after the provider's retention window.
`--max-submit-parts` limits each submission pass; repeat `--action submit` to
continue unsent parts after checking the available balance.

For an intentionally incomplete run, `--action export --drop-invalid` exports
only rows whose translation exists and whose math placeholders can be restored.
It removes every source row for an affected unique question, records those
exclusions in `export_validation_report.json`, and retains prose-number flags
for later review. The default export remains all-or-nothing and also stops on
prose-number flags.

The current `translation_deepmath.csv` is a filtered, deduplicated subset with
101,020 rows and 101,020 unique Yorùbá translations. The export excluded 862
unique questions (865 source rows) with missing results or invalid math
placeholders. Deduplication removed 1,137 repeated rows across 1,067 question
groups. Repeated questions had matching Yorùbá translations; two groups had
different `final_answer` values, so the first source row was retained. See
`translated/deepmath_work/openrouter_batch/dedup_report.json` for those cases.
The post-export audit found 5,839 additional unique translations containing a
malformed internal placeholder marker. They were repaired: 5,820 questions
without formula spans were retranslated with the conditional-placeholder
prompt, while 19 formula-bearing questions were repaired with strict
placeholder restoration or segmented translation. The current CSV has no
remaining `MATHPH` markers and target text is NFC-normalized. It retains 4,532
prose-number flags for later review. Repair details and costs are in
`translated/deepmath_work/openrouter_batch/no_math_repair_v5/marker_repair_report.json`.
The original 103,022-row CSV is backed up at
`translated/deepmath_work/translation_deepmath.pre_openrouter.csv`. The full
run manifest records the original source hash; restore the backup before
resuming this run or preparing another full translation run.
The pre-deduplication CSV is backed up at
`translated/deepmath_work/translation_deepmath.pre_dedup.csv`.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r scripts/requirements.txt
```

For script 13, create `.env` with an OpenRouter key. Other credentials are used by earlier translation experiments:

```text
OPENROUTER_API_KEY=...
HF_TOKEN=...
GEMINI_API_KEY=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
```

## Sources

- [PolyMath English dataset](https://huggingface.co/datasets/Qwen/PolyMath)
- [AfriMGSM Yorùbá reference](https://huggingface.co/datasets/masakhane/afrimgsm)
