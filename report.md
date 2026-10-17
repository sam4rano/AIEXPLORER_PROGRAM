# PluraMath Yorùbá — Progress Report

**Prepared:** 2026-09-28
**Project:** Translating the English PolyMath benchmark to Yorùbá for the PluraMath multilingual math benchmark (Dementieva et al.)
**Purpose:** Status summary for the review call

---

## 1. TL;DR

| Workstream | Status | Coverage |
|---|---|---|
| PolyMath → Yorùbá translation | **Complete** | **500 / 500 questions (100%)** — 125 per level |
| Translation QA (automated) | **Complete** | **482 / 500 clean (96.4%)**, 18 flagged (3.6%) |
| Translation QA (human/Yorùbá speaker) | **Not started** | 0% — main open item |
| DeepMath-103K → Yorùbá (instruction-tuning data) | **Complete** | **103,022 instructions** |
| Zero-shot evaluation (PluraMath protocol) | Ready for fresh run | Prior outputs cleared; harness update pending |
| English baseline evaluation | Not run | Fresh run pending |
| Translator hand-off (.docx tables) | **Complete** | 4 documents |
| Yorùbá numerals + tiny-aya fine-tuning + prompting comparison | **Planned** | not started |

**Status:** The reviewed 500-question Yorùbá benchmark and repaired number-word variant are prepared for evaluation. Prior model-result files and score tables were cleared on 2026-10-16 at the user's request. Fresh paired evaluation has not started; the harness still needs to load `yor_all_new.csv` and record the prompt condition and selected text column.

---

## 2. Translation work

### 2.1 Approach — LaTeX-safe translation

Math problems mix English prose with LaTeX. Translating naïvely corrupts the math (e.g. Google Translate turned `\begin` into `\bẹrẹ`, `\end` into `\opin`). The working pipeline **masks every LaTeX span as a placeholder** (`<M0>`, `<M1>`, …), translates only the prose, then restores the original math verbatim.

English (with LaTeX) → mask math as <M0>,<M1>… → LLM translate prose → restore LaTeX → Yorùbá + intact math
```

- **Model:** `google/gemini-3.1-flash-lite` via OpenRouter
- **Run:** 2026-09-21, 13:05–13:35 UTC
- **Resumable:** JSONL cache (`translated/openrouter_translation_cache.jsonl`, 534 records = 500 rows + retries)
- **Script:** `scripts/14_retranslate_polymath_openrouter.py`
- **Outputs:** `translated/polymath_yor_{low,medium,high,top}.csv`, columns `id, question, question_yor, answer`

### 2.2 Coverage

| Split | Rows translated | Empty | Untranslated (EN fallback) |
|---|---:|---:|---:|
| low | 125 | 0 | 0 |
| medium | 125 | 0 | 0 |
| high | 125 | 0 | 0 |
| top | 125 | 0 | 0 |
| **Total** | **500** | **0** | **0** |

### 2.3 Translation QA — automated

The pipeline flags each row when its masked math spans do not survive exactly.

- **18 / 500 rows (3.6%) flagged** — categories: `math_span_mismatch` (18), `placeholder_loss` (10, overlapping).
- **Independent strict check** (comparing LaTeX command sets against the pristine English source):
  - **1 / 500 (0.2%)** differs at all — `low-en-106`, where the translation legitimately added `\text{ inches}` for unit clarity. Benign.
  - **0** translation-introduced delimiter breakages.
  - **3** rows with spacing anomalies inside math.
  - **25** rows have an odd number of `$` in the **English source itself** (dollar prices like `$5` misread as math) — inherited artifacts, **not** translation errors.

> ⚠️ Data-quality caveat: `polymath_all.csv` has **13 rows whose English `question` text contains corrupted LaTeX** (`\to`→`\si`, `\in`→`\ni`), a leftover from an earlier restoration pass. The translation cache and the four translated CSVs use the **pristine** English, so this only affects consumers reading `polymath_all.csv`'s English column. A stale validator report from July also reflects the older Google-translate snapshot, not the current output.

### 2.4 Pending translation review

- Human / Yorùbá-speaker review of fluency and mathematical meaning: **not started**.
- Review of the 18 auto-flagged rows: **pending**.
- The four `.docx` review documents (below) are the intended vehicle for this.

### 2.5 Translator hand-off documents

Generated 2026-09-25 as landscape Word tables (ID · English · Yorùbá · Answer), header row repeating each page:

- `translated/docx/polymath_yor_low.docx`
- `translated/docx/polymath_yor_medium.docx`
- `translated/docx/polymath_yor_high.docx`
- `translated/docx/polymath_yor_top.docx`

Script: `scripts/15_export_yoruba_docx.py`

### 2.6 DeepMath-103K (instruction-tuning data)

- **103,022 instructions** translated to Yorùbá (`translation_deepmath.csv`; working files in `translated/deepmath_work/`).
- Chunked LaTeX-safe translation with reassembly and math-preservation checks (`scripts/08`–`12`).

---

## 3. Zero-shot evaluation

### 3.1 Protocol (PluraMath paper)

- **Prompt (Base):**
  ```
  {Yorùbá problem}

  Ṣe akiyesi: Jọwọ fi idahun ikẹhin sinu $\boxed{}$
  ```
- **Settings:** `temperature=0.1`, `reasoning_effort=medium`
- **Completion limit:** `max_completion_tokens=16000` — the paper uses **2000**; the higher value was needed because reasoning models were being truncated before emitting `\boxed{}`. This is a deliberate deviation.
- **Metric:** per-level accuracy and **DW-ACC** = `(a_low + 2·a_medium + 4·a_high + 8·a_top) / 15`
- **Script:** `scripts/13_evaluate_zeroshot.py`

### 3.2 Coverage

No fresh evaluation runs are currently saved. The plan covers 12 zero-shot models across six Yorùbá conditions (two numeral variants × three prompting setups), plus English reference conditions. That is 36,000 model-question calls for the Yorùbá conditions at 500 questions each. English conditions add further calls. Five planned open-weight models still need evaluator registration and access confirmation.

### 3.3 Results

Fresh result tables will be generated after the evaluation harness is updated. Each result must identify the model, dataset variant, prompt condition, question ID, and scoring status.

---

## 4. Planned extension: Yorùbá numerals, tiny-aya fine-tuning & prompting comparison

**Status: proposed — nothing run yet.** This is the next experimental phase built on top of the completed translation.

### 4.1 Motivation

The current translations keep the numeric tokens as Arabic digits (`1`, `16`, `2`). The plan is to also express the core numbers in Yorùbá words (e.g. `1 → ọ̀kan`, `16 → ẹ̀rúndínlógún`) and test whether in-language number representation helps or hurts mathematical reasoning.

### 4.2 Two variants of the Yorùbá benchmark

| Variant | Number representation | Status |
|---|---|---|
| Digit version (current) | Arabic numerals kept as-is (`1`, `16`, `2`) | Done |
| Numeral version (planned) | Yorùbá number words (`ọ̀kan`, `ẹ̀rúndínlógún`) | To build |

### 4.3 Fine-tuning

- Base model: **`CohereLabs/tiny-aya-l2-thinker`** (open small reasoning model).
- Fine-tune on the translated math data.
- Two questions to answer:
  1. Do the model's **reasoning traces adapt** to Yorùbá (rather than reasoning in English)?
  2. Does the fine-tuned model **beat prompted baselines** on this data?

### 4.4 Prompting comparison (PluraMath setups)

The paper evaluates every model under three prompting setups; we will apply the same three to the Yorùbá set:

| Setup | Problem language | Reasoning language |
|---|---|---|
| **Base** | Target (Yorùbá) | Target (Yorùbá) |
| **Base+EN-CoT** | Target (Yorùbá) | English (system instruction) |
| **Backtranslated** | High-resource (English, via NLLB) | High-resource (English) |

The **focus experiment**: Yorùbá question + Yorùbá prompt/reasoning on the **numeral-translated** data (`1 → ọ̀kan`), compared against the **digit** version — isolating the effect of number representation in prompting.

### 4.5 Why this matters / caveats

- Yorùbá uses a **vigesimal (base-20), partly subtractive** numeral system, so number translation is non-trivial and needs native-speaker validation.
- The result will separate three effects: prompting language, fine-tuning, and number representation.

### 4.6 Not yet done

- [ ] Build the numeral-translation pass (digits → Yorùbá words)
- [ ] Fine-tune `tiny-aya-l2-thinker`
- [ ] Run the three prompting setups on both variants
- [ ] Compare reasoning-trace language and accuracy

---

## 5. What is done vs. remaining

### Done
- [x] PolyMath → Yorùbá translation, all 500 questions, LaTeX-preserving
- [x] Automated translation QA (96.4% clean)
- [x] DeepMath-103K → Yorùbá translation (103,022 instructions)
- [x] Zero-shot harness (existing loader predates the new two-variant dataset)
- [x] Translator review documents (.docx)

### Remaining
- [ ] Yorùbá-speaker review of fluency/meaning (all 500), starting with the 18 flagged rows
- [ ] Resolve the 13 corrupted English rows in `polymath_all.csv` (regenerate from pristine source)
- [ ] Full 500-question zero-shot run per model (currently 8% sample)
- [ ] English baseline run for comparison
- [ ] Final validation report on frozen translations
- [ ] Numeral translation + tiny-aya fine-tuning + prompting comparison (Section 4)
- [ ] Update this report with full-run results

---

## 6. Key files

| Path | Contents |
|---|---|
| `translated/polymath_yor_{low,medium,high,top}.csv` | 500 translated questions |
| `translated/openrouter_translation_cache.jsonl` | Translation cache (pristine EN + YOR) |
| `translated/eval_zeroshot/` | Fresh outputs separated by data variant and prompt condition |
| `translation_deepmath.csv` | 103,022 translated DeepMath instructions |
| `translated/docx/*.docx` | Translator review tables |
| `research_update.pptx` | 3-slide cohort update deck |
| `slides_research_update.md` | Slide content (copy-paste source) |
| `report.md` | This report |
| `scripts/13_evaluate_zeroshot.py` | Zero-shot evaluation |
| `scripts/14_retranslate_polymath_openrouter.py` | LaTeX-safe retranslation |
| `scripts/15_export_yoruba_docx.py` | Word export |

## 7. Reproduce

```bash
# Translate (requires OPENROUTER_API_KEY in .env)
python scripts/14_retranslate_polymath_openrouter.py

# Zero-shot pilot / full run
python scripts/13_evaluate_zeroshot.py --group openrouter --concurrency 8 --max-tokens 16000

# Rescore only
python scripts/13_evaluate_zeroshot.py --group openrouter --score-only

# Export review tables
python scripts/15_export_yoruba_docx.py
```

---

## Update — 2026-10-16

- `translated/yor_all_new.csv` is the active combined file. It contains the 500 standard PolyMath IDs plus the supplementary `low-en-500` row; exclude that row from the standard benchmark run.
- The reviewed Yorùbá text and the repaired number-word variant are ready for paired evaluation. Earlier text differences against the old corrected split files are version differences, not automatic error flags.
- Prior evaluation JSONL responses and summary files were deleted from `translated/eval_zeroshot/`; the archived legacy evaluation JSON was also removed. The old pilot score tables have been removed from this report and the evaluation plan. No current results are saved.
- Script 13 still loads the older split files and implements only the Base prompt. It needs the new data loader, a column selector, and explicit prompt-condition support before fresh runs.
- The planned study has 12 distinct zero-shot models, two Yorùbá number variants, and three Yorùbá prompting conditions. This is 36,000 Yorùbá question-model calls at full coverage; English reference conditions add further calls. Five planned open-weight models still need correct registration and access checks.
