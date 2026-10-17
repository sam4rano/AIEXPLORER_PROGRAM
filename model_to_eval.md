# Models to Evaluate — PluraMath Yorùbá

Living document tracking the model roster, the results schema, and the end-to-end research pipeline.
Status legend: ✅ done · 🟡 in progress · ⬜ not started · 📋 planned

---

## 1. Model roster

The fresh zero-shot comparison is capped at **12 distinct models**. The screenshot's size-and-accessibility grouping is used to balance small, mid-size, large open-weight, and closed-source systems. Provider aliases for the same checkpoint count as one model; provider/backend is recorded separately.

### 1a. Registered zero-shot roster (not yet smoke-tested)

| Tier | Key | Model ID | Access | Rationale |
|---|---|---|---|---|
| Small open-weight | qwen3-4b | `qwen/qwen3-4b` | OpenRouter | Small Qwen reasoning-capable baseline |
| Mid open-weight | lfm2.5-24b-a2b | `liquid/lfm-2.5-24b-a2b` | OpenRouter | Current LFM2.5 24B MoE candidate |
| Mid open-weight | ministral-3-14b-reasoning | `mistralai/ministral-14b-2512` | OpenRouter | Mistral reasoning representative |
| Mid open-weight | gpt-oss-20b | `openai/gpt-oss-20b` | OpenRouter | Open-weight OpenAI mid-size model |
| Mid open-weight | nemotron-3-nano-30b | `nvidia/nemotron-3-nano-30b-a3b` | OpenRouter | NVIDIA reasoning model |
| Mid open-weight | gemma-4-31b | `google/gemma-4-31b-it` | OpenRouter | Current Gemma family candidate |
| Mid open-weight | qwen3.5-35b-a3b | `qwen/qwen3.5-35b-a3b` | OpenRouter | Larger mid-size MoE candidate |
| Large open-weight | deepseek-r1-distill-qwen-32b | `deepseek/deepseek-r1-distill-qwen-32b` | OpenRouter | DeepSeek distilled reasoning model; replaces retiring Llama 70B endpoint |
| Large open-weight | gpt-oss-120b | `openai/gpt-oss-120b` | OpenRouter | Large open-weight comparison |
| Large open-weight | qwen3-235b-thinking | `qwen/qwen3-235b-a22b-thinking-2507` | OpenRouter | Large MoE reasoning comparison |
| Closed source | gemini-3.6-flash | `google/gemini-3.6-flash` | OpenRouter | Requested Google frontier-family comparison |
| Closed source | claude-haiku-4-5 | `anthropic/claude-haiku-4.5` | OpenRouter | Fast closed-source reasoning comparison |

The registered 12-model roster includes Mistral, Gemma, Nemotron, DeepSeek Distill, LFM, Gemini, and Haiku. Model IDs use the OpenRouter API. The endpoint catalog is dynamic; smoke-test access and save returned provider/model metadata before freezing the roster. `tiny-aya-l2-thinker` remains the planned fine-tuning base and is outside this 12-model zero-shot roster; its SFT result is a later, separately reported condition.

### 1b. Fine-tuned model (later phase)

| Key | Base | Training data | Status |
|---|---|---|---|
| tiny-aya-yor-sft | `CohereLabs/tiny-aya-l2-thinker` | Expert-audited **translated Yorùbá** math data | 📋 planned |

> The fine-tune uses the translated Yorùbá data **only after audit by a Yorùbá language expert**.

---

## 2. Evaluation design

### Active Yorùbá input
| Field | Source | Status |
|---|---|---|
| **`question_yor_num_words`** | Cleaned derived copy of `yor_num_translated` in `translated/yor_all_eval_v1.csv` | 🟢 prepared; three exact repeated Yorùbá word glosses removed in the derived file only |

The source master `translated/yor_all_new.csv`, including both original Yorùbá columns, remains unchanged. The derived evaluation view contains the 500 standard IDs (125 per level) and excludes supplementary `low-en-500`; see `README.md` and the cleaning report for exact transformations. The mixed `question_yor` rendering is deferred in this first evaluation.

### Prompting setups (from PluraMath, §4.1 / Appendix E)
| Setup | Problem language | Reasoning language |
|---|---|---|
| **Base** | target (Yorùbá) | unrestricted; measure the language actually used |
| **Yorùbá-CoT** | target (Yorùbá) | Yorùbá (brief steps requested) |
| **English-CoT** | target (Yorùbá) | English (brief steps requested) |
| **Backtranslated** | English (via documented MT) | no separate language constraint; all prompt text is English |

Plus an **English baseline** as the high-resource reference, using Base-style and English-CoT-style instructions.

All six conditions are now implemented as explicit CLI options in the harness. Backtranslated condition requires a separately prepared `question_en_backtranslated` column. The shared completion cap is fixed at 8,192 tokens, the current maximum supported by LFM2.5-24B-A2B. Provider-specific reasoning-effort overrides are disabled to reduce hidden protocol differences.

**Run behavior:** `scripts/13_evaluate_zeroshot.py` reads `yor_all_eval_v1.csv`, selects the field required by the condition, and stores JSONL per dataset hash, condition, and model. `yo_backtranslated` fails clearly until `question_en_backtranslated` is added. All conditions use the same boxed-answer extraction and scoring path.

### Splits & settings
- Splits: `low` / `medium` / `high` / `top`, **125 each, 500 total**.
- `temperature=0.1`; no provider-specific reasoning-effort override is sent.
- Shared `max_completion_tokens=8192` to stay within the current LFM2.5-24B-A2B cap. Record truncations per response.
- Answer extraction: last `\boxed{}`.

### Metrics
- **Per level:** accuracy on low / medium / high / top.
- **Aggregate:** overall accuracy, **DW-ACC** = `(a_low + 2·a_medium + 4·a_high + 8·a_top) / 15`.
- **Reliability:** coverage `n`, `No \boxed{}` (extraction failures), truncated count.

---

## 3. Results matrix schema

One block **per (variant × prompting setup)**. Rows = models; columns = per-level + aggregates.

| Model | Low | Medium | High | Top | Overall | DW-ACC | n | No `\boxed{}` | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *(model key)* | — | — | — | — | — | — | — | — | — |

**Result blocks to fill:**

| # | Variant | Prompt | Status |
|---|---|---|---|
| R1 | Yorùbá number words | Base (`yo_base`) | ⬜ |
| R2 | Yorùbá number words | Yorùbá-CoT (`yo_cot`) | ⬜ |
| R3 | Yorùbá number words | English-CoT (`yo_en_cot`) | ⬜ |
| R4 | Backtranslated English (`yo_backtranslated`) | Base-style | ⬜ translation column pending |
| R5 | Original English | Base (`en_base`) | ⬜ |
| R6 | Original English | English-CoT (`en_cot`) | ⬜ |

At the full 500-item setting, this is six blocks per model: four Yorùbá-origin conditions (three presented in Yorùbá and one backtranslated to English) plus two English references. A full 12-model run would require up to 36,000 item-model-condition calls; smoke tests and staged pilots can use fewer models/items and must be labelled separately. Use a non-`main` `--run-tag` for smoke checks so they cannot be reused as full-run responses.

> A transposed view (levels as rows, models as columns) can be generated from the same results for slide use.

---

## 4. Results

No full benchmark results have been generated. Previous pilot outputs were deleted on 2026-10-16 at the user's request. A four-item gpt-oss-20b API smoke reached OpenRouter, but used a deliberately low 1,024-token cap and is stored separately under `smoke-20261017`; it is not research evidence.

---

## 5. Fine-tuning plan (`tiny-aya-yor-sft`)

- **Gate:** translated data must pass Yorùbá language-expert audit before training.
- **Base:** `CohereLabs/tiny-aya-l2-thinker`.
- **Objective:** supervise on Yorùbá reasoning traces (not just final answers).
- **Data:** expert-audited translated split(s); hold out questions for evaluation.
- **Questions to answer:**
  1. Do the model's reasoning traces **adapt to Yorùbá** (vs reasoning in English)?
  2. Does the fine-tuned model **beat prompted baselines** (same model, zero-shot)?
  3. Does it narrow the gap to high-resource (English) performance?

---

## 6. End-to-end research pipeline

```
0. Setup & sources        →  1. Translate (done)  →  2. Expert audit (gate)
      →  3. Prepare active Yorùbá number-word field  →  4. Freeze + validate benchmark
      →  5. Zero-shot prompting study (up to 12 models × 4 Yorùbá prompts + 2 English references)
      →  6. Fine-tune tiny-aya  →  7. Analysis  →  8. Write-up & release
```

| Phase | Description | Status |
|---|---|---|
| 0 | Download PolyMath EN (500) + AfriMGSM Yorùbá reference; environment | ✅ |
| 1 | LaTeX-safe translate PolyMath → Yorùbá (500) + DeepMath-103K | ✅ |
| 2 | **Yorùbá language-expert audit** — fluency, math terminology, and flagged translations | 🟡 gate |
| 3 | Prepare active `question_yor_num_words` field and optional backtranslation | 🟡 number-word view prepared; backtranslation script added |
| 4 | Freeze benchmark variants + automated LaTeX/format validation | ⬜ |
| 5 | Zero-shot study: up to 12 models × {Base, Yorùbá-CoT, English-CoT, Backtranslated} on number-word Yorùbá + 2 English references, full 500 | ⬜ harness updated; condition and roster smoke tests pending |
| 6 | Fine-tune `tiny-aya-l2-thinker` on audited Yorùbá; eval on held-out | 📋 |
| 7 | Analysis: prompting effect · numeral effect · SFT effect · reasoning-trace language | ⬜ |
| 8 | Paper/report, dataset + prompts + code release | ⬜ |

### Phase gates
- **Initial smoke/pilot:** may proceed with the prepared view, clearly labelled exploratory while Yorùbá expert review is pending.
- **Benchmark release/fine-tuning:** require expert sign-off on Yorùbá fluency, math terminology, and meaning preservation.
- **Phase 4 → 5:** frozen data + validated LaTeX; no source-file drift.
- **Phase 5 → 7:** full-coverage results (or documented sample size) before drawing conclusions.

---

## 7. Next actions

- [x] Register the 12-model roster on OpenRouter and replace the retiring DeepSeek Distill Llama endpoint
- [ ] Yorùbá expert audit of translated data (unblocks numeral pass + fine-tuning)
- [x] Clear prior pilot outputs to establish a fresh evaluation run
- [x] Repair the identified malformed decimal and math-number spans in `translated/yor_all_new.csv`
- [x] Update script 13 to load `yor_all_eval_v1.csv`, use `question_yor_num_words`, and isolate outputs by condition and dataset hash
- [x] Exclude `low-en-500` from the derived standard 500-question evaluation view
- [ ] Freeze benchmark v1.0 and re-run validation
- [ ] Pilot a small, stratified subset with representative models; label it exploratory
- [x] Confirm OpenRouter access with an isolated four-item smoke; prompt-condition smoke at the standard token cap remains pending
- [ ] Generate the backtranslation column with `scripts/18_backtranslate_yoruba_eval.py` before `yo_backtranslated`
- [ ] Run the 4 Yorùbá prompt conditions and 2 English references for selected models
- [ ] Fine-tune `tiny-aya-l2-thinker` on audited data
- [ ] English baseline runs
