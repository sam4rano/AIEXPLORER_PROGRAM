# Models to Evaluate — PluraMath Yorùbá

Living document tracking the model roster, the results schema, and the end-to-end research pipeline.
Status legend: ✅ done · 🟡 in progress · ⬜ not started · 📋 planned

---

## 1. Model roster

The fresh zero-shot comparison is capped at **20 distinct checkpoints**. Provider aliases and local/API routes for the same checkpoint count once. The planned split is 13 server-local open-weight candidates and seven OpenRouter models (one open-weight large model plus six closed-source models).

### 1a. Active 20-checkpoint roster

| # | Key | Checkpoint / API ID | Route | Current status |
|---:|---|---|---|---|
| 1 | `qwen3-4b` | `Qwen/Qwen3-4B` | COMA local, vLLM | Existing local smoke; launcher supports it |
| 2 | `qwen3-8b` | `Qwen/Qwen3-8B` | COMA local, vLLM | Launcher supports it; fresh smoke pending |
| 3 | `nanbeige4.3-3b` | `Nanbeige/Nanbeige4.3-3B` | COMA local, vLLM | 4B BF16; requires Nanbeige parser check; card lists English/Chinese |
| 4 | `minicpm5-15b-a2.5b` | `openbmb/MiniCPM5-15B-A2.5B-GGUF` (Q4_K_M) | COMA local, llama.cpp | 9.1 GB GGUF; needs llama.cpp runtime, not the current vLLM launcher |
| 5 | `nemotron-cascade-14b-thinking` | `nvidia/Nemotron-Cascade-14B-Thinking` | COMA local, vLLM | 14B BF16; card lists English/Arabic |
| 6 | `afriquegemma-4b` | `McGill-NLP/AfriqueGemma-4B` | COMA local, vLLM | Yorùbá is listed; base checkpoint, so instruction behavior needs review |
| 7 | `afriqueqwen3.5-9b-50langs` | `McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1` | COMA local, vLLM | 9B BF16; confirm Yorùbá coverage and parser support |
| 8 | `ministral3-14b-reasoning` | `mistralai/Ministral-3-14B-Reasoning-2512` | COMA local, vLLM | 14B BF16; `mistral` reasoning parser and `mistral_common` version check required |
| 9 | `gpt-oss-20b` | `openai/gpt-oss-20b` | COMA local, vLLM | Prior API smoke; local parser/server profile pending |
| 10 | `gemma4-31b` | `google/gemma-4-31B-it` | COMA local, vLLM | BF16 candidate; reasoning template configuration required |
| 11 | `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | COMA local, vLLM | 27B BF16; runtime/parser check pending |
| 12 | `qwen4-35b-a3b` | `Qwen/Qwen4-35B-A3B` | COMA local candidate, vLLM | BF16 checkpoint is tight at current memory settings; check FP8/runtime support |
| 13 | `sunflower-qwen3.5-9b` | `Sunbird/Sunflower-Qwen3.5-9B` | COMA local, vLLM | Yoruba listed as good-understanding; card reports Yoruba evaluation; FP8 profile is a candidate |
| 14 | `gpt-oss-120b` | `openai/gpt-oss-120b` | OpenRouter | Large open-weight comparison, routed through API as requested |
| 15 | `gemini-3.8-flash` | `google/gemini-3.8-flash` | OpenRouter | Requested Flash comparison |
| 16 | `gemini-4-hydrogen` | `google/gemini-4-hydrogen` | OpenRouter | Lower-cost newer Gemini comparison |
| 17 | `gpt-5.6-luna` | `openai/gpt-5.6-luna` | OpenRouter | Current GPT-5.6 Luna endpoint |
| 18 | `gpt-5.5` | `openai/gpt-5.5` | OpenRouter | Retained as the requested GPT-5.5 comparison |
| 19 | `claude-haiku-5.5` | `anthropic/claude-haiku-5.5` | OpenRouter | Current Haiku family comparison |
| 20 | `claude-sonnet-5.5` | `anthropic/claude-sonnet-5.5` | OpenRouter | Current Sonnet family comparison |

The source of truth is [`scripts/cluster/model_roster.json`](scripts/cluster/model_roster.json). A checkpoint counts once even if we later switch its serving route. The OpenAI “GPT Luna” entry resolves to the current `openai/gpt-5.6-luna` endpoint; GPT-5.5 remains the second OpenAI comparison. Gemini 3.8 Flash is paired with the lower-cost Gemini 4 Hydrogen endpoint. The two Afrique models are the strongest Yorùbá-matched local candidates in this roster.

Reviewed but not selected: `black-forest-labs/flung-8b` (English/Arabic language-flow model with a non-commercial license and a different serving path), `meta-llama/Meta-Llama-3-8B-Instruct` (older, gated, English-only baseline), and `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (no Yorùbá claim on its card; Nemotron Cascade is retained instead). LFM2.5 is removed per the user's request. `tiny-aya-l2-thinker` remains a separate later fine-tuning phase and is not counted among the 20 zero-shot checkpoints.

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

All six conditions are now implemented as explicit CLI options in the harness. Backtranslated condition requires a separately prepared `question_en_backtranslated` column. The shared completion cap is fixed at 8,192 tokens across models for comparable runs. Provider-specific reasoning-effort overrides are disabled to reduce hidden protocol differences.

**Run behavior:** `scripts/13_evaluate_zeroshot.py` reads `yor_all_eval_v1.csv`, selects the field required by the condition, and stores JSONL per dataset hash, condition, and model. `yo_backtranslated` fails clearly until `question_en_backtranslated` is added. All conditions use the same boxed-answer extraction and scoring path.

### Splits & settings
- Splits: `low` / `medium` / `high` / `top`, **125 each, 500 total**.
- `temperature=0.1`; no provider-specific reasoning-effort override is sent.
- Shared `max_completion_tokens=8192` across all models. Record truncations per response.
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

At the full 500-item setting, this is six blocks per model: four Yorùbá-origin conditions (three presented in Yorùbá and one backtranslated to English) plus two English references. A full 20-model run is up to 60,000 item-model-condition calls per variant; paired words+mixed evaluation can double that. Smoke tests and staged pilots should use fewer models/items and be labelled separately. Use a non-`main` `--run-tag` for smoke checks so they cannot be reused as full-run responses.

> A transposed view (levels as rows, models as columns) can be generated from the same results for slide use.

---

## 4. Results

The repository includes historical exploratory outputs: four-item OpenRouter smoke runs and 500-item runs using earlier prompts and 2,000–3,000 completion-token caps. Those large runs have substantial truncation/unboxed-answer counts and do not meet the current technical gate; do not treat them as benchmark evidence. The December GPT-OSS-20B smoke is also exploratory (four questions per variant), though its outputs were complete and paired.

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
      →  5. Zero-shot prompting study (up to 20 models × 4 Yorùbá prompts + 2 English references)
      →  6. Fine-tune tiny-aya  →  7. Analysis  →  8. Write-up & release
```

| Phase | Description | Status |
|---|---|---|
| 0 | Download PolyMath EN (500) + AfriMGSM Yorùbá reference; environment | ✅ |
| 1 | LaTeX-safe translate PolyMath → Yorùbá (500) + DeepMath-103K | ✅ |
| 2 | **Yorùbá language-expert audit** — fluency, math terminology, and flagged translations | 🟡 gate |
| 3 | Prepare active `question_yor_num_words` field and optional backtranslation | 🟡 number-word view prepared; backtranslation script added |
| 4 | Freeze benchmark variants + automated LaTeX/format validation | ⬜ |
| 5 | Zero-shot study: up to 20 models × {Base, Yorùbá-CoT, English-CoT, Backtranslated} on number-word Yorùbá + 2 English references, full 500 | ⬜ local preflight pending on COMA; then staged model smokes |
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

- [x] Curate a 20-checkpoint roster with local and OpenRouter routes
- [ ] Run the local metadata/runtime preflight on COMA; do not download weights until the candidate passes review
- [ ] Smoke local checkpoints one at a time and add model-specific launcher profiles only after a clean server startup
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
