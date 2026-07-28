# PluraMath Yoruba Translation Pipeline

Translating the English PolyMath dataset to Yoruba for the PluraMath multilingual math benchmark.

## Approach

The key challenge is that math problems contain LaTeX (`$...$`, `\frac`, `\triangle`, etc.) which must be preserved exactly, while the surrounding English text must be translated fluently to Yoruba.

### What we tried

| Method | LaTeX Preservation | Yoruba Quality | Verdict |
|--------|-------------------|----------------|---------|
| Google Translate free (`deep-translator`) | Poor — corrupted `\begin` → `\bẹrẹ`, `\end` → `\opin`, inserted spaces in math mode | Good | Good Yoruba, broken LaTeX |
| Gemini API (`gemini-2.0-flash`) | N/A | N/A | Free tier quota exhausted |
| HF Gemma-3-27b (serverless) | Excellent — all commands intact | Poor — unnatural "Yoruba-shaped" text | Good LaTeX, bad Yoruba |
| HF Qwen2.5-72B (serverless) | Good — mostly intact | Poor — gibberish or English fallback | Same issue |

### What worked: **Google Translate + LaTeX Restoration**

The final pipeline combines the strengths of both approaches:

```
English Source ──┬──> Google Translate ──> Fluent Yoruba (broken LaTeX)
                 │
                 └──> Extract LaTeX spans ──> Pristine LaTeX
                                     │
                                     ▼
                          ┌─────────────────────┐
                          │  LaTeX Restoration   │
                          │  (07_restore_latex)  │
                          └─────────────────────┘
                                     │
                                     ▼
                          Fluent Yoruba + Correct LaTeX
```

**Why this works:** LaTeX math expressions (`$x^2$`, `\frac{1}{2}`, etc.) are language-independent. By extracting them from the English source and transplanting them into the Google-translated Yoruba at the corresponding positions, we get fluent Yoruba with mathematically correct notation.

## Scripts

| Script | Purpose |
|--------|---------|
| `01_download_datasets.py` | Download PolyMath EN and AfriMGSM Yoruba from HuggingFace Hub |
| `02_convert_to_csv.py` | Convert Arrow datasets to CSV |
| `03_translate_polymath_to_yoruba.py` | Google Translate pass (generates first translation) |
| `04_translate_with_hf.py` | HuggingFace model translation (not used in final pipeline) |
| `05_validate_latex.py` | Check balanced `$` delimiters, translated commands, LaTeX mismatches |
| `06_evaluate_models.py` | Run first question per difficulty through LLMs with `\boxed{}` prompt |
| `07_restore_latex.py` | **Key script** — copy LaTeX from English source into Google-translated Yoruba |

## Step-by-step Process

### Phase 1: Translation

```bash
# 1. Download datasets
python scripts/01_download_datasets.py

# 2. Convert to CSV
python scripts/02_convert_to_csv.py

# 3. Google Translate English → Yoruba (first pass)
python scripts/03_translate_polymath_to_yoruba.py

# 4. Restore LaTeX from English sources
python scripts/07_restore_latex.py
```

Output: `polymath_yor_{top,high,medium,low}.csv` with columns:
- `id` — original PolyMath ID
- `question` — English source text
- `question_yor` — Yoruba translation with corrected LaTeX
- `answer` — numeric/LaTeX answer (unchanged)

### Phase 2: Translation Check

```bash
# Validate LaTeX integrity
python scripts/05_validate_latex.py
```

This checks each row for:
- Unbalanced `$`, `$$`, `\(\)`, `\[\]` delimiters
- Translated LaTeX commands (e.g., `\begin` → `\bẹrẹ`)
- Bad spacing inside math mode
- LaTeX commands missing from or added to the translation

Results saved to `validation_report.json`.

### Phase 3: Reasoning Proof-of-Concept

```bash
# Evaluate first question per difficulty with base prompt
python scripts/06_evaluate_models.py --model hf

# English baseline
python scripts/06_evaluate_models.py --model hf --en

# All available backends (needs API keys in .env)
python scripts/06_evaluate_models.py --all
```

Supported backends: `openai` (GPT-4o, o3-mini), `gemini`, `claude`, `hf` (Qwen, Gemma).

Prompt format:
```
{question}

Ṣe akiyesi: Jọwọ fi idahun ikẹhin sinu $\boxed{}$
```

### Phase 4 (Optional): Instruction-Tuning Comparison

Compare prompting vs instruction-tuning using [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) translated math instructions.

## Validation Results (After Restoration)

| Split | Rows | Rows with Issues | Translated Commands |
|-------|------|-----------------|-------------------|
| top | 125 | 66 (52.8%) | 0 |
| high | 125 | 92 (73.6%) | 0 |
| medium | 125 | 13 (10.4%) | 0 |
| low | 125 | 27 (21.6%) | 0 |

**Before restoration**: 13 translated commands in medium alone (`\bẹrẹ`, `\opin`, etc.).
**After restoration**: 0 translated commands across all splits.

Remaining issues are mostly `$` delimiters from currency symbols (`$2`, `$80,000`), which are ambiguous with LaTeX inline math. These should be addressed during native speaker review.

## Environment Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r scripts/requirements.txt
```

Create `.env` with API keys:
```
HF_TOKEN=hf_...           # HuggingFace (required for evaluation)
GEMINI_API_KEY=...        # (optional)
OPENAI_API_KEY=sk-...     # (optional)
ANTHROPIC_API_KEY=sk-...  # (optional)
```

## Data Sources

- [PolyMath (English)](https://huggingface.co/datasets/Qwen/PolyMath) — 500 questions across 4 difficulty levels
- [PluraMath](https://arxiv.org/abs/2607.05992) — Multilingual benchmark paper (Appendix B for stakeholder instructions)
- [AfriMGSM (Yoruba test)](https://huggingface.co/datasets/masakhane/afrimgsm) — 250 Yoruba math problems for reference
