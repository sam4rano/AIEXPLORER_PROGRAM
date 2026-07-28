#!/usr/bin/env python3
"""Validate translated LaTeX in PolyMath Yoruba CSV files.

Checks:
  1. Balanced $, $$, \( \), \[ \] delimiters
  2. Translated LaTeX commands (e.g., \bẹrẹ instead of \begin)
  3. Broken/extra spaces inside math mode
  4. Cross-reference with English source for modified LaTeX
  5. Side-by-side diff of LaTeX fragments

Outputs:
  - Terminal summary
  - Detailed JSON report saved to translated/validation_report.json
"""

import csv
import json
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
TRANSLATED_DIR = PARENT_DIR

LA_TEX_CMDS = {
    "begin", "end", "frac", "sqrt", "boxed", "text", "textbf", "textit",
    "alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda",
    "mu", "pi", "sigma", "omega", "phi", "psi", "rho", "tau", "eta",
    "sin", "cos", "tan", "log", "ln", "lim", "int", "sum", "prod",
    "left", "right", "overline", "overrightarrow", "underline",
    "triangle", "angle", "square", "diamond", "circ", "cdot",
    "ldots", "cdots", "vdots", "ddots", "geq", "leq", "neq",
    "subset", "subseteq", "supset", "supseteq", "mathbb", "mathcal",
    "mathbf", "mathit", "mathrm", "infty", "partial", "nabla",
    "forall", "exists", "in", "notin", "to", "mapsto", "implies",
    "iff", "times", "div", "pm", "mp", "oplus", "otimes",
    "choose", "binom", "pmatrix", "bmatrix", "vmatrix", "matrix",
    "cases", "aligned", "gathered", "split", "align", "equation",
    "substack", "operatorname", "textstyle", "displaystyle",
    "cos", "sin", "tan", "csc", "sec", "cot", "arcsin", "arccos", "arctan",
    "mid", "parallel", "perp", "sim", "approx", "equiv", "cong",
    "cup", "cap", "subseteq", "supseteq", "subset", "supset",
    "setminus", "emptyset", "varnothing", "in", "ni",
    "overrightarrow", "overleftarrow", "overleftrightarrow",
    "underbrace", "overbrace", "widetilde", "widehat",
    "bar", "hat", "vec", "dot", "ddot", "tilde",
}


def extract_math_spans(text: str) -> list[tuple[str, int, int]]:
    """Extract all math-mode spans: $...$, $$...$$, \(...\), \[...\].
    Returns list of (content, start, end) tuples."""
    spans = []
    # Display math: $$...$$ and \[...\]
    for pattern in [r"\$\$(.+?)\$\$", r"\\\[(.+?)\\\]"]:
        for m in re.finditer(pattern, text, re.DOTALL):
            spans.append((m.group(1), m.start(), m.end()))
    # Inline math: $...$ (not $$) and \(...\)
    dollars = list(re.finditer(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", text))
    parens = list(re.finditer(r"\\\((.+?)\\\)", text))
    for m in dollars + parens:
        spans.append((m.group(1), m.start(), m.end()))
    spans.sort(key=lambda x: x[1])
    return spans


def count_delimiter_issues(text: str) -> list[str]:
    """Check for unbalanced delimiters."""
    issues = []
    # Single dollar signs
    single_dollar = len(re.findall(r"(?<!\$)\$(?!\$)", text))
    if single_dollar % 2 != 0:
        issues.append(f"Odd number of single $: {single_dollar}")
    # Double dollar signs
    double_dollar = len(re.findall(r"\$\$", text))
    if double_dollar % 2 != 0:
        issues.append(f"Odd number of $$: {double_dollar}")
    # \( and \)
    open_paren = len(re.findall(r"\\\(", text))
    close_paren = len(re.findall(r"\\\)", text))
    if open_paren != close_paren:
        issues.append(f"Mismatched \\( ({open_paren}) and \\) ({close_paren})")
    # \[ and \]
    open_bracket = len(re.findall(r"\\\[", text))
    close_bracket = len(re.findall(r"\\\]", text))
    if open_bracket != close_bracket:
        issues.append(f"Mismatched \\[ ({open_bracket}) and \\] ({close_bracket})")
    # Unescaped braces
    open_brace = text.count("{")
    close_brace = text.count("}")
    if open_brace != close_brace:
        issues.append(f"Unbalanced braces: {{{open_brace}}} vs {{{close_brace}}}")
    return issues


def check_translated_commands(text: str) -> list[str]:
    """Check for LaTeX commands that appear to have been translated."""
    issues = []
    # Find all LaTeX command patterns: backslash followed by word characters
    commands = set(re.findall(r"\\([a-zA-Z]+)", text))
    # Check for commands that look like they were translated (contain non-ASCII)
    for cmd in commands:
        if any(ord(c) > 127 for c in cmd):
            issues.append(f"Translated command: \\{cmd}")
    # Check for "bẹrẹ" (begin in Yoruba) and "opin" (end in Yoruba)
    if re.search(r"\\bẹrẹ", text):
        issues.append("Found \\bẹrẹ (translated \\begin)")
    if re.search(r"\\opin", text):
        issues.append("Found \\opin (translated \\end)")
    if re.search(r"\\awọn", text):
        issues.append("Found \\awọn (translated command)")
    if re.search(r"\\ipari", text):
        issues.append("Found \\ipari (translated command)")
    return issues


def check_spacing_in_math(text: str) -> list[str]:
    """Check for bad spacing inside math mode."""
    issues = []
    # Space after opening $
    for m in re.finditer(r"\$\s+\\", text):
        issues.append(f"Space after $: '...{text[m.start():m.start()+20]}...'")
    # Space before closing $
    for m in re.finditer(r"\\\s+\$", text):
        issues.append(f"Space before $: '...{text[max(0,m.start()-15):m.end()]}...'")
    return issues


def extract_latex_fragments(text: str) -> set[str]:
    """Extract all LaTeX command usages for comparison."""
    frags = set()
    for m in re.finditer(r"\\([a-zA-Z]+)", text):
        frags.add(m.group(0))
    return frags


def validate_file(translated_csv: Path, english_csv: Path) -> dict:
    """Validate one translated CSV against its English source."""
    rows_en = {}
    with open(english_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_en[row["id"]] = row["question"]

    results = {
        "file": str(translated_csv.name),
        "total_rows": 0,
        "rows_with_issues": 0,
        "delimiter_issues": 0,
        "translated_commands": 0,
        "spacing_issues": 0,
        "latex_mismatch": 0,
        "details": [],
    }

    with open(translated_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results["total_rows"] += 1
            yor_text = row.get("question_yor", row.get("question", ""))
            en_text = rows_en.get(row["id"], "")
            row_issues = []

            # 1. Delimiter checks
            delim = count_delimiter_issues(yor_text)
            if delim:
                row_issues.extend(delim)
                results["delimiter_issues"] += len(delim)

            # 2. Translated commands
            trans_cmds = check_translated_commands(yor_text)
            if trans_cmds:
                row_issues.extend(trans_cmds)
                results["translated_commands"] += len(trans_cmds)

            # 3. Spacing in math
            spacing = check_spacing_in_math(yor_text)
            if spacing:
                row_issues.extend(spacing)
                results["spacing_issues"] += len(spacing)

            # 4. Cross-reference LaTeX commands with English source
            if en_text:
                en_latex = extract_latex_fragments(en_text)
                yor_latex = extract_latex_fragments(yor_text)
                # Commands in English but not in Yoruba (deleted)
                missing = en_latex - yor_latex
                # Commands in Yoruba but not in English (added/corrupted)
                extra = yor_latex - en_latex
                if missing or extra:
                    mismatch_info = []
                    if missing:
                        mismatch_info.append(f"Missing LaTeX: {', '.join(sorted(missing))}")
                    if extra:
                        mismatch_info.append(f"Extra/corrupted LaTeX: {', '.join(sorted(extra))}")
                    row_issues.extend(mismatch_info)
                    results["latex_mismatch"] += len(mismatch_info)

            if row_issues:
                results["rows_with_issues"] += 1
                results["details"].append({
                    "id": row["id"],
                    "issues": row_issues,
                    "question_yor_preview": yor_text[:150] + ("..." if len(yor_text) > 150 else ""),
                    "question_en_preview": en_text[:150] + ("..." if len(en_text) > 150 else "") if en_text else "",
                })

    return results


def main():
    splits = ["top", "high", "medium", "low"]
    all_results = []
    grand_total_issues = 0

    for split in splits:
        yor_csv = TRANSLATED_DIR / f"polymath_yor_{split}.csv"
        en_csv = PARENT_DIR / f"polymath_en_{split}.csv"

        if not yor_csv.exists():
            print(f"SKIP {split}: {yor_csv} not found")
            continue

        print(f"\n{'='*60}")
        print(f"Validating: {yor_csv.name}")
        print(f"{'='*60}")

        result = validate_file(yor_csv, en_csv)
        all_results.append(result)

        n = result["total_rows"]
        bad = result["rows_with_issues"]
        print(f"  Total rows: {n}")
        print(f"  Rows with issues: {bad} ({bad*100/n:.1f}%)" if n else "  Rows with issues: 0")
        print(f"  Delimiter issues: {result['delimiter_issues']}")
        print(f"  Translated commands: {result['translated_commands']}")
        print(f"  Spacing issues: {result['spacing_issues']}")
        print(f"  LaTeX mismatches: {result['latex_mismatch']}")

        grand_total_issues += bad

        # Show first few issues
        if result["details"]:
            print(f"\n  Sample issues:")
            for detail in result["details"][:5]:
                print(f"    [{detail['id']}]")
                for issue in detail["issues"]:
                    print(f"      - {issue}")

    # Save JSON report
    report_path = TRANSLATED_DIR / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nFull report saved to: {report_path}")

    print(f"\n{'='*60}")
    print(f"GRAND TOTAL: {grand_total_issues} rows with issues across {len(all_results)} files")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
