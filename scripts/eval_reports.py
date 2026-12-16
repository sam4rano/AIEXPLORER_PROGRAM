"""Export auditable evaluation tables without spreadsheet formula execution."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from math_protocol import SETTINGS, SCORER_VERSION
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

LEVELS = ('low', 'medium', 'high', 'top')
WEIGHTS = (1, 2, 4, 8)


def safe(value):
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        value = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', value)
        if value.startswith(('=', '+', '-', '@', '\t', '\r')):
            value = "'" + value
    return value


def table(folder, name, rows, columns):
    with (folder / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows([safe(r.get(c)) for c in columns] for r in rows)


def workbook(folder, tables):
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows, columns in tables:
        table(folder, name, rows, columns)
        ws = wb.create_sheet(name)
        ws.append(columns)
        for row in rows:
            ws.append([safe(row.get(c))[:32767] if isinstance(safe(row.get(c)), str)
                       else safe(row.get(c)) for c in columns])
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 30
        for cell in ws[1]:
            cell.fill = PatternFill('solid', fgColor='17365D')
            cell.font = Font(color='FFFFFF', bold=True)
        for i, col in enumerate(columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = 60 if col in ('prompt', 'response', 'reasoning') else 24
        for cells in ws.iter_rows(min_row=2):
            for cell in cells:
                cell.alignment = Alignment(vertical='top', wrap_text=True)
            ws.row_dimensions[cells[0].row].height = 45
    temp = folder / 'evaluation.tmp.xlsx'
    wb.save(temp)
    temp.replace(folder / 'evaluation.xlsx')


def export_reports(folder, records, expected):
    folder = Path(folder)
    groups = defaultdict(list)
    for r in records:
        groups[(r['model_key'], r['data_variant'], r['condition'])].append(r)
    summary, levels = [], []
    for (model, variant, condition), rows in groups.items():
        base = dict(model=model, variant=variant, condition=condition, scorer=SCORER_VERSION)
        per_level = []
        for level in LEVELS:
            subset = [r for r in rows if r['split'] == level]
            valid = [r for r in subset if not r.get('error')]
            scored = [r for r in valid if r.get('extracted') is not None]
            correct = sum(bool(r.get('correct')) for r in valid)
            acc = 100 * correct / len(valid) if valid else None
            per_level.append(acc)
            levels.append(dict(base, level=level, attempted=len(subset), valid_responses=len(valid),
                scored_answers=len(scored), no_box=len(valid)-len(scored),
                truncated=sum(r.get("truncated", False) for r in valid), api_errors=len(subset)-len(valid), accuracy_pct=acc,
                accuracy_scored_pct=100*sum(bool(r.get('correct')) for r in scored)/len(scored) if scored else None,
                answer_coverage_pct=100*len(scored)/len(valid) if valid else None))
        valid = [r for r in rows if not r.get('error')]
        scored = [r for r in valid if r.get('extracted') is not None]
        summary.append(dict(base, expected=expected, attempted=len(rows),
            missing=max(0, expected-len(rows)), errors=sum(bool(r.get('error')) for r in rows),
            no_box=sum(not r.get('error') and r.get('extracted') is None for r in rows),
            truncated=sum(r.get('finish_reason') == 'length' for r in rows),
            valid_responses=len(valid), scored_answers=len(scored),
            answer_coverage_pct=100*len(scored)/len(valid) if valid else None,
            accuracy_scored_pct=100*sum(bool(r.get('correct')) for r in scored)/len(scored) if scored else None,
            accuracy_pct=100*sum(bool(r.get('correct')) for r in valid)/len(valid) if valid else None,
            dw_accuracy_pct=sum(w*a for w,a in zip(WEIGHTS,per_level))/15 if all(a is not None for a in per_level) else None,
            latency_total_s=sum(r.get('latency_s',0) for r in rows),
            completion_tokens=sum((r.get('usage') or {}).get('completion_tokens',0) or 0 for r in rows)))
    records = sorted(records, key=lambda r:(r['model_key'],r['split'],r['id']))
    columns = list(dict.fromkeys(k for r in records for k in r))
    notes = [dict(note='Attempted requests, API errors, valid responses and scored answers are reported separately. Missing questions are reported separately; partial runs are not full-benchmark scores.'),
             dict(note='accuracy_pct excludes API errors but counts valid responses without a boxed answer as incorrect. accuracy_scored_pct uses only responses with an extracted boxed answer; answer_coverage_pct reports the share with a boxed answer.'),
             dict(note='Latency total sums request durations and is not concurrent wall-clock runtime.'),
             dict(note='Excel cells over 32,767 characters are clipped. CSV and raw JSONL retain full text. Formula-like text is escaped for spreadsheet safety.'),
             dict(note='The scorer compares the final box using normalized text and scalar numbers. Length finishes count even when a box was extracted. Review reasoning, language and symbolic equivalence separately.')]
    workbook(folder, [('Summary',summary,list(summary[0]) if summary else ['model']),
                       ('By_level',levels,list(levels[0]) if levels else ['level']),
                       ('Predictions',records,columns),('Notes',notes,['note'])])
    print(f'Reports: {folder / "evaluation.xlsx"} and CSV tables', flush=True)


def export_paired(folder, words_records, mixed_records):
    """Compare only the current invocation's validated, rescored records."""
    words, mixed = ({(r["model_key"], r["id"]): r for r in records}
                    for records in (words_records, mixed_records))
    if words.keys() != mixed.keys():
        raise ValueError("Model and item IDs differ across variants")
    paired = []
    for key in sorted(words):
        a, b = words[key], mixed[key]
        if any(a.get(k) != b.get(k) for k in SETTINGS + ("expected_answer", "split", "sample_limit")):
            raise ValueError(f"Paired settings, label or level mismatch: {key}")
        paired.append(dict(model=key[0], id=key[1], level=a["split"],
            prompt_group="identical" if a["prompt"] == b["prompt"] else "changed",
            words_correct=a["correct"], mixed_correct=b["correct"],
            words_answer=a["extracted"], mixed_answer=b["extracted"],
            words_truncated=a["truncated"], mixed_truncated=b["truncated"],
            words_error=a.get("error"), mixed_error=b.get("error")))
    folder.mkdir(parents=True, exist_ok=True)
    aggregates = []
    for model in sorted({r["model"] for r in paired}):
        for group in ("all", "changed", "identical"):
            for level in ("all", *LEVELS):
                subset = [r for r in paired if r["model"] == model
                          and (group == "all" or r["prompt_group"] == group)
                          and (level == "all" or r["level"] == level)]
                complete = [r for r in subset if not r["words_error"] and not r["mixed_error"]]
                n = len(complete)
                words_ok = sum(r["words_correct"] for r in complete)
                mixed_ok = sum(r["mixed_correct"] for r in complete)
                both = sum(r["words_correct"] and r["mixed_correct"] for r in complete)
                aggregates.append(dict(model=model, scorer=SCORER_VERSION, prompt_group=group,
                    level=level, attempted_pairs=len(subset), paired_questions=n,
                    pairs_with_request_error=len(subset)-n,
                    words_accuracy_pct=100*words_ok/n if n else None,
                    mixed_accuracy_pct=100*mixed_ok/n if n else None,
                    mixed_minus_words_pp=100*(mixed_ok-words_ok)/n if n else None,
                    both_correct=both, words_only_correct=words_ok-both,
                    mixed_only_correct=mixed_ok-both, both_incorrect=n-words_ok-mixed_ok+both))
    workbook(folder, [('Paired_summary', aggregates, list(aggregates[0])),
                      ('Paired_comparison', paired, list(paired[0]))])
    print(f'Paired comparison: {folder / "evaluation.xlsx"}', flush=True)
