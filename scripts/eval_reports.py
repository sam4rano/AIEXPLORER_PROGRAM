"""Export auditable evaluation tables without spreadsheet formula execution."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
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
        base = dict(model=model, variant=variant, condition=condition)
        per_level = []
        for level in LEVELS:
            subset = [r for r in rows if r['split'] == level]
            valid = [r for r in subset if not r.get('error')]
            scored = [r for r in valid if r.get('extracted') is not None]
            correct = sum(bool(r.get('correct')) for r in valid)
            acc = 100 * correct / len(valid) if valid else None
            per_level.append(acc)
            levels.append(dict(base, level=level, attempted=len(subset), valid_responses=len(valid),
                scored_answers=len(scored), api_errors=len(subset)-len(valid), accuracy_pct=acc,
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
             dict(note='Exact-match scoring follows the evaluator; mathematical equivalence, requested-language compliance and reasoning quality are not independently graded.')]
    workbook(folder, [('Summary',summary,list(summary[0]) if summary else ['model']),
                       ('By_level',levels,list(levels[0]) if levels else ['level']),
                       ('Predictions',records,columns),('Notes',notes,['note'])])
    print(f'Reports: {folder / "evaluation.xlsx"} and CSV tables', flush=True)


def export_paired(root, tag, condition):
    variants = {}
    for variant in ('yor_num_words_v1','yor_num_mixed_v1'):
        paths = list(Path(root).glob(f'{variant}/*/{tag}/{condition}/summary.json'))
        if len(paths) != 1:
            raise ValueError(f'Expected one dataset snapshot for {variant}/{tag}/{condition}; found {len(paths)}')
        rows = {}
        for p in paths[0].parent.glob('*.jsonl'):
            for line in p.open(encoding='utf-8'):
                if line.strip():
                    r = json.loads(line)
                    rows[(r['model_key'], r['id'])] = r
        variants[variant] = rows
    words, mixed = variants.values()
    paired = []
    for key in sorted(words.keys() | mixed.keys()):
        a,b = words.get(key), mixed.get(key)
        if a and b and (a['expected_answer'] != b['expected_answer'] or a['split'] != b['split']):
            raise ValueError(f'Paired label/level mismatch: {key}')
        paired.append(dict(model=key[0], id=key[1], level=(a or b)['split'],
            words_correct=a.get('correct') if a else None, mixed_correct=b.get('correct') if b else None,
            words_answer=a.get('extracted') if a else None, mixed_answer=b.get('extracted') if b else None,
            words_error=a.get('error') if a else 'missing', mixed_error=b.get('error') if b else 'missing'))
    folder = Path(root)/'paired_reports'/tag/condition
    folder.mkdir(parents=True, exist_ok=True)
    aggregates = []
    for model in sorted({r['model'] for r in paired}):
        subset = [r for r in paired if r['model'] == model]
        complete = [r for r in subset if r['words_correct'] is not None and r['mixed_correct'] is not None]
        aggregates.append(dict(model=model, paired_questions=len(complete),
            unpaired_questions=len(subset)-len(complete),
            both_correct=sum(bool(r['words_correct']) and bool(r['mixed_correct']) for r in complete),
            words_only_correct=sum(bool(r['words_correct']) and not r['mixed_correct'] for r in complete),
            mixed_only_correct=sum(bool(r['mixed_correct']) and not r['words_correct'] for r in complete),
            both_incorrect=sum(not r['words_correct'] and not r['mixed_correct'] for r in complete)))
    workbook(folder,[('Paired_summary', aggregates, list(aggregates[0]) if aggregates else ['model']),
                     ('Paired_comparison',paired,list(paired[0]) if paired else ['model'])])
    print(f'Paired comparison: {folder / "evaluation.xlsx"}', flush=True)
