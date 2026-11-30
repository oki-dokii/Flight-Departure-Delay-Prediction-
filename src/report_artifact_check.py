"""Check registered PDF numeric claims against small, committed CSV artifacts.

No model imports, fitting, flight records or holdout inputs. Protocol constants and
figure pixels are outside the numeric claim manifest's explicitly documented scope.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'Pilot', 'Full-development validation', 'Held-out test'}


def check_fixed_200k_table(text, root=ROOT):
    """Check the generated primary table against its independently verified CSV."""
    source = root / 'results/g1_200k/final_preparation/validation/results_summary.csv'
    if not source.exists():
        return False
    with source.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    labels = {'adaboost': 'AdaBoost', 'catboost': 'CatBoost', 'decision_tree': 'Decision Tree',
              'gradient_boosting': 'Gradient Boosting', 'lightgbm': 'LightGBM', 'majority': 'Majority',
              'pca_rf': 'PCA + Random Forest', 'pca_rf_control': 'Matched no-PCA forest',
              'random_forest': 'Random Forest', 'xgboost': 'XGBoost'}
    keyed = {(r['model'], int(r['checkpoint_minutes'])): r for r in rows}
    if len(rows) != 20 or set(keyed) != {(m, cp) for m in labels for cp in (360, 60)}:
        return False
    region = normalize(text)
    start, end = 'G1 development validation on 200,000 flights', 'Full-development benchmark progress'
    if start not in region or end not in region.split(start, 1)[1]:
        return False
    region = region.split(start, 1)[1].split(end, 1)[0]
    for model, label in labels.items():
        cells = []
        for cp in (360, 60):
            row = keyed[model, cp]
            for metric in ('roc_auc', 'pr_auc'):
                mean, spread = float(row[metric + '_mean']), float(row[metric + '_std'])
                if not (0 <= mean <= 1 and 0 <= spread <= 1):
                    return False
                cells.append(f'{mean:.3f} ± {spread:.3f}')
        expected = label + ' ' + ' '.join(cells)
        if normalize(expected) not in region:
            return False
    return True


def check_final_test_table(text, root=ROOT):
    """Check all 40 displayed test metrics and support against final artifacts."""
    folder = root / 'results/g1_200k/final_evaluation'
    receipt = json.loads((folder / 'completion.json').read_text())
    run = json.loads((folder / 'run.json').read_text())
    with (folder / 'test_scores.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    labels = {'adaboost': 'AdaBoost', 'catboost': 'CatBoost', 'decision_tree': 'Decision Tree',
              'gradient_boosting': 'Gradient Boosting', 'lightgbm': 'LightGBM', 'majority': 'Majority',
              'pca_rf': 'PCA + Random Forest', 'pca_rf_control': 'Matched no-PCA forest',
              'random_forest': 'Random Forest', 'xgboost': 'XGBoost'}
    keyed = {(r['model'], int(r['checkpoint_minutes'])): r for r in rows}
    if (not receipt['final_evaluation_executed'] or not receipt['independent_rebuild_passed']
            or len(rows) != 20 or set(keyed) != {(m, cp) for m in labels for cp in (360, 60)}
            or any(int(r['rows']) != receipt['eligible_test_count'] for r in rows)
            or run['eligible_flights'] != receipt['eligible_test_count']):
        return False
    region = normalize(text)
    start, end = 'Final held-out evaluation', 'Extra analysis'
    if start not in region or end not in region.split(start, 1)[1]:
        return False
    region = region.split(start, 1)[1].split(end, 1)[0]
    for model, label in labels.items():
        values = [float(keyed[model, cp][metric]) for cp in (360, 60)
                  for metric in ('test_roc_auc', 'test_pr_auc')]
        if any(not 0 <= v <= 1 for v in values):
            return False
        if normalize(label + ' ' + ' '.join(f'{v:.4f}' for v in values)) not in region:
            return False
    return (f"{receipt['eligible_test_count']:,}" in region
            and f"{receipt['training_rows']:,}" in region)


def artifact_path(root, relative):
    path = (root / relative).resolve()
    allowed = [root / 'reports/tables', root / 'reports/p5_phase_b_pilot']
    weather_summary = (root / 'reports/weather_v2/mapping_summary.csv').resolve()
    if path.suffix != '.csv' or not (path == weather_summary or any(path.is_relative_to(p.resolve()) for p in allowed)):
        raise ValueError(f'Not an approved report CSV: {relative}')
    return path


def expected_value(spec, root):
    path = artifact_path(root, spec['csv'])
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if all(r.get(k) == str(v) for k, v in spec.get('where', {}).items())]
    if not rows:
        raise ValueError(f'Empty selector: {spec}')
    op = spec.get('op', 'single')
    if op == 'count':
        value = len(rows)
    else:
        values = [float(r[spec['column']]) for r in rows]
        if op == 'single':
            if len(values) != 1:
                raise ValueError(f'Nonunique selector: {spec}')
            value = values[0]
        elif op == 'mean':
            value = fmean(values)
        elif op == 'sum':
            value = sum(values)
        elif op == 'min':
            value = min(values)
        elif op == 'max':
            value = max(values)
        elif op == 'ratio':
            value = sum(values) / sum(float(r[spec['denominator']]) for r in rows)
        else:
            raise ValueError(f'Unknown aggregation: {op}')
    return format(value * spec.get('scale', 1), spec.get('format', '.4f'))


def normalize(text):
    text = re.sub(r'(?<=[a-z])-\n(?=[a-z])', '', text)
    text = re.sub(r'\s*±\s*', ' ± ', text)
    return re.sub(r'\s+', ' ', text.replace('\u2212', '-').replace('\u2013', '-').replace('\u00ad', ''))


def check_claims(text, claims, root=ROOT):
    text = normalize(text)
    results = []
    for claim in claims:
        if claim['label'] not in LABELS or claim['label'] == 'Held-out test':
            raise ValueError('Numeric claims must have a development evidence label')
        region = text
        if 'start' in claim:
            if claim['start'] not in region or claim['end'] not in region.split(claim['start'], 1)[1]:
                region = ''
            else:
                region = region.split(claim['start'], 1)[1].split(claim['end'], 1)[0]
        matches = list(re.finditer(claim['pattern'], region))
        if len(matches) != 1:
            results.append(dict(claim=claim['id'], label=claim['label'], value='', expected='', actual='', status='missing_claim' if not matches else 'ambiguous_claim'))
            continue
        for i, spec in enumerate(claim['values'], 1):
            expected = expected_value(spec, root)
            for match in matches:
                actual = match.group(f'v{i}').replace(',', '')
                results.append(dict(claim=claim['id'], label=claim['label'], value=str(i),
                                    expected=expected, actual=actual,
                                    status='pass' if actual == expected.replace(',', '') else 'mismatch'))
    return results


def check_blank_cells(tex, text):
    # Check both source structure and extracted rendered table. Never inspect test data.
    integrated = 'Model & Checkpoint & ROC-AUC & AP & ROC-AUC & AP' in tex
    source_header, rendered_header, end = (
        ('Model & Checkpoint & ROC-AUC & AP & ROC-AUC & AP',
         'Model Checkpoint ROC-AUC AP ROC-AUC AP', 'Full-development validation values')
        if integrated else ('Model & Checkpoint & Val ROC-AUC', 'Test PR-AUC', 'Validation cells')
    )
    if source_header not in tex or rendered_header not in normalize(text):
        return False
    table = tex.split(source_header, 1)[1].split(r'\bottomrule', 1)[0]
    rows = [line.strip().rstrip('\\').split('&') for line in table.splitlines() if '&' in line]
    if len(rows) != 20 or any(len(row) != 6 or any(c.strip() for c in row[4:]) for row in rows):
        return False
    models = ['Majority', 'G0 decision tree' if integrated else 'Decision Tree',
              'Random Forest', 'G0 logistic (no PCA)' if integrated else 'Logistic (no PCA)',
              'PCA + logistic', 'AdaBoost', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']
    if {(r[0].strip(), r[1].strip()) for r in rows} != {(m, h) for m in models for h in ('6h', '1h')}:
        return False
    expected = ' '.join(' '.join(c.strip() for c in row[:4]) for row in rows)
    expected = expected.replace(r'\(', '').replace(r'\)', '').replace(r'\pm', ' ± ')
    after_header = normalize(text).split(rendered_header, 1)[1]
    if end not in after_header:
        return False
    rendered = after_header.split(end, 1)[0].strip()
    # PDF extraction sometimes inserts a space before a decimal point in math mode.
    rendered = re.sub(r'(?<=\d) +(?=\.\d)', '', rendered)
    return normalize(expected) == rendered


def check_selected_placeholders(tex, text):
    if 'Selected owner & Checkpoint & Brier' not in tex or 'Selected owner Checkpoint Brier Skill ECE Bias' not in normalize(text):
        return False
    table = tex.split('Selected owner & Checkpoint & Brier', 1)[1].split('\\bottomrule', 1)[0]
    rows = [line for line in table.splitlines() if line.startswith(('P4 &', 'P5 &'))]
    if len(rows) != 4 or any(len(line.split('&')) != 6 or
                            any(cell.strip().rstrip('\\').strip() for cell in line.split('&')[2:])
                            for line in rows):
        return False
    rendered = normalize(text).split('Selected owner Checkpoint Brier Skill ECE Bias', 1)[1].split('Pending artifacts:', 1)[0]
    return bool(re.fullmatch(r' P4 6h P4 1h P5 6h P5 1h ', rendered))


def check_primary_calibration(text, root=ROOT):
    source=root/'reports/primary_200k_calibration/tables/aggregate.csv'
    if not source.exists(): return False
    labels=dict(majority='Majority',decision_tree='Decision tree',random_forest='Random forest',
                pca_rf_control='Matched forest',pca_rf='PCA forest',adaboost='AdaBoost',
                gradient_boosting='Gradient boosting',xgboost='XGBoost',lightgbm='LightGBM',catboost='CatBoost')
    with source.open(newline='') as stream: rows=list(csv.DictReader(stream))
    if len(rows)!=20 or {(r['model'],int(r['checkpoint_minutes'])) for r in rows}!={(m,c) for m in labels for c in (360,60)}:
        return False
    region=normalize(text)
    start='Primary selected 200k validation calibration'
    if start not in region: return False
    region=region.split(start,1)[1].split('Limitations',1)[0]
    for row in rows:
        cells=[f"{float(row[m+'_mean']):.4f} ± {float(row[m+'_std']):.4f}" for m in ('brier','brier_skill','ece','calibration_bias')]
        expected=labels[row['model']]+f" {int(row['checkpoint_minutes'])//60}h "+' '.join(cells)
        if normalize(expected) not in region:return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', type=Path, default=ROOT / 'output/pdf/report.pdf')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'reports/report_claims.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/checks')
    args = parser.parse_args(argv)
    from pypdf import PdfReader
    pages = []
    for number, page in enumerate(PdfReader(args.pdf).pages, 1):
        lines = (page.extract_text() or '').splitlines()
        if lines and lines[-1].strip() == str(number):
            lines.pop()
        pages.append('\n'.join(line.rstrip() for line in lines))
    text = '\n'.join(pages)
    config = json.loads(args.manifest.read_text())
    results = check_claims(text, config['claims'])
    failures = [r for r in results if r['status'] != 'pass']
    tex = (ROOT / 'reports/report.tex').read_text()
    final_mode = r'\label{sec:final-test}' in tex
    final_table = check_final_test_table(text) if final_mode else False
    blank = check_blank_cells(tex, text) if not final_mode else None
    test_evidence = final_table if final_mode else blank
    primary_calibration_mode = r'\label{sec:primary-calibration}' in tex
    selected_blank = check_selected_placeholders(tex, text) if not primary_calibration_mode else None
    selected_verified = check_primary_calibration(text) if primary_calibration_mode else selected_blank
    primary_table = check_fixed_200k_table(text)
    labels = all(label in normalize(text) for label in LABELS)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'report_text.txt').write_text(text)
    with (args.output / 'report_numeric_diff.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, lineterminator='\n', fieldnames=['claim', 'label', 'value', 'expected', 'actual', 'status'])
        writer.writeheader()
        writer.writerows(results)
    paths = sorted({s['csv'] for c in config['claims'] for s in c['values']})
    summary = dict(passed=not failures and test_evidence and selected_verified and labels and primary_table, registered_claims=len(config['claims']),
                   checked_values=len(results), numeric_failures=len(failures), held_out_cells_blank=blank,
                   final_test_table_verified=final_table, final_test_values_checked=40 if final_table else 0,
                   selected_calibration_cells_blank=selected_blank,
                   primary_selected_calibration_verified=bool(selected_verified) if primary_calibration_mode else None,
                   primary_selected_calibration_values_checked=160 if primary_calibration_mode and selected_verified else 0,
                   primary_calibration_csv_sha256=hashlib.sha256((ROOT/'reports/primary_200k_calibration/tables/aggregate.csv').read_bytes()).hexdigest() if primary_calibration_mode else None,
                   evidence_labels_present=labels, scope=config['scope'],
                   fixed_200k_validation_table=primary_table, fixed_200k_validation_values_checked=80 if primary_table else 0,
                   fixed_200k_validation_csv_sha256=hashlib.sha256((
                       ROOT / 'results/g1_200k/final_preparation/validation/results_summary.csv').read_bytes()).hexdigest(),
                   checker_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   report_source_sha256=hashlib.sha256((ROOT / 'reports/report.tex').read_bytes()).hexdigest(),
                   pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                   csv_sha256={p: hashlib.sha256(artifact_path(ROOT, p).read_bytes()).hexdigest() for p in paths})
    (args.output / 'report_check.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
