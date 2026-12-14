"""Reproduce reference sizes and the linear substitution analysis from saved decisions."""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inputs(group):
    return json.loads((ROOT / 'data/integrated' / group / 'inputs.json').read_bytes())


def sizes(group):
    counts = {}
    for row in inputs(group):
        key = row['ancestor_id']
        size = len(row['reference_ir']['variables'])
        if counts.setdefault(key, size) != size:
            raise ValueError(f'Inconsistent reference sizes for {key}')
    return dict(references=len(counts), minimum=min(counts.values()), maximum=max(counts.values()),
                at_most_16=sum(n <= 16 for n in counts.values()))


def records(files, method, keys):
    selected = {}
    for filename in files:
        with (ROOT / 'results/alignment' / (filename + '.jsonl')).open() as stream:
            for row in map(json.loads, stream):
                key = row['condition'], row['record_id']
                if row['method'] != method or key not in keys:
                    continue
                if key in selected:
                    raise ValueError(f'Duplicate {method} record for {key}')
                selected[key] = row
    if selected.keys() != keys:
        raise ValueError(f'Missing {method} records for {keys - selected.keys()}')
    return selected


def substitutions():
    keys = {(r['condition'], r['record_id']) for r in inputs('equiva')
            if r['stratum'] == 'h' and r['label'] == 'true'}
    explicit = records(['eligibility'], 'explicit', keys)
    inferred = records(['eligibility'], 'inferred', keys)
    decisions = records(['affine', 'sample'], 'bounds', keys)
    report = {}
    for condition in sorted({name for name, _ in keys}):
        cohort = sorted(k for k in keys if k[0] == condition)
        eligible = [k for k in cohort if inferred[k]['gate'] == 'eligible']
        report[condition] = {
            'pairs': len(cohort),
            'eligible_with_explicit_bounds': sum(explicit[k]['gate'] == 'eligible' for k in cohort),
            'after_inference': Counter(inferred[k]['gate'] for k in cohort),
            'eligible_outcomes': Counter(decisions[k]['reason'] for k in eligible),
            'certified_by_stage': {k[1]: decisions[k]['trace']['stage'] for k in cohort
                                   if decisions[k]['verdict'] == 'certified'},
            'all_unresolved': Counter(decisions[k]['reason'] for k in cohort
                                      if decisions[k]['verdict'] == 'unknown'),
        }
    return report


if __name__ == '__main__':
    print(json.dumps({'controlled': sizes('controlled'), 'bench4opt': sizes('bench_supplied'),
                      'linear_substitutions': substitutions()}, indent=2, sort_keys=True))
