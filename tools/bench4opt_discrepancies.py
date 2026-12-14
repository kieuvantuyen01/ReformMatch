"""Summarize case annotations and recompute numerical gaps on the frozen Bench4Opt set."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRUCTURAL = {'missing_sum_bound', 'reversed_lower_bounds', 'unscaled_budget', 'assignment_capacity'}


def load(path):
    return json.loads((ROOT / path).read_text(encoding='utf8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coefficients(model, names):
    """Align the recorded coefficients of coordinate renamings in this dataset."""
    values = {('cost', names[k]): Fraction(v) for k, v in model['objective_coeffs'].items()}
    values['offset'] = Fraction(model.get('objective_constant', 0))
    lower, upper = {}, {}
    for name, var in model['variables'].items():
        key = names[name]
        values['integer', key] = int(var['var_type'] != 'continuous')
        lower[key] = Fraction(var['lower_bound'])
        if var['upper_bound'] != 'inf':
            upper[key] = Fraction(var['upper_bound'])

    rows = defaultdict(list)
    for row in model['constraints']:
        sense = row['sense']
        rhs = -Fraction(row['constant'])
        terms = sorted((names[k], Fraction(v)) for k, v in row['coeffs'].items())
        if len(terms) == 1:
            (key, scale), = terms
            require(scale > 0 and sense in ('>=', '<='), 'Unexpected single-variable bound')
            bound = rhs / scale
            if sense == '>=':
                lower[key] = max(lower[key], bound)
            else:
                upper[key] = min(upper.get(key, bound), bound)
            continue
        support = tuple(k for k, _ in terms)
        vector = tuple(v for _, v in terms)
        rows[support, sense].append((*vector, rhs))
        # A nonnegative slack b_i also has the bound implied by its sum row.
        if sense == '<=' and all(v == 1 and lower[k] >= 0 for k, v in terms):
            for key in support:
                if key.startswith('b_'):
                    upper[key] = min(upper.get(key, rhs), rhs)
    for kind, limits in [('lower', lower), ('upper', upper)]:
        values.update({(kind, k): val for k, val in limits.items()})
    for key, vectors in rows.items():
        for pos, vector in enumerate(sorted(vectors)):
            values.update({('row', key, pos, i): v for i, v in enumerate(vector)})
    return values


def gaps(pair):
    mapping = {}
    for name, expr in pair['supplied_mapping']['expressions'].items():
        (target, coefficient), = expr['coeffs'].items()
        require(Fraction(coefficient) == 1 and not Fraction(expr['constant']), 'Not a renaming')
        mapping[name] = target
    candidate = pair['candidate_ir']
    require(len(mapping) == len(set(mapping.values())) and
            set(mapping.values()) == set(candidate['variables']), 'Incomplete correspondence')
    ref = coefficients(pair['reference_ir'], mapping)
    cand = coefficients(candidate, {k: k for k in candidate['variables']})
    require(ref.keys() == cand.keys(), 'Unmatched coefficients in ' + pair['record_id'])
    result = {'cost': Fraction(), 'region': Fraction()}
    for key, original in ref.items():
        if original == cand[key]:
            continue
        require(original != 0, 'Relative difference undefined')
        kind = 'cost' if key[0] == 'cost' or key == 'offset' else 'region'
        result[kind] = max(result[kind], abs((original - cand[key]) / original))
    return result


def main():
    inputs = {r['record_id']: r for r in load('data/integrated/bench_supplied/inputs.json')}
    decisions = load('results/corrected_supplied/bench_supplied/decisions.json')
    refuted = {r['record_id'] for r in decisions if r['arm'] == 'integrated' and r['verdict'] == 'disproved'}
    notes = load('results/bench4opt_discrepancies.json')
    require(len(notes) == len(refuted) and {r['record_id'] for r in notes} == refuted,
            'Annotations and refuted mappings differ')
    counts, native = Counter(), Counter()
    maximum = Fraction()
    for row in notes:
        case = inputs[row['record_id']]
        reason = row['observation']
        require(row['equivamap_native'] in ('certified', 'disproved', 'unknown'), 'Unknown verdict')
        require(case['stratum'] in ('region_fault', 'objective_fault'), 'Unexpected stratum')
        if reason in STRUCTURAL:
            require(case['stratum'] == 'region_fault', 'Expected a feasible-set discrepancy')
            group = 'constraint'
        else:
            require(reason in ('rounding_scale', 'objective_weights'), 'Unknown annotation')
            diff = gaps(case)
            # Check the reported ranges in this frozen sample. These are descriptive
            # measurements, not tolerances for accepting or rejecting equivalence.
            largest = max(diff.values())
            require(0 < largest and diff['region'] < Fraction('4.7e-16'), 'Check coefficient gaps')
            if largest < Fraction('4.7e-16'):
                require(reason == 'rounding_scale', 'Small differences disagree with annotation')
                group = reason
                maximum = max(maximum, largest)
            else:
                require(reason == 'objective_weights' and diff['cost'] > Fraction('1e-6'),
                        'Check objective annotation')
                group = 'objective'
        counts[group, case['stratum']] += 1
        native[group, row['equivamap_native']] += 1
    print('Group             Region  Objective-only  Native accepted  Rejected  Open')
    for group in ['constraint', 'objective', 'rounding_scale']:
        print(f"{group:16} {counts[group, 'region_fault']:7} {counts[group, 'objective_fault']:15}"
              f" {native[group, 'certified']:16} {native[group, 'disproved']:9} {native[group, 'unknown']:5}")
    print(f'Maximum relative difference in the rounding-scale group: {float(maximum):.8g}')


if __name__ == '__main__':
    main()
