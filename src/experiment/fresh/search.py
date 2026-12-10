"""Finite, staged affine proposals derived only from the two input models.

Parallel constraint rows expose bounded linear forms, including coordinates
split across integer/binary variables. They are proposals, never certificates.
Graph/fixed arms use exactly the same atoms and structural stages.
"""
from fractions import Fraction as Q
from heapq import heappop, heappush
from math import isfinite

from src.equiceval.replay import digest
from src.equiceval.mapping_synthesis import GraphCandidateGenerator
from .exact import Incomplete, rows


class PhaseBudget:
    def __init__(self, parent, seconds):
        self.parent = parent
        self.end_remaining = max(0, parent.remaining-seconds)

    @property
    def remaining(self):
        return max(0, self.parent.remaining-self.end_remaining)


def bounded_forms(ir):
    """Return exact finite intervals for parallel rows; row names are ignored."""
    intervals = {}
    for row in rows(ir):
        coeffs = {n: Q(a) for n, a in row.a.items() if a}
        if not coeffs:
            continue
        first = sorted(coeffs)[0]
        scale = coeffs[first]
        vector = tuple((n, a/scale) for n, a in sorted(coeffs.items()))
        lo, hi = intervals.get(vector, (None, None))
        bound = -Q(row.b)/scale
        if row.equality:
            lo = max(lo, bound) if lo is not None else bound
            hi = min(hi, bound) if hi is not None else bound
        elif scale > 0:
            hi = min(hi, bound) if hi is not None else bound
        else:
            lo = max(lo, bound) if lo is not None else bound
        intervals[vector] = lo, hi
    return [(dict(vector), lo, hi) for vector, (lo, hi) in sorted(intervals.items())
            if lo is not None and hi is not None and lo < hi]


def structural_options(left, right, config, graph):
    coefficients = {Q(a) for a in config['g1']['coefficients']}
    edges = GraphCandidateGenerator(3, 0).generate(right, left)
    forms = bounded_forms(right)
    output = {}
    atom_count = 0
    for name, variable in sorted(left.variables.items()):
        if not all(isfinite(v) for v in (variable.lower_bound, variable.upper_bound)):
            return {}
        low, high = Q(str(variable.lower_bound)), Q(str(variable.upper_bound))
        if low >= high:
            return {}
        ranked = []
        scores = {e.reference: e.score for e in edges.get(name, [])}
        discrete = variable.var_type.lower() in {'integer', 'int', 'binary', 'bin'}
        for vector, lo, hi in forms:
            if len(vector) > config['g1']['support']:
                continue
            if any((right.variables[n].var_type.lower() in {'integer','int','binary','bin'}) != discrete
                   for n in vector):
                continue
            for sign in (1, -1):
                scale = sign*(high-low)/(hi-lo)
                values = {n: scale*a for n, a in vector.items()}
                # G1 is finite: no arbitrary coefficients inferred from rows.
                if not set(values.values()) <= coefficients:
                    continue
                offset = low-scale*lo if sign > 0 else high-scale*lo
                e = {'coeffs': {n: str(a) for n, a in values.items()}, 'constant': str(offset)}
                score = sum(scores.get(n, 0) for n in vector)/len(vector)
                atom_count += 1
                if atom_count > config['resources']['max_atoms']:
                    raise Incomplete('grammar_atom_limit')
                ranked.append((e, score))
        unique = {digest(e): (e, score) for e, score in ranked}
        output[name] = [e for e, score in sorted(unique.values(), key=lambda x:
            ((-x[1],) if graph else ()) + (len(x[0]['coeffs']),
                tuple(sorted((n, Q(a)) for n, a in x[0]['coeffs'].items())), Q(x[0]['constant'])))]
        if not output[name]:
            return {}
    return output


def ranked_product(options, budget, frontier_limit):
    """Enumerate by total atom rank; avoid starving the first coordinate."""
    names = sorted(options)
    if not names or any(not options[n] for n in names):
        return
    initial = (0,)*len(names)
    pending, seen = [(0, initial)], {initial}
    while pending:
        if budget.remaining <= 0:
            raise Incomplete('mapping_time_limit')
        _, state = heappop(pending)
        yield {n: options[n][i] for n, i in zip(names, state)}
        for j, name in enumerate(names):
            if state[j]+1 >= len(options[name]):
                continue
            neighbor = state[:j]+(state[j]+1,)+state[j+1:]
            if neighbor in seen:
                continue
            if len(seen) >= frontier_limit:
                raise Incomplete('search_frontier_limit')
            seen.add(neighbor)
            heappush(pending, (sum(neighbor), neighbor))


def staged_proposals(ref, cand, graph, budget, maximum, config, legacy):
    """A shared schedule: inherited maps, structural forms, extended grammar."""
    seen = set()
    def emit(mapping):
        signature = digest(mapping)
        if signature in seen:
            return False
        if len(seen) >= maximum:
            raise Incomplete('hypothesis_limit')
        seen.add(signature)
        return True
    # Fast inherited cases must not wait for construction of weighted atoms.
    prefix = PhaseBudget(budget, min(3, budget.remaining*.15))
    try:
        for i, mapping in enumerate(legacy(ref, cand, 'G0', graph, prefix, maximum, config)):
            if i >= config['search']['legacy_prefix_hypotheses']:
                break
            if emit(mapping):
                budget.proposal_phase = prefix
                yield mapping
    except Incomplete:
        pass
    structural = PhaseBudget(budget, min(15, budget.remaining*.6))
    for left, right, direction in [(ref, cand, 'reference_from_candidate'),
                                   (cand, ref, 'candidate_from_reference')]:
        if budget.remaining <= 0:
            raise Incomplete('mapping_time_limit')
        options = structural_options(left, right, config, graph)
        try:
            for expressions in ranked_product(options, structural, config['search']['frontier_limit']):
                mapping = {'direction': direction, 'expressions': expressions}
                if emit(mapping):
                    budget.proposal_phase = structural
                    yield mapping
        except Incomplete:
            pass
    # Keep the original finite weighted universe as a bounded fallback.
    try:
        budget.proposal_phase = None
        for mapping in legacy(ref, cand, 'G1', graph, budget, maximum, config):
            if emit(mapping):
                yield mapping
    except Incomplete:
        if budget.remaining <= 0:
            raise Incomplete('mapping_time_limit')
        raise
