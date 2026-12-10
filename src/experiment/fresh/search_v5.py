"""Bounded G1 search: coordinate proposals, row systems, lazy weighted atoms.

Graph changes ordering only. No gold, supplied mapping or transformation tag
enters the search. Resource exhaustion is an abstention, never a negative.
"""
from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import isfinite

from src.equiceval.replay import digest
from .exact import Incomplete, kind, rows
from .exact_v5 import inverse
from .search import PhaseBudget, structural_options, ranked_product


def coordinate_proposals(ref, cand, graph, budget, limit):
    if len(ref.variables) > len(cand.variables):
        return
    rn, cn = sorted(ref.variables), sorted(cand.variables)
    emitted = 0
    orders = []
    if set(rn) <= set(cn):
        orders.append(rn)
    semantic_coordinates = [n for n in cn if not cand.variables[n].is_auxiliary]
    if len(semantic_coordinates) == len(rn):
        orders.append(semantic_coordinates)
    # Structural singleton matching is useful after opaque renaming.
    def signature(ir, n):
        column = []
        for r in rows(ir):
            if n in r.a:
                a = r.a[n]
                column.append((r.equality, len(r.a), tuple(sorted(abs(x/a) for x in r.a.values())), r.b/a))
        return (kind(ir.variables[n]), tuple(sorted(column)))
    by_signature = {}
    for n in cn:
        by_signature.setdefault(signature(cand, n), []).append(n)
    matched = [by_signature.get(signature(ref, n), []) for n in rn]
    if all(len(v) == 1 for v in matched) and len({v[0] for v in matched}) == len(rn):
        orders.append([v[0] for v in matched])
    orders.append(cn[:len(rn)])
    # Small complete coordinate universe; no factorial allocation for large models.
    extra = permutations(cn, len(rn)) if len(cn) <= 7 else iter(())
    from itertools import chain
    seen = set()
    for order in chain(orders, extra):
        if budget.remaining <= 0 or emitted >= limit:
            return
        if any(kind(ref.variables[x]) != kind(cand.variables[y]) for x, y in zip(rn, order)):
            continue
        key = tuple(order)
        if key in seen:
            continue
        seen.add(key)
        for sign in (1, -1):
            expressions = {x: {"coeffs": {y: str(sign)}, "constant": "0"} for x, y in zip(rn, order)}
            emitted += 1
            yield {"direction": "reference_from_candidate", "expressions": expressions}
            if emitted >= limit:
                return


def row_system_proposals(ref, cand, graph, budget, config):
    """Solve paired full-rank row systems; verifier checks all unmatched rows."""
    if len(ref.variables) != len(cand.variables):
        return
    rn, cn = sorted(ref.variables), sorted(cand.variables)
    # Candidate systems come from matched rows, never a preselected answer.
    rr, cr = rows(ref), rows(cand)
    if len(rr) != len(cr) or len(rr) < len(rn):
        return
    def key(row):
        return (not row.equality, len(row.a), tuple(sorted(abs(a) for a in row.a.values())), row.b)
    # Both schedules contain the same hypotheses, differing only in order.
    orders = [(rr, cr), (sorted(rr, key=key), sorted(cr, key=key))]
    coefficients = {Q(a) for a in config["g1"]["coefficients"]}
    for left, right in orders:
        independent, chosen = [], []
        # Incremental rank selection using the existing exact rank routine.
        from src.equiceval.llm_mapping import _matrix_rank
        for i, r in enumerate(left):
            vector = [r.a.get(n, Q(0)) for n in rn]
            if _matrix_rank(independent+[vector]) > len(independent):
                independent.append(vector);chosen.append(i)
            if len(independent) == len(rn):
                break
        if len(independent) != len(rn):
            continue
        inv = inverse(independent)
        a = [[sum(inv[i][k]*right[j].a.get(n, Q(0)) for k, j in enumerate(chosen)) for n in cn] for i in range(len(rn))]
        b = [sum(inv[i][k]*(right[j].b-left[j].b) for k, j in enumerate(chosen)) for i in range(len(rn))]
        # Offset inference stays in the inherited finite zero-offset subset.
        if any(b) or any(sum(x != 0 for x in r) > config["g1"]["support"] for r in a) or any(
                x not in coefficients for r in a for x in r if x):
            continue
        if budget.remaining <= 0:
            return
        yield {"direction": "reference_from_candidate", "expressions": {
            n: {"coeffs": {v: str(a[i][j]) for j, v in enumerate(cn) if a[i][j]}, "constant": "0"}
            for i, n in enumerate(rn)}}


def lazy_weighted(ref, cand, graph, budget, config):
    """Round-robin exact atom iterators; only resident atoms count towards cap.

Every finite weighted atom in either orientation is eventually generated in
an unlimited run. Both arms use the same product traversal and live cap.
"""
    from heapq import heappush, heappop
    for left, right, direction in ((ref, cand, "reference_from_candidate"), (cand, ref, "candidate_from_reference")):
        names = sorted(left.variables)
        coefficients = sorted(map(Q, config["g1"]["coefficients"]))
        if graph:
            coefficients.sort(key=lambda a: (abs(a-1), a))
        pools = {n: sorted(v for v in right.variables if kind(left.variables[n]) == kind(right.variables[v])) for n in names}
        if graph:
            from src.equiceval.mapping_synthesis import GraphCandidateGenerator
            edges = GraphCandidateGenerator(3, 0).generate(right, left)
            for n in names:
                scores = {e.reference:e.score for e in edges.get(n, [])}
                pools[n].sort(key=lambda v:(-scores.get(v, 0),v))
        if any(not p for p in pools.values()):
            continue
        def atoms(n):
            pool = pools[n]
            for size in range(1, min(config["g1"]["support"], len(pool))+1):
                for support in combinations(pool, size):
                    for weights in product(coefficients, repeat=size):
                        yield {"coeffs": {v: str(a) for v, a in zip(support, weights)}, "constant": "0"}
        iters = {n: atoms(n) for n in names}
        retained = {n: [] for n in names}
        def get(n, index):
            while len(retained[n]) <= index:
                if sum(map(len, retained.values())) >= config["resources"]["max_atoms"]:
                    raise Incomplete("grammar_resident_atom_limit")
                atom = next(iters[n], None)
                if atom is None:
                    return None
                retained[n].append(atom)
            return retained[n][index]
        initial = (0,)*len(names)
        pending, visited = [(0, initial)], {initial}
        while pending:
            if budget.remaining <= 0:
                raise Incomplete("mapping_time_limit")
            _, state = heappop(pending)
            expressions = {n: get(n, i) for n, i in zip(names, state)}
            if any(a is None for a in expressions.values()):
                continue
            yield {"direction": direction, "expressions": expressions}
            for j, n in enumerate(names):
                neighbor = state[:j]+(state[j]+1,)+state[j+1:]
                if neighbor in visited:
                    continue
                if len(visited) >= config["search"]["frontier_limit"]:
                    raise Incomplete("search_frontier_limit")
                visited.add(neighbor);heappush(pending, (sum(neighbor), neighbor))


def proposals(ref, cand, graph, budget, maximum, config, legacy):
    seen = set()
    def emit(mapping):
        signature = digest(mapping)
        if signature in seen:
            return False
        if len(seen) >= maximum:
            raise Incomplete("hypothesis_limit")
        seen.add(signature)
        return True
    budget.proposal_phase = None
    cheap = PhaseBudget(budget, min(2, budget.remaining*.15))
    for mapping in coordinate_proposals(ref, cand, graph, budget, config["search"]["cheap_coordinate_hypotheses"]):
        if emit(mapping):
            budget.proposal_phase = cheap
            yield mapping
    system = PhaseBudget(budget, min(10, budget.remaining*.4))
    for mapping in row_system_proposals(ref, cand, graph, budget, config):
        if emit(mapping):
            budget.proposal_phase = system
            yield mapping
    prefix = PhaseBudget(budget, min(3, budget.remaining*.15))
    try:
        for i, mapping in enumerate(legacy(ref, cand, "G0", graph, prefix, maximum, config)):
            if i >= config["search"]["legacy_prefix_hypotheses"]:
                break
            if emit(mapping):
                budget.proposal_phase = prefix;yield mapping
    except Incomplete:
        pass
    structural = PhaseBudget(budget, min(15, budget.remaining*.6))
    for left, right, direction in ((ref, cand, "reference_from_candidate"), (cand, ref, "candidate_from_reference")):
        try:
            options = structural_options(left, right, config, graph)
            for expressions in ranked_product(options, structural, config["search"]["frontier_limit"]):
                mapping = {"direction": direction, "expressions": expressions}
                if emit(mapping):
                    budget.proposal_phase = structural;yield mapping
        except Incomplete:
            pass
    budget.proposal_phase = None
    for mapping in lazy_weighted(ref, cand, graph, budget, config):
        if emit(mapping):
            yield mapping
    # Retain the complete inherited grammar (including offsets), not just its
    # bounded prefix. Both orders have the same declared union of candidates.
    for mapping in legacy(ref, cand, "G0", graph, budget, maximum, config):
        if emit(mapping):
            yield mapping
