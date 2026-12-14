"""Propose affine maps by matching optimization rows, then use the exact verifier.

This proposer uses model coefficients, bounds and declared auxiliary variables.
The originals are always verified with ReformMatch v7's proof and replay.
"""
from fractions import Fraction as Q
from dataclasses import replace
from math import gcd, lcm
from time import perf_counter
from unittest.mock import patch

import z3

from src.experiment.fresh import exact, method, search
from src.equiceval.replay import digest
from src.equiceval.affine_objective import objective
from src.utils.solver_wrapper import QueryBudget
from tools.reformmatch_next import verifier
from tools.reformmatch_bounds import prepare


def rat(value):
    return z3.RealVal(str(value))


def int_rows(rows, ir):
    """Reduce integer-only rows by their lattice spacing before matching."""
    for row in rows:
        if (row.equality or not row.a or any(exact.kind(ir.variables[n]) != "integer" for n in row.a)):
            yield row
            continue
        scale = lcm(*(a.denominator for a in row.a.values()))
        gap = gcd(*(int(a * scale) for a in row.a.values()))
        threshold = Q(-row.b * scale, gap)
        yield exact.Row({n: Q(a * scale, gap) for n, a in row.a.items()},
                        Q(-(threshold.numerator // threshold.denominator)))


def atoms(ref, cand, config):
    result = search.structural_options(ref, cand, config, True)
    if not result:
        return {}
    options = {}
    for name, candidates in result.items():
        options[name] = [(entry, {n: Q(a) for n, a in entry["coeffs"].items()}, Q(entry["constant"]))
                         for entry in candidates]
    return options


def remove_auxiliaries(model, config, seconds):
    variables = {n: v for n, v in model.variables.items() if v.is_auxiliary}
    if (not variables or len(variables) > config["projection_limits"]["continuous_aux"]
            or any(exact.kind(v) == "integer" for v in variables.values())
            or any(model.objective_coeffs.get(n) for n in variables)):
        return model
    try:
        projected, _ = exact.project(exact.rows(model), variables, QueryBudget(seconds),
                                     config["projection_limits"], prefer_sparse=True)
    except exact.Incomplete:
        return model
    kept = {n: v for n, v in model.variables.items() if n not in variables}
    polyhedron = exact.poly_ir(projected, kept)
    return replace(polyhedron, objective_coeffs=model.objective_coeffs,
                   objective_constant=model.objective_constant, objective_sense=model.objective_sense)


def implicit_equalities(rows):
    def signature(row):
        return (tuple(sorted(row.a.items())), row.b)
    less_than = {signature(r) for r in rows if not r.equality}
    equal = [exact.Row(r.a, r.b, equality=True) for r in rows if not r.equality
             and signature(exact.Row({n: -v for n, v in r.a.items()}, -r.b)) in less_than]
    return exact.canonical([*rows, *equal])


def equality_basis(rows, variables):
    """Build an exact basis for eliminating equality terms from linear forms."""
    size = len(variables)
    basis = []
    for row in rows:
        if not row.equality or not row.a:
            continue
        vector = [row.a.get(n, Q(0)) for n in variables] + [row.b]
        for pivot, reduced in basis:
            factor = vector[pivot]
            vector = [a - factor * b for a, b in zip(vector, reduced)]
        pivot = next((i for i in range(size) if vector[i]), None)
        if pivot is not None:
            factor = vector[pivot]
            basis.append((pivot, [a / factor for a in vector]))
    return basis


def aligned(ref, cand, config, seconds=18, maximum=4, *, modulo_equalities=False, trace=None):
    if not 1 <= len(ref.variables) <= 40 or not len(ref.variables) <= len(cand.variables) <= 44:
        return
    deadline = perf_counter() + seconds
    cand = remove_auxiliaries(cand, config, min(4, seconds / 3))

    def time_limit():
        return max(0, int(1000 * (deadline - perf_counter())))

    options = atoms(ref, cand, config)
    if not options or sum(map(len, options.values())) > min(1600, config["resources"]["max_atoms"]):
        if trace is not None:
            trace["filter"] = "cap" if options else "no_expressions"
        return
    if trace is not None:
        trace["eligible"] = True
    ynames = sorted(cand.variables)
    solver = z3.Solver()
    solver.set(random_seed=20261203)
    choose = {n: [z3.Bool(f"atom_{i}_{j}") for j in range(len(v))]
              for i, (n, v) in enumerate(options.items())}
    for group in choose.values():
        solver.add(z3.PbEq([(a, 1) for a in group], 1))

    def linear_form(coefficients, offset):
        terms = {n: [] for n in ynames}
        constants = [rat(offset)]
        for name, factor in coefficients.items():
            for take, (_, coeffs, constant) in zip(choose[name], options[name]):
                if constant:
                    constants.append(z3.If(take, rat(factor * constant), rat(0)))
                for key, value in coeffs.items():
                    terms[key].append(z3.If(take, rat(factor * value), rat(0)))
        return {n: z3.Sum(terms[n]) if terms[n] else rat(0) for n in ynames}, z3.Sum(constants)

    def same_vector(left, right, offset=None, equality=False):
        anchor, coefficient = next(iter(right.items()))
        factor = left[anchor] / rat(coefficient)
        cmp = factor != 0 if equality else factor > 0
        statements = [cmp, *(left[n] == factor * rat(right.get(n, 0)) for n in ynames if n != anchor)]
        if offset is not None:
            a, b = offset
            statements.append(a == factor * rat(b))
        return z3.And(statements)

    left_rows = list(int_rows(exact.rows(ref)[:len(ref.constraints)], ref))
    right_rows = implicit_equalities(exact.canonical(int_rows(exact.rows(cand), cand)))
    basis = equality_basis(right_rows, ynames) if modulo_equalities else []

    def reduce(coefficients, offset, *, symbolic=False):
        if not basis:
            return coefficients, offset
        zero = rat(0) if symbolic else Q(0)
        vector = [coefficients.get(n, zero) for n in ynames] + [offset]
        for pivot, form in basis:
            factor = vector[pivot]
            if symbolic:
                vector = [a - factor * rat(b) if b else a for a, b in zip(vector, form)]
            elif factor:
                vector = [a - factor * b for a, b in zip(vector, form)]
        return {n: value for n, value in zip(ynames, vector) if symbolic or value}, vector[-1]

    f, fc = objective(ref)
    g, gc = objective(cand)
    if g and f:
        projected, _ = reduce(*linear_form(f, fc), symbolic=True)
        comparison, _ = reduce(g, gc)
        solver.add(same_vector(projected, comparison) if comparison else z3.And([a == 0 for a in projected.values()]))

    as_options = {e: [reduce(row.a, row.b) for row in right_rows if row.equality == e and row.a] for e in (True, False)}
    for row in sorted(left_rows, key=lambda r: (not r.equality, len(r.a))):
        if time_limit() < 1:
            return
        if not row.a:
            continue
        left, constant = reduce(*linear_form(row.a, row.b), symbolic=True)
        zero = z3.And([a == 0 for a in left.values()])
        if basis and row.equality:
            solver.add(z3.And(zero, constant == 0))
            continue
        matched = [same_vector(left, opt, (constant, offset), equality=row.equality)
                   for opt, offset in as_options[row.equality] if 0 < len(opt) <= 3 * len(row.a)]
        if basis:
            matched.append(z3.And(zero, constant <= 0))
        if matched:
            solver.add(z3.Or(matched))
    for _ in range(maximum):
        ms = time_limit()
        if ms < 1:
            return
        solver.set(timeout=ms)
        if trace is not None:
            trace["attempted_" + ("reduced" if modulo_equalities else "direct")] = True
        if solver.check() != z3.sat:
            return
        sample = solver.model()
        selected = {n: next(i for i, k in enumerate(choices) if z3.is_true(sample.eval(k))) for n, choices in choose.items()}
        yield {"direction":"reference_from_candidate", "expressions":{n:options[n][j][0] for n,j in selected.items()}}
        solver.add(z3.Or([z3.Not(choose[n][j]) for n,j in selected.items()]))


def proposals(ref, cand, grammar, graph, budget, max_hypotheses=None, settings=None, *, trace=None):
    """Spend a bounded prefix on row matching, then retain the v7 search."""
    if grammar != "G1":
        yield from verifier.proposals(ref, cand, grammar, graph, budget, max_hypotheses, settings)
        return
    maximum = max_hypotheses if max_hypotheses is not None else settings["resources"]["max_hypotheses"]
    phase = search.PhaseBudget(budget, min(24.0, budget.remaining / 4))
    seen = set()
    started = perf_counter()
    options = settings.get("alignment", {})
    left, right, status = prepare(ref, cand, phase.remaining, options.get("infer_bounds", False))
    if trace is not None:
        trace.update(bounds=status, preparation_seconds=perf_counter()-started)
    for modulo in (False, True):
        if status not in ("explicit", "inferred") or (modulo and options.get("direct_only")):
            break
        if len(seen) >= maximum or phase.remaining <= 0:
            break
        seconds = min(phase.remaining, 12.0 if modulo else 10.0)
        if trace is not None:
            trace["stage"] = "reduced" if modulo else "direct"
        for mapping in aligned(left, right, settings, seconds, min(maximum - len(seen), 4),
                               modulo_equalities=modulo, trace=trace):
            signature = digest(mapping)
            if phase.remaining <= 0:
                break
            if signature not in seen:
                seen.add(signature)
                budget.proposal_phase = phase
                yield mapping
    if trace is not None:
        trace.update(stage="fallback", alignment_seconds=perf_counter()-started)
    budget.proposal_phase = None
    remainder = maximum - len(seen)
    if remainder > 0:
        for mapping in verifier.proposals(ref, cand, grammar, graph, budget, remainder, settings):
            if digest(mapping) not in seen:
                yield mapping


def evaluate(record, *, task, budget_seconds, config, study):
    """Run the standard verifier with structural mapping search enabled."""
    with patch.object(method, "proposals", proposals):
        answer = verifier.evaluate(record, task=task, budget_seconds=budget_seconds, config=config, study=study,
                                   indexed=False)
    answer["method"] = "reformmatch_structural"
    return answer
