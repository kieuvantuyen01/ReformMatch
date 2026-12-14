"""Optional LP bounds for proposal generation. Never change verifier inputs."""
from dataclasses import replace
from fractions import Fraction
from math import isfinite
from time import perf_counter

import z3

from src.experiment.fresh import exact


def finite_reference(model):
    return all(isfinite(v.lower_bound) and isfinite(v.upper_bound) for v in model.variables.values())


def complete_bounds(model, deadline, *, require_all):
    """Fill missing endpoints by optimizing over the rational real relaxation.

    A non-finite optimum or interrupted query never supplies a finite endpoint.
    Candidate variables may remain unbounded. Empty sets are left to prescreen.
    """
    if finite_reference(model):
        return model, "explicit"
    xs = {name: z3.Real(f"coord_{i}") for i, name in enumerate(model.variables)}
    constraints = []
    for row in exact.rows(model):
        lhs = sum(z3.RealVal(str(a)) * xs[n] for n, a in row.a.items()) + z3.RealVal(str(row.b))
        constraints.append(lhs == 0 if row.equality else lhs <= 0)
    variables = {}
    partial = False
    for name, spec in model.variables.items():
        endpoints = {}
        for attr in ("lower_bound", "upper_bound"):
            if isfinite(getattr(spec, attr)):
                continue
            solver = z3.Optimize()
            solver.add(*constraints)
            obj = (solver.minimize if attr == "lower_bound" else solver.maximize)(xs[name])
            ms = int(1000 * (deadline - perf_counter()))
            if ms <= 0:
                return model, "limit"
            solver.set(timeout=ms)
            result = solver.check()
            if result != z3.sat:
                return model, "infeasible_relaxation" if result == z3.unsat else "limit"
            value = obj.value()
            if not (z3.is_int_value(value) or z3.is_rational_value(value)):
                if require_all:
                    return model, "unbounded"
                partial = True
                continue
            endpoints[attr] = Fraction(str(value))
        variables[name] = replace(spec, **endpoints)
    return replace(model, variables=variables), "partial" if partial else "inferred"


def prepare(ref, cand, seconds, infer):
    """Return disposable alignment inputs and the reason for skipping, if any."""
    if not 1 <= len(ref.variables) <= 40 or not len(ref.variables) <= len(cand.variables) <= 44:
        return ref, cand, "size"
    status = "explicit"
    if not finite_reference(ref):
        if not infer:
            return ref, cand, "missing_bounds"
        deadline = perf_counter() + min(1.0, seconds / 2)
        ref, status = complete_bounds(ref, deadline, require_all=True)
        if status != "inferred":
            return ref, cand, status
        cand, _ = complete_bounds(cand, deadline, require_all=False)
    if any(v.lower_bound >= v.upper_bound for v in ref.variables.values()):
        return ref, cand, "width"
    return ref, cand, status
