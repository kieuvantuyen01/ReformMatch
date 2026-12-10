"""Positive-affine objective identity on the reference feasible domain.

Unequal coefficient vectors are not a counterexample: constraints can imply
their difference. Points only refute; rational row certificates establish truth.
"""
from collections import OrderedDict
from fractions import Fraction
import hashlib
import json

from src.equiceval.canonical_ir import CanonicalConstraint
from src.equiceval.evidence import (
    rational, verified_point, point_is_feasible,
    find_implication_certificate, check_implication_certificate,
)

_POOLS = OrderedDict()


def objective(ir):
    sign = 1 if ir.objective_sense == "minimize" else -1
    return ({n: sign*rational(v) for n, v in ir.objective_coeffs.items() if rational(v)},
            sign*rational(ir.objective_constant))


def residual(reference, candidate, a, b):
    f, f0 = objective(reference)
    g, g0 = objective(candidate)
    coefficients = {n: f.get(n, 0) - a*g.get(n, 0) for n in set(f) | set(g)}
    return CanonicalConstraint("objective_affine_residual", {n: v for n, v in coefficients.items() if v},
                               f0 - a*g0 - b, "<=")


def _fit(reference, candidate, points):
    f, f0 = objective(reference)
    g, g0 = objective(candidate)
    values = [(sum((v*p[n] for n, v in f.items()), f0),
               sum((v*p[n] for n, v in g.items()), g0)) for p in points]
    return _fit_values(values)


def _fit_values(values):
    if not values:
        return None
    f_first, g_first = values[0]
    differing = next(((fv, gv) for fv, gv in values if gv != g_first), None)
    if differing is None:
        return False if any(fv != f_first for fv, _ in values) else (Fraction(1), f_first - g_first)
    fv, gv = differing
    a = (fv - f_first) / (gv - g_first)
    b = f_first - a*g_first
    if a <= 0 or any(fv != a*gv + b for fv, gv in values):
        return False
    return a, b


class ObjectiveCounterexampleIndex:
    """Check the fixed reference points once, then test each mapped objective.

    The predicate is identical to objective_counterexample. Reference feasibility
    and f(reference_point) do not depend on the mapping hypothesis.
    """
    def __init__(self, reference, encoded_points):
        self.points = [{n:rational(v) for n,v in p.items()} for p in encoded_points]
        self.valid = all(point_is_feasible(reference,p,snap=False,tolerance=0) for p in self.points)
        f,f0 = objective(reference)
        self.reference_values = [sum((a*p[n] for n,a in f.items()),f0) for p in self.points] if self.valid else []

    def refutes(self, candidate):
        if not self.valid:
            return False
        g,g0 = objective(candidate)
        values = [(fv,sum((a*p[n] for n,a in g.items()),g0))
                  for fv,p in zip(self.reference_values,self.points)]
        return _fit_values(values) is False


def objective_counterexample(reference, candidate, encoded_points):
    return ObjectiveCounterexampleIndex(reference,encoded_points).refutes(candidate)


def check_objective_evidence(reference, candidate, evidence):
    if not evidence:
        return False
    if evidence.get("status") == "disproved":
        return objective_counterexample(reference, candidate, evidence.get("points") or [])
    if evidence.get("status") != "certified":
        return False
    a, b = rational(evidence["a"]), rational(evidence["b"])
    if a <= 0:
        return False
    row = residual(reference, candidate, a, b)
    if not row.coeffs and row.constant == 0:
        return True
    opposite = CanonicalConstraint(row.name, {n: -v for n, v in row.coeffs.items()}, -row.constant, "<=")
    return (check_implication_certificate(reference, row, evidence.get("upper") or {})
            and check_implication_certificate(reference, opposite, evidence.get("lower") or {}))


class AffineObjectiveOracle:
    """One bounded, label-free point pool and certificate cache per reference."""
    def __init__(self, reference, budget):
        self.reference, self.budget = reference, budget
        payload = {"variables": [(n, v.var_type, str(v.lower_bound), str(v.upper_bound)) for n, v in sorted(reference.variables.items())],
                   "constraints": [(r.coeffs, r.constant, r.sense) for r in reference.constraints]}
        self.key = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
        self.cache = OrderedDict()
        self.points = None

    def pool(self):
        if self.points is not None:
            return self.points
        if self.key in _POOLS:
            self.points = _POOLS[self.key]
            _POOLS.move_to_end(self.key)
            return self.points
        source = self.reference
        specs = {n: (v.var_type, v.lower_bound, v.upper_bound) for n, v in source.variables.items()}
        constraints = [(r.coeffs, r.sense, -r.constant) for r in source.constraints]
        self.points = []
        complete = True
        for coefficients, sense in [({}, "minimize")] + [({n: 1}, direction) for n in sorted(specs) for direction in ("minimize", "maximize")]:
            if self.budget.remaining <= 0:
                complete = False
                break
            result = self.budget.solve("objective_reference_point", var_specs=specs,
                                       objective_coeffs=coefficients, objective_sense=sense, constraints_list=constraints)
            point = verified_point(source, result.variable_values or {})
            if point is not None and point not in self.points:
                self.points.append(point)
        # An unbounded coordinate maximization need not return a point. Exact
        # feasible unit steps expose such directions without trusting a ray.
        if self.points:
            origin = self.points[0]
            for name in sorted(specs):
                for step in (-1, 1):
                    proposed = {**origin, name: origin[name] + step}
                    if (point_is_feasible(source, proposed, snap=False, tolerance=0)
                            and proposed not in self.points):
                        self.points.append(proposed)
        if complete and self.points:
            _POOLS[self.key] = self.points
        while len(_POOLS) > 64:
            _POOLS.popitem(last=False)
        return self.points

    def encoded_points(self):
        return [{n: str(v) for n, v in p.items()} for p in (self.points or [])]

    def evaluate(self, candidate):
        f, f0 = objective(self.reference)
        g, g0 = objective(candidate)
        key = (tuple(sorted(g.items())), g0)
        if key in self.cache:
            return self.cache[key]
        global_a = None
        if not f and not g:
            global_a = Fraction(1)
        elif set(f) == set(g):
            n = sorted(f)[0]
            ratio = f[n] / g[n]
            if ratio > 0 and all(f[n] == ratio*g[n] for n in f):
                global_a = ratio
        if global_a is not None:
            result = {"status": "certified", "kind": "global_positive_affine_identity",
                      "a": str(global_a), "b": str(f0 - global_a*g0)}
        else:
            fitted = _fit(self.reference, candidate, self.pool())
            if fitted is False:
                result = {"status": "disproved", "kind": "affine_objective_counterexample", "points": self.encoded_points()}
            elif fitted is None:
                result = {"status": "unresolved", "reason": "no_exact_reference_points"}
            else:
                a, b = fitted
                row = residual(self.reference, candidate, a, b)
                opposite = CanonicalConstraint(row.name, {n: -v for n, v in row.coeffs.items()}, -row.constant, "<=")
                upper = find_implication_certificate(self.reference, row, self.budget, "objective_affine_upper")
                lower = find_implication_certificate(self.reference, opposite, self.budget, "objective_affine_lower")
                if upper is not None and lower is not None:
                    result = {"status": "certified", "kind": "positive_affine_on_domain",
                              "a": str(a), "b": str(b), "upper": upper, "lower": lower}
                else:
                    result = {"status": "unresolved", "reason": "objective_identity_not_exactly_proved"}
        self.cache[key] = result
        while len(self.cache) > 1024:
            self.cache.popitem(last=False)
        return result
