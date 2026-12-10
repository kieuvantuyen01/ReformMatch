"""Random + boundary sampling baseline (target doc baseline #4).

Independent of the EquiCEval engine: it draws uniform points plus per-variable
boundary points inside the variable box and reports a fault as soon as one point
is feasible in exactly one of the two models. Same evaluation budget as the other
methods, but no directed solver query, no matching and no localization.

Requires identity coordinates (no renaming); renamed pairs are ``unsupported``.
Feasibility is evaluated with a local constraint checker (no EquiCEval imports).
"""
from __future__ import annotations

import random
from math import isfinite
from typing import Any, Dict, List

from src.benchmark.baselines.base import BaselineResult

TOL = 1e-7
BOX_HALF = 1.0e6
_INT_TYPES = ("integer", "int", "binary", "bin")


def _feasible(ir, point: Dict[str, float]) -> bool:
    for name, var in ir.variables.items():
        value = point[name]
        if value < var.lower_bound - TOL or value > var.upper_bound + TOL:
            return False
        if var.var_type.lower() in _INT_TYPES and abs(value - round(value)) > TOL:
            return False
    for constraint in ir.constraints:
        value = sum(coef * point.get(name, 0.0)
                    for name, coef in constraint.coeffs.items()) + constraint.constant
        if constraint.sense == "<=" and value > TOL:
            return False
        if constraint.sense == ">=" and value < -TOL:
            return False
        if constraint.sense == "==" and abs(value) > TOL:
            return False
    return True


class SamplingBaseline:
    name = "sampling"

    def __init__(self, n_samples: int = 256, seed: int = 20261004):
        self.n_samples = n_samples
        self.seed = seed

    def evaluate(self, ref_ir, cand_ir) -> BaselineResult:
        if set(ref_ir.variables) != set(cand_ir.variables):
            return BaselineResult(
                verdict="unsupported", score=0.0,
                details={"reason": "identity coordinates required"},
            )
        names = sorted(ref_ir.variables)
        low, high = {}, {}
        for name in names:
            var = ref_ir.variables[name]
            lo = var.lower_bound if isfinite(var.lower_bound) else -BOX_HALF
            hi = var.upper_bound if isfinite(var.upper_bound) else BOX_HALF
            if lo > hi:
                lo, hi = hi, lo
            low[name], high[name] = lo, hi

        rng = random.Random(self.seed)
        points = [{name: rng.uniform(low[name], high[name]) for name in names}
                  for _ in range(self.n_samples)]
        for name in names:
            for bound in (low[name], high[name]):
                point = {other: (low[other] + high[other]) / 2 for other in names}
                point[name] = bound
                points.append(point)

        for point in points:
            if _feasible(ref_ir, point) != _feasible(cand_ir, point):
                return BaselineResult(
                    verdict="disproved", score=1.0,
                    details={"counterexample": point, "n_samples": len(points)},
                )
        return BaselineResult(verdict="certified", score=0.0,
                              details={"n_samples": len(points)})
