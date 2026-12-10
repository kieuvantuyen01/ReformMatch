"""Naive two-way containment baseline (target doc baseline #5).

Independent of the EquiCEval engine: it reads only the canonical IR *data model*
and asks a generic MILP solver (scipy/HiGHS) whether one feasible set contains a
point that violates the other, in each direction. It uses **identity coordinates**
only (no variable matching), performs **no component localization**, and exports
no certificates. The target document calls this the most important baseline: if
EquiCEval does not beat it, the diagnostic machinery adds no value.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.benchmark.baselines.base import BaselineResult

TOL = 1e-7
BOX_HALF = 1.0e6
_INT_TYPES = ("integer", "int", "binary", "bin")


def _bounds(ir, names: List[str]):
    lb, ub, integrality = [], [], []
    for name in names:
        var = ir.variables[name]
        lo = var.lower_bound if isfinite(var.lower_bound) else -BOX_HALF
        hi = var.upper_bound if isfinite(var.upper_bound) else BOX_HALF
        if lo > hi:
            lo, hi = hi, lo
        lb.append(lo)
        ub.append(hi)
        integrality.append(1 if var.var_type.lower() in _INT_TYPES else 0)
    return np.array(lb, float), np.array(ub, float), np.array(integrality, int)


def _source_region(ir, names: List[str]):
    """LinearConstraint arrays for ``sum(coeffs*x) + constant (sense) 0``."""
    rows, lower, upper = [], [], []
    for constraint in ir.constraints:
        rows.append([constraint.coeffs.get(name, 0.0) for name in names])
        rhs = -constraint.constant
        sense = constraint.sense
        if sense == "<=":
            lower.append(-np.inf); upper.append(rhs)
        elif sense == ">=":
            lower.append(rhs); upper.append(np.inf)
        else:
            lower.append(rhs); upper.append(rhs)
    if not rows:
        return np.zeros((0, len(names))), np.array([]), np.array([])
    return np.array(rows, float), np.array(lower, float), np.array(upper, float)


def _maximize(source, source_A, source_lower, source_upper, integrality,
              lb, ub, coeffs: Dict[str, float], constant: float,
              names: List[str]) -> Tuple[str, Optional[float], Optional[Dict[str, float]]]:
    """Maximize ``coeffs·x + constant`` over the source region (MILP)."""
    objective = np.array([-coeffs.get(name, 0.0) for name in names], float)
    result = milp(
        c=objective,
        constraints=LinearConstraint(source_A, source_lower, source_upper),
        integrality=integrality,
        bounds=Bounds(lb, ub),
    )
    if result.success:
        value = float(-result.fun) + constant
        return "ok", value, {name: float(x) for name, x in zip(names, result.x)}
    if result.status == 2:
        return "infeasible", None, None
    return "unknown", None, None


def _violation(source, source_A, source_lower, source_upper, integrality,
               lb, ub, constraint, names: List[str]):
    """Max violation of ``constraint`` over the source region; (status, value, point)."""
    coeffs = {name: constraint.coeffs.get(name, 0.0) for name in names}
    sense = constraint.sense
    if sense == ">=":
        coeffs = {k: -v for k, v in coeffs.items()}
        constant = -constraint.constant
    else:
        constant = constraint.constant

    status, value, point = _maximize(
        source, source_A, source_lower, source_upper, integrality,
        lb, ub, coeffs, constant, names)
    if status != "ok":
        return status, None, None
    if sense != "==":
        return ("violated" if value > TOL else "contained"), value, point

    status2, value2, point2 = _maximize(
        source, source_A, source_lower, source_upper, integrality,
        lb, ub, {k: -v for k, v in coeffs.items()}, -constant, names)
    if status2 != "ok":
        return status2, None, None
    best, bp = (value, point) if value >= value2 else (value2, point2)
    return ("violated" if best > TOL else "contained"), best, bp


def _one_direction(source, target, names: List[str]):
    """Is there a point feasible in ``source`` that violates a ``target`` row?"""
    lb, ub, integrality = _bounds(source, names)
    source_A, source_lower, source_upper = _source_region(source, names)
    for constraint in target.constraints:
        status, value, point = _violation(
            source, source_A, source_lower, source_upper, integrality,
            lb, ub, constraint, names)
        if status == "unknown":
            return "unknown", None
        if status == "violated":
            return "violated", {"point": point, "value": value,
                                "constraint": constraint.name}
    return "contained", None


class NaiveContainmentBaseline:
    """Two-way feasible-set containment with a solver and nothing else."""

    name = "naive_containment"

    def evaluate(self, ref_ir, cand_ir) -> BaselineResult:
        if set(ref_ir.variables) != set(cand_ir.variables):
            return BaselineResult(
                verdict="unsupported", score=0.0,
                details={"reason": "identity coordinates required"},
            )
        names = sorted(ref_ir.variables)
        for source, target, direction in (
            (ref_ir, cand_ir, "ref_not_in_cand"),
            (cand_ir, ref_ir, "cand_not_in_ref"),
        ):
            status, evidence = _one_direction(source, target, names)
            if status == "unknown":
                return BaselineResult(
                    verdict="unresolved", score=0.0,
                    details={"reason": "subproblem not certified", "direction": direction},
                )
            if status == "violated":
                return BaselineResult(
                    verdict="disproved", score=1.0,
                    details={"direction": direction, "counterexample": evidence},
                )
        return BaselineResult(verdict="certified", score=0.0,
                              details={"kind": "two_way_feasible_set_containment"})
