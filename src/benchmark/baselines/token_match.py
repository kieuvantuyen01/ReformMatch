"""Exact / token match baseline (target doc baseline #1).

The simplest lower bound: no normalization at all. Two formulations are called
equivalent only when they have the same decision-variable names, the same variable
types, and exactly the same raw constraint rows (coefficients, constant, sense)
and objective. Independent of EquiCEval and of the solver.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from src.benchmark.baselines.base import BaselineResult


def _constraint_key(constraint) -> Tuple:
    coeffs = tuple(sorted((name, float(coef))
                          for name, coef in constraint.coeffs.items() if coef != 0.0))
    return coeffs, float(constraint.constant), constraint.sense


def _variable_key(var) -> Tuple:
    return var.var_type.lower(), float(var.lower_bound), float(var.upper_bound)


def _objective_key(ir) -> Tuple:
    coeffs = tuple(sorted((name, float(coef))
                          for name, coef in ir.objective_coeffs.items() if coef != 0.0))
    return ir.objective_sense, coeffs, float(getattr(ir, "objective_constant", 0.0))


class ExactMatchBaseline:
    name = "exact_match"

    def evaluate(self, ref_ir, cand_ir) -> BaselineResult:
        variables_equal = (
            set(ref_ir.variables) == set(cand_ir.variables)
            and all(_variable_key(ref_ir.variables[n]) == _variable_key(cand_ir.variables[n])
                    for n in ref_ir.variables)
        )
        constraints_equal = (
            sorted(map(_constraint_key, ref_ir.constraints))
            == sorted(map(_constraint_key, cand_ir.constraints))
        )
        objective_equal = _objective_key(ref_ir) == _objective_key(cand_ir)
        same = variables_equal and constraints_equal and objective_equal
        return BaselineResult(
            verdict="certified" if same else "disproved",
            score=0.0 if same else 1.0,
            details={"variables_equal": variables_equal,
                     "constraints_equal": constraints_equal,
                     "objective_equal": objective_equal},
        )
