"""Canonical match without solver context (target doc baseline #3).

Normalizes variable names and constraint rows (lexicographic ordering, positive
scaling by the L1 norm of the coefficient vector) and compares the resulting
signatures. It does **not** call the solver, so it cannot see context-dependent
equivalence (redundant rows, complementary bounds) — that is exactly the
capability the document wants to isolate.

Implemented with a local normalizer so the baseline is independent of the
EquiCEval M1 code.
"""
from __future__ import annotations

import re
from typing import Tuple

from src.benchmark.baselines.base import BaselineResult


def _normalize_name(name: str) -> str:
    return re.sub(r"[\s_\-]+", "", name.lower())


def _constraint_signature(constraint) -> Tuple:
    coeffs = {}
    for name, coef in constraint.coeffs.items():
        key = _normalize_name(name)
        coeffs[key] = coeffs.get(key, 0.0) + float(coef)
    l1 = sum(abs(value) for value in coeffs.values())
    constant = float(constraint.constant)
    if l1 > 1e-12:
        coeffs = {key: value / l1 for key, value in coeffs.items()}
        constant = constant / l1
    return (tuple(sorted((k, round(v, 9)) for k, v in coeffs.items() if v != 0.0)),
            round(constant, 9), constraint.sense)


def _signature(ir) -> Tuple:
    variables = tuple(sorted(_normalize_name(n) for n in ir.variables))
    constraints = tuple(sorted(map(_constraint_signature, ir.constraints)))
    return variables, constraints


class CanonicalMatchBaseline:
    name = "canonical_match"

    def evaluate(self, ref_ir, cand_ir) -> BaselineResult:
        same = _signature(ref_ir) == _signature(cand_ir)
        return BaselineResult(verdict="certified" if same else "disproved",
                              score=0.0 if same else 1.0,
                              details={"kind": "normalized_signature_match"})
