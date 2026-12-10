"""Adapter for the Refai & Ahmed component-metric baseline (``src.baseline``).

RA has no native verdict, so its metric vector is reduced to a binary decision by
an explicit rule:

    faulty  <=>  Cons-R < 1  OR  Cons-RMSE > tau  OR  optimality-gap > tau

By default (``reference_source="pair"``) RA is scored against the *pair's* own
``reference_ir`` and the candidate optimum is solved for real, so the Opt-Gap and
Obj-RMSE signals are meaningful.  ``reference_source="registry"`` restores the
legacy ablation that scores against ``PROBLEMS_REGISTRY[family]``.

RA's component metrics are keyed by variable name, so a candidate that renders
``x_1_1`` for the reference's compact ``x11`` must be mapped before sampling.
``variable_mapping="normalize"`` (default) applies the repo's documented
normalized-name correspondence — the same approximation the original paper did by
hand — in *both* reference modes; ``variable_mapping="identity"`` is the strict
ablation that treats names literally.  Without normalization RA strawmans itself
and flags every cosmetic rename as faulty.

The binary decision is exposed in two stages so a threshold tuner can measure
each pair once and then sweep ``tau`` without re-solving: ``measure()`` returns
the raw component metrics plus a scalar ``violation_score(rule)``; ``score()``
applies the rule at the configured tolerance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from time import perf_counter
from typing import Dict, List, Optional

from src.baseline.evaluator import BaselineEvaluator
from src.baseline.ground_truth import (
    PROBLEMS_REGISTRY,
    ground_truth_from_ir,
    solve_ir_optimum,
)
from src.baseline.matching import match_constraints
from src.benchmark.verified_evaluation import ir_from_dict

from src.experiment.adapters.common import Decision, Pair


def _normalize(name: str) -> str:
    """Case- and separator-insensitive key that also collapses index markers.

    ``x_1`` / ``x1`` → ``x1`` and ``x_A1_R1`` / ``x_1_1`` / ``x11`` → ``x11``:
    the leading alpha prefix plus the trailing digit sequence identifies the
    variable regardless of whether the LLM wrote ``A1``/``R1`` labels or plain
    indices. Names without any digit (e.g. ``x_apple``) keep the full stripped
    form so distinct word-based names do not collide.
    """
    lowered = name.lower()
    digits = re.findall(r"\d+", lowered)
    if not digits:
        return re.sub(r"[^a-z0-9]", "", lowered)
    prefix = re.match(r"[a-z]+", lowered)
    head = prefix.group(0) if prefix else ""
    return head + "".join(digits)


def _name_map(candidate_variables, gt_variables):
    """Map candidate variable names onto ground-truth names by normalized form."""
    gt_by_norm = {_normalize(name): name for name in gt_variables}
    mapping = {}
    for name in candidate_variables:
        target = gt_by_norm.get(_normalize(name))
        if target is not None and target != name:
            mapping[name] = target
    return mapping


def _constraint_callable(constraint, name_map):
    coeffs = {}
    for var, coef in constraint.coeffs.items():
        target = name_map.get(var, var)
        coeffs[target] = coeffs.get(target, 0.0) + coef
    constant = constraint.constant

    def func(x, coeffs=coeffs, constant=constant):
        return sum(coef * x.get(var, 0.0) for var, coef in coeffs.items()) + constant

    return func


_GROUND_TRUTH_CACHE: Dict[str, object] = {}


def _ground_truth_for_reference(reference_ir: dict, seconds: float):
    """Build (and cache) the per-instance GroundTruthProblem for one reference."""
    key = hashlib.sha256(
        json.dumps(reference_ir, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest() + f"|{seconds}"
    cached = _GROUND_TRUTH_CACHE.get(key)
    if cached is None:
        cached = ground_truth_from_ir(ir_from_dict(reference_ir), time_limit=seconds)
        _GROUND_TRUTH_CACHE[key] = cached
    return cached


@dataclass
class RAMeasurement:
    """Raw Refai--Ahmed component metrics for one (reference, candidate) pair."""

    cons_precision: float
    cons_recall: float
    cons_rmse: float
    optimality_gap: Optional[float]
    obj_rmse: float
    candidate_optimal_val: Optional[float]
    solver_status: str
    renamed_variables: Dict[str, str] = field(default_factory=dict)
    reference_source: str = "pair"
    variable_mapping: str = "normalize"
    elapsed_seconds: float = 0.0

    def violation_score(self, rule: str) -> float:
        """Scalar violation magnitude for threshold tuning.

        Mirrors the disjunctive rule: the score is the largest active violation,
        so ``faulty <=> score > tau`` reproduces the fixed-tolerance decision.
        """
        terms: List[float] = []
        if rule != "solver-only":
            terms.append(max(0.0, 1.0 - self.cons_recall))
            terms.append(max(0.0, self.cons_rmse))
        if self.optimality_gap is not None:
            terms.append(abs(self.optimality_gap))
        if rule == "cons-precision":
            terms.append(max(0.0, 1.0 - self.cons_precision))
        return max(terms) if terms else 0.0


class _UnsupportedFamily(ValueError):
    pass


class RAAdapter:
    name = "ra"

    def __init__(self, tolerance: float = 1e-6, use_cons_precision: bool = False,
                 solver_only: bool = False, reference_source: str = "pair",
                 seconds: float = 30.0, variable_mapping: str = "normalize"):
        if reference_source not in {"pair", "registry"}:
            raise ValueError(f"unknown reference_source {reference_source!r}")
        if variable_mapping not in {"normalize", "identity"}:
            raise ValueError(f"unknown variable_mapping {variable_mapping!r}")
        self.tolerance = tolerance
        self.use_cons_precision = use_cons_precision
        self.solver_only = solver_only
        self.reference_source = reference_source
        self.seconds = seconds
        self.variable_mapping = variable_mapping

    def rule(self) -> str:
        if self.solver_only:
            return "solver-only"
        if self.use_cons_precision:
            return "cons-precision"
        return "primary"

    def measure(self, pair: Pair) -> RAMeasurement:
        candidate = ir_from_dict(pair.candidate_ir)
        started = perf_counter()

        if self.reference_source == "pair":
            gt = _ground_truth_for_reference(pair.reference_ir, self.seconds)
            candidate_optimal_val, solver_status = solve_ir_optimum(
                candidate, time_limit=self.seconds
            )
        else:
            if pair.family not in PROBLEMS_REGISTRY:
                raise _UnsupportedFamily(
                    f"no GroundTruthProblem for {pair.family!r}"
                )
            gt = PROBLEMS_REGISTRY[pair.family]
            candidate_optimal_val, solver_status = None, "registry-no-solve"

        if self.variable_mapping == "normalize":
            name_map: Dict[str, str] = _name_map(candidate.variables, gt.variables)
        else:
            name_map = {}

        cand_vars = {name_map.get(var, var) for var in candidate.variables}
        cand_cons = [(c.name, _constraint_callable(c, name_map))
                     for c in candidate.constraints]
        matched = match_constraints(
            [c.name for c in gt.constraints], [name for name, _ in cand_cons]
        )

        metrics = BaselineEvaluator(gt).evaluate_candidate(
            candidate_variables=cand_vars,
            candidate_constraints=cand_cons,
            candidate_optimal_val=candidate_optimal_val,
            matched_constraint_indices=matched,
        )
        elapsed = perf_counter() - started
        return RAMeasurement(
            cons_precision=float(metrics.cons_precision),
            cons_recall=float(metrics.cons_recall),
            cons_rmse=float(metrics.cons_rmse),
            optimality_gap=metrics.optimality_gap,
            obj_rmse=float(metrics.obj_rmse),
            candidate_optimal_val=candidate_optimal_val,
            solver_status=solver_status,
            renamed_variables=name_map,
            reference_source=self.reference_source,
            variable_mapping=self.variable_mapping,
            elapsed_seconds=elapsed,
        )

    def score(self, pair: Pair) -> Decision:
        try:
            measurement = self.measure(pair)
        except _UnsupportedFamily as exc:
            return Decision(pair.pair_id, self.name, "unsupported", {"reason": str(exc)})
        except (KeyError, TypeError, ValueError) as exc:
            return Decision(
                pair.pair_id, self.name, "unsupported",
                {"reason": f"{type(exc).__name__}: {exc}"},
            )

        score = measurement.violation_score(self.rule())
        faulty = score > self.tolerance
        return Decision(
            pair_id=pair.pair_id,
            method=self.name,
            outcome="faulty" if faulty else "equivalent",
            diagnostics={
                "cons_precision": measurement.cons_precision,
                "cons_recall": measurement.cons_recall,
                "cons_rmse": measurement.cons_rmse,
                "optimality_gap": measurement.optimality_gap,
                "obj_rmse": measurement.obj_rmse,
                "candidate_optimal_val": measurement.candidate_optimal_val,
                "solver_status": measurement.solver_status,
                "violation_score": score,
                "renamed_variables": measurement.renamed_variables,
                "reference_source": measurement.reference_source,
                "variable_mapping": measurement.variable_mapping,
            },
            cost={"elapsed_seconds": measurement.elapsed_seconds},
        )
