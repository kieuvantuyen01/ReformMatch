"""Tests for the Fourier--Motzkin improvements used by the projection layer.

See ``docs/projection_techniques_research.md`` §2: variable elimination order
and redundancy removal are the two knobs that control the intermediate blow-up
of Fourier--Motzkin elimination (Imbert 1993; Jing et al. 2024; Khanna 2026).
"""

from __future__ import annotations

import pytest

from src.equiceval.canonical_ir import (
    AffineExpression,
    CanonicalConstraint,
    CanonicalIR,
    CanonicalVariable,
    ProjectionCertificate,
    _drop_implied_rows,
    _elimination_cost,
)


def _row(name, coeffs, constant, sense="<="):
    return CanonicalConstraint(name, dict(coeffs), constant, sense)


def _var(name, lb=0.0, ub=float("inf")):
    return CanonicalVariable(name, "continuous", lb, ub)


def test_redundancy_removal_keeps_only_the_tightest_parallel_row():
    rows = [
        _row("loose", {"x": 1}, -3),          # x <= 3
        _row("tight", {"x": 2}, -4),          # 2x <= 4  (x <= 2)
        _row("other", {"y": 1}, -1),          # y <= 1
    ]
    kept = _drop_implied_rows(rows)
    names = {row.name for row in kept}
    assert "tight" in names
    assert "loose" not in names
    assert "other" in names


def test_redundancy_removal_deduplicates_identical_rows():
    rows = [_row("a", {"x": 1}, -1), _row("b", {"x": 1}, -1)]
    kept = _drop_implied_rows(rows)
    assert len(kept) == 1


def test_redundancy_removal_never_touches_different_support():
    rows = [_row("a", {"x": 1}, -1), _row("b", {"x": 1, "y": 1}, -1)]
    assert len(_drop_implied_rows(rows)) == 2


def test_elimination_cost_prefers_the_cheapest_variable():
    rows = [
        _row("a", {"x": 1}, -1),
        _row("b", {"x": -1}, -1),
        _row("c", {"x": 1, "y": 1}, -1),
        _row("d", {"x": 1, "y": -1}, -2),
        _row("e", {"x": -1, "y": 1}, -2),
    ]
    assert _elimination_cost(rows, "y") < _elimination_cost(rows, "x")


def _diet_like_pair(groups=3, per_group=10):
    """A small aggregate instance shaped like the Diet abstentions."""
    candidates = {
        f"y{group}_{index}": _var(f"y{group}_{index}")
        for group in range(groups)
        for index in range(per_group)
    }
    candidate = CanonicalIR(
        problem_name="diet_candidate",
        variables=candidates,
        constraints=[
            _row(
                "budget",
                {
                    name: float(2 + group)
                    for name in candidates
                    for group in [int(name[1])]
                },
                -10.0,
            ),
            _row(
                "demand",
                {name: -1.0 for name in candidates},
                -1.0,
            ),
        ],
        objective_sense="minimize",
        objective_coeffs={},
    )
    reference = CanonicalIR(
        problem_name="diet_reference",
        variables={f"x{group}": _var(f"x{group}") for group in range(groups)},
        constraints=[
            _row("budget", {f"x{group}": float(2 + group) for group in range(groups)}, -10.0),
            _row("demand", {f"x{group}": -1.0 for group in range(groups)}, -1.0),
        ],
        objective_sense="minimize",
        objective_coeffs={},
    )
    eliminations = {
        f"x{group}": AffineExpression(
            {
                f"y{group}_{index}": 1.0
                for index in range(per_group)
            },
            0.0,
        )
        for group in range(groups)
    }
    certificate = ProjectionCertificate(
        is_verified=True,
        ref_eliminations=eliminations,
        existential_variables={name: "aggregate fibre" for name in candidates},
        detection_method="test",
        mapping_status="verified",
    )
    return certificate, candidate, reference


def test_aggregate_projection_stays_small():
    certificate, candidate, reference = _diet_like_pair()
    projected = certificate.project_ir(candidate, reference)
    # The naive elimination order produced millions of rows on the real Diet
    # instance (14_167_696 > 10_000); ordering plus redundancy removal keeps
    # this system two orders of magnitude below the guard.
    assert len(projected.constraints) < 100
    assert all(
        name.startswith("x") for row in projected.constraints for name in row.coeffs
    )


def test_aggregate_projection_preserves_known_points():
    certificate, candidate, reference = _diet_like_pair()
    projected = certificate.project_ir(candidate, reference)

    def satisfies(ir, point):
        for row in ir.constraints:
            value = sum(
                coefficient * point[name]
                for name, coefficient in row.coeffs.items()
            ) + row.constant
            if row.sense == "<=" and value > 1e-9:
                return False
            if row.sense == "==" and abs(value) > 1e-9:
                return False
        return True

    feasible = {"x0": 1.0, "x1": 1.0, "x2": 1.0}          # 2+3+4 = 9 <= 10, sum 3 >= 1
    infeasible = {"x0": 10.0, "x1": 10.0, "x2": 10.0}     # 90 > 10
    assert satisfies(projected, feasible)
    assert not satisfies(projected, infeasible)
