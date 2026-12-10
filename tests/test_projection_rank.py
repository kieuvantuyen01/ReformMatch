"""Tests for the over-determined (rank-aware) mapping path.

See ``docs/projection_techniques_research.md`` §3.  A mapping with more
reference coordinates than candidate coordinates is only usable when the
reference model provably lies in the affine image of the map; otherwise the
partial inverse would silently restrict the reference and could manufacture
false equivalences.
"""

from __future__ import annotations

from fractions import Fraction

import pytest

from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR, CanonicalVariable
from src.equiceval.llm_mapping import (
    MappingProposal,
    ProposalValidationError,
    compile_mapping_proposal,
    reference_implies_equations,
)
from src.utils.solver_wrapper import QueryBudget


def _var(name, kind="continuous", lb=-float("inf"), ub=float("inf")):
    return CanonicalVariable(name, kind, lb, ub)


def _reference(*, with_link: bool):
    """Reference in (p, q, r) where the map has rank two.

    ``q + r = 1`` is the image relation: the mapping ``p=p, q=q, r=1-q`` only
    covers reference points that satisfy it.
    """
    rows = [
        CanonicalConstraint("p_hi", {"p": 1}, -5, "<="),
        CanonicalConstraint("q_hi", {"q": 1}, -1, "<="),
        CanonicalConstraint("q_lo", {"q": -1}, 0, "<="),
        CanonicalConstraint("r_hi", {"r": 1}, -1, "<="),
        CanonicalConstraint("r_lo", {"r": -1}, 0, "<="),
    ]
    if with_link:
        rows.append(CanonicalConstraint("link", {"q": 1, "r": 1}, -1, "=="))
    return CanonicalIR(
        problem_name="reference",
        variables={
            "p": _var("p", lb=0, ub=5),
            "q": _var("q", lb=0, ub=1),
            "r": _var("r", lb=0, ub=1),
        },
        constraints=rows,
        objective_sense="minimize",
        objective_coeffs={"p": 1.0},
    )


def _candidate():
    return CanonicalIR(
        problem_name="candidate",
        variables={"p": _var("p", lb=0, ub=5), "q": _var("q", lb=0, ub=1)},
        constraints=[
            CanonicalConstraint("p_hi", {"p": 1}, -5, "<="),
            CanonicalConstraint("q_hi", {"q": 1}, -1, "<="),
            CanonicalConstraint("q_lo", {"q": -1}, 0, "<="),
        ],
        objective_sense="minimize",
        objective_coeffs={"p": 1.0},
    )


def _proposal():
    return MappingProposal(
        rank=1,
        relation_types=("rename", "complement"),
        reference_from_candidate={
            "p": {"coeffs": {"p": "1"}, "constant": "0"},
            "q": {"coeffs": {"q": "1"}, "constant": "0"},
            "r": {"coeffs": {"q": "-1"}, "constant": "1"},
        },
        project_out=(),
    )


def _accept(_equations):
    return True, ""


def test_overdetermined_map_is_rejected_without_image_check():
    with pytest.raises(ProposalValidationError) as error:
        compile_mapping_proposal(_proposal(), _reference(with_link=True), _candidate())
    assert "overdetermined_mapping_requires_reference_image_check" in str(error.value)


def test_overdetermined_map_compiles_when_image_relation_is_implied():
    reference, candidate = _reference(with_link=True), _candidate()
    compiled = compile_mapping_proposal(
        _proposal(), reference, candidate,
        implied_equations_check=_accept,
    )
    assert compiled.certificate.is_verified
    substitutions = compiled.exact_candidate_from_reference
    assert set(substitutions) == {"p", "q"}
    assert substitutions["q"]["coeffs"] == {"q": "1"}
    # r is recovered from q, so the inverse must express p and q only.
    assert "r" not in substitutions
    projected = compiled.certificate.project_ir(candidate, reference)
    image_row, = [row for row in projected.constraints if row.name == "_elim_r"]
    assert (image_row.coeffs, image_row.constant, image_row.sense) == ({"q": 1, "r": 1}, -1, "==")


def test_overdetermined_map_fails_closed_when_image_relation_is_missing():
    seen = []

    def reject(equations):
        seen.extend(equations)
        return False, "reference_can_leave_image"

    with pytest.raises(ProposalValidationError) as error:
        compile_mapping_proposal(
            _proposal(), _reference(with_link=False), _candidate(),
            implied_equations_check=reject,
        )
    assert "reference_does_not_imply_mapping_image" in str(error.value)
    # The null-space relation q + r = 1 must be the equation under test.
    assert seen
    coefficients, constant = seen[0]
    assert coefficients == {"p": Fraction(0)} or set(coefficients) == {"q", "r"}
    assert Fraction(constant) == Fraction(1)


def test_reference_implies_equations_uses_the_solver():
    budget = QueryBudget(30.0, None)
    implied, reason = reference_implies_equations(
        _reference(with_link=True),
        [({"q": Fraction(1), "r": Fraction(1)}, Fraction(1))],
        budget,
    )
    assert implied, reason
    implied, reason = reference_implies_equations(
        _reference(with_link=False),
        [({"q": Fraction(1), "r": Fraction(1)}, Fraction(1))],
        budget,
    )
    assert not implied
    assert reason == "image_equation_not_exactly_certified"
