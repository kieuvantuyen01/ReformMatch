"""Exact coverage of an affine section's candidate image.

Substituting y = Bx+c is insufficient when B is not onto: it can silently
discard candidate points (in particular by fixing an epigraph variable).
Every left-null equation of B must hold on the full candidate feasible set.
Discovery may use a solver; replay only checks rational row combinations.
"""
from fractions import Fraction
from collections import Counter

from src.equiceval.canonical_ir import CanonicalConstraint
from src.equiceval.evidence import (
    check_implication_certificate, find_implication_certificate,
)


def candidate_image_obligations(reference, candidate, projection):
    from src.equiceval.llm_mapping import _left_null_space
    names = sorted(projection.affine_substitutions)
    coordinates = sorted(reference.variables)
    supports = [{x for x, a in projection.affine_substitutions[n].coeffs.items() if a}
                for n in names]
    usage = Counter(x for support in supports for x in support)
    # A private nonzero column in every row proves full row rank exactly.
    # This common rename/scale/group case needs no dense elimination.
    if all(any(usage[x] == 1 for x in support) for support in supports):
        return []
    matrix = [[Fraction(str(projection.affine_substitutions[n].coeffs.get(x, 0)))
               for x in coordinates] for n in names]
    offsets = [Fraction(str(projection.affine_substitutions[n].constant)) for n in names]
    obligations = []
    for vector in _left_null_space(matrix):
        coeffs = {n: a for n, a in zip(names, vector) if a}
        constant = -sum(a*b for a, b in zip(vector, offsets))
        for sign in (1, -1):
            obligations.append(CanonicalConstraint(
                "candidate_image", {n: sign*a for n, a in coeffs.items()},
                sign*constant, "<=",
            ))
    return obligations


def find_candidate_image_certificate(reference, candidate, projection, budget):
    entries = []
    for row in candidate_image_obligations(reference, candidate, projection):
        certificate = find_implication_certificate(candidate, row, budget, "candidate_image")
        if certificate is None:
            return None
        entries.append({"coeffs": {n: str(a) for n, a in row.coeffs.items()},
                        "constant": str(row.constant), "certificate": certificate})
    return {"kind": "exact_candidate_affine_image", "obligations": entries}


def check_candidate_image_certificate(reference, candidate, projection, proof):
    targets = candidate_image_obligations(reference, candidate, projection)
    # Backwards compatibility is safe only when there is no missing obligation.
    if proof is None:
        return not targets
    if proof.get("kind") != "exact_candidate_affine_image":
        return False
    entries = proof.get("obligations") or []
    if len(entries) != len(targets):
        return False
    for row, entry in zip(targets, entries):
        if ({n: Fraction(str(a)) for n, a in entry.get("coeffs", {}).items()} != row.coeffs
                or Fraction(str(entry.get("constant", 0))) != row.constant
                or not check_implication_certificate(candidate, row, entry.get("certificate") or {})):
            return False
    return True
