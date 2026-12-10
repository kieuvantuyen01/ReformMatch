"""Development candidate for the next ReformMatch confirmation."""
from contextlib import ExitStack
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from math import gcd, lcm
import re
from unittest.mock import patch

import z3

from src.equiceval.affine_objective import objective, residual
from src.equiceval.replay import digest
from src.experiment.fresh import exact, method, verification
from src.experiment.fresh.search import PhaseBudget
from tools import fresh_v6_verifier as previous

VERSION = "reformmatch-v7-proof-v1"
LEGACY_FIND = exact.find_implication_certificate
LEGACY_PROPOSALS = method.proposals
INDEXED = re.compile(r"(.+?)_([0-9]+(?:_[0-9]+){1,2})")


def number(value):
    return z3.RealVal(str(value))


dual = previous.dual


def implication(source, target, budget, phase):
    existing = LEGACY_FIND(source, target, budget, phase)
    if existing is not None or budget.remaining <= .001:
        return existing
    return dual(source, target, budget, phase + "_rational")


class RationalObjective(exact.AffineObjectiveOracle):
    def evaluate(self, candidate):
        prior = super().evaluate(candidate)
        if prior.get("status") != "unresolved" or self.budget.remaining <= .001:
            return prior
        source = self.reference
        coords = {n: (z3.Int if exact.kind(v) == "integer" else z3.Real)(f"value_{i}")
                  for i, (n, v) in enumerate(source.variables.items())}

        def expression(coeffs, offset):
            return z3.Sum([x * number(coeffs[n]) for n, x in coords.items() if n in coeffs]) + number(offset)

        def value(form, point):
            coeffs, offset = form
            return sum((a * point[n] for n, a in coeffs.items()), offset)

        constraints = [expression(row.coeffs, row.constant) <= 0 for _, row in previous.constraint_rows(source)]
        first = previous.rational_query(self.budget, "rational_objective_first", constraints, coords)
        if first is None:
            return prior
        f, g = objective(source), objective(candidate)
        first_f, first_g = value(f, first), value(g, first)
        different = expression(*g) != number(first_g)
        second = previous.rational_query(self.budget, "rational_objective_second", [*constraints, different], coords)
        a = Fraction(1) if second is None else (value(f, second) - first_f) / (value(g, second) - first_g)
        if a <= 0:
            return prior
        b = first_f - a * first_g
        row = residual(source, candidate, a, b)
        opposite = exact.CanonicalConstraint(row.name, {n: -x for n, x in row.coeffs.items()}, -row.constant, "<=")
        upper = dual(source, row, self.budget, "rational_objective_upper")
        lower = dual(source, opposite, self.budget, "rational_objective_lower") if upper is not None else None
        proof = {"status": "certified", "kind": "positive_affine_on_rational_polyhedron",
                 "a": str(a), "b": str(b), "upper": upper, "lower": lower}
        return proof if lower is not None and previous.check_objective_evidence(source, candidate, proof) else prior


def integer_violation(source, target):
    """Encode strict violation by the smallest attainable lattice threshold."""
    coefficients = {n: Fraction(str(a)) for n, a in target.coeffs.items() if a}
    if not coefficients or any(exact.kind(source.variables[name]) != "integer" for name in coefficients):
        return None
    scale = lcm(*(a.denominator for a in coefficients.values()))
    spacing = gcd(*(int(a * scale) for a in coefficients.values()))
    prior = -Fraction(str(target.constant)) * scale / spacing
    first = Fraction((prior.numerator // prior.denominator + 1) * spacing, scale)
    row = exact.CanonicalConstraint("strict_integer_violation", {n: -a for n, a in coefficients.items()}, first, "<=")
    return replace(source, constraints=[*source.constraints, row])


def replay(reference, candidate, proof):
    if not isinstance(proof, dict) or not proof:
        return False
    if proof.get("version") != VERSION:
        return previous.replay(reference, candidate, proof)
    if proof.get("kind") != "binary_containment":
        return False
    with patch.object(previous, "violating_integer_region", integer_violation):
        return previous.replay(reference, candidate, {**proof, "version": previous.VERSION})


class Verifier:
    def __init__(self):
        self.delegate = previous.Verifier(with_binary=True)
        self.paths = self.delegate.paths

    def verify(self, reference, candidate, mapping, budget, *, projection="P1", settings=None):
        with ExitStack() as stack:
            for module, name, replacement in (
                (exact, "find_implication_certificate", implication),
                (exact, "AffineObjectiveOracle", RationalObjective),
                (previous, "find_implication_certificate", implication),
                (previous, "violating_integer_region", integer_violation),
            ):
                stack.enter_context(patch.object(module, name, replacement))
            proof = self.delegate.verify(reference, candidate, mapping, budget, projection=projection, settings=settings)
        if proof["version"] == previous.VERSION and proof["kind"] == "binary_containment":
            proof["version"] = VERSION
        return proof


def indices(model):
    prefix = None
    table = {}
    for name in model.variables:
        match = INDEXED.fullmatch(name)
        if match is None:
            return {}
        stem, coordinates = match.groups()
        labels = tuple(map(int, coordinates.split("_")))
        if prefix is None:
            prefix = stem
        if prefix != stem or labels in table or (table and len(next(iter(table))) != len(labels)):
            return {}
        table[labels] = name
    return table


def index_maps(ref, cand):
    a, b = indices(ref), indices(cand)
    if not a or len(a) != len(b):
        return
    for order in permutations(range(len(next(iter(a))))):
        expressions = {}
        for i, name in a.items():
            target = b.get(tuple(i[j] for j in order))
            if target is None or exact.kind(ref.variables[name]) != exact.kind(cand.variables[target]):
                break
            expressions[name] = {"coeffs": {target: "1"}, "constant": "0"}
        else:
            yield {"direction": "reference_from_candidate", "expressions": expressions}


def proposals(ref, cand, grammar, graph, budget, max_hypotheses=None, settings=None):
    if grammar != "G1":
        yield from LEGACY_PROPOSALS(ref, cand, grammar, graph, budget, max_hypotheses, settings)
        return
    maximum = max_hypotheses if max_hypotheses is not None else settings["resources"]["max_hypotheses"]
    seen = set()
    prefix = PhaseBudget(budget, min(8, budget.remaining * .2))
    for mapping in index_maps(ref, cand):
        if len(seen) >= maximum or prefix.remaining <= 0:
            break
        signature = digest(mapping)
        if signature not in seen:
            seen.add(signature)
            budget.proposal_phase = prefix
            yield mapping
    budget.proposal_phase = None
    left = maximum - len(seen)
    if left > 0:
        for mapping in LEGACY_PROPOSALS(ref, cand, grammar, graph, budget, left, settings):
            if digest(mapping) not in seen:
                yield mapping


def evaluate(record, *, task, budget_seconds, config, study, indexed=True):
    verifier = Verifier()
    with ExitStack() as stack:
        stack.enter_context(patch.object(verification, "verify", verifier.verify))
        stack.enter_context(patch.object(verification, "replay_proof", replay))
        if indexed:
            stack.enter_context(patch.object(method, "proposals", proposals))
        answer = method.evaluate(record, "g1_p1_graph_feedback", task=task, seconds=budget_seconds,
                                 settings=config, study=study)
    answer["method"] = "reformmatch_v7" if indexed else "reformmatch_v7_verifier"
    answer["verification_paths"] = dict(verifier.paths)
    return answer
