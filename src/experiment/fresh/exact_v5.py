"""P1 revision 3: equality objective proofs and integer lattice bijections.

The old P1 producer remains available for historical protocol regression.
All new paths require rational evidence and solver-free replay.
"""
from dataclasses import replace
from fractions import Fraction as Q

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.affine_objective import objective, check_objective_evidence
from src.equiceval.evidence import check_implication_certificate
from src.equiceval.replay import digest
from src.utils.solver_wrapper import QueryBudget
from . import exact as old

VERSION = "fresh-p1-v3"


def inverse(matrix):
    n = len(matrix)
    if not n or any(len(r) != n for r in matrix):
        raise old.Incomplete("square_bijection_required")
    work = [[Q(a) for a in r]+[Q(i == j) for j in range(n)] for i, r in enumerate(matrix)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if work[i][j]), None)
        if pivot is None:
            raise old.Incomplete("singular_lattice_mapping")
        work[j], work[pivot] = work[pivot], work[j]
        a = work[j][j]; work[j] = [x/a for x in work[j]]
        for i in range(n):
            if i != j and work[i][j]:
                a = work[i][j]; work[i] = [x-a*y for x, y in zip(work[i], work[j])]
    return [r[n:] for r in work]


def lattice_certificate(ref, cand, mapping):
    old.validate_map(ref, cand, mapping)
    left, right = (ref, cand) if mapping["direction"] == "reference_from_candidate" else (cand, ref)
    ln, rn = sorted(left.variables), sorted(right.variables)
    if len(ln) != len(rn) or set(mapping["expressions"]) != set(ln):
        raise old.Incomplete("integer_projection_requires_finite_enumeration")
    a = [[Q(str(mapping["expressions"][n]["coeffs"].get(v, 0))) for v in rn] for n in ln]
    b = [Q(str(mapping["expressions"][n].get("constant", 0))) for n in ln]
    if any(x.denominator != 1 for r in a for x in r) or any(x.denominator != 1 for x in b):
        raise old.Incomplete("nonintegral_lattice_mapping")
    inv = inverse(a)
    if any(x.denominator != 1 for r in inv for x in r):
        raise old.Incomplete("nonunimodular_mapping_requires_finite_enumeration")
    return {"left": ln, "right": rn, "matrix": [[str(x) for x in r] for r in a],
            "offset": list(map(str, b)), "inverse": [[str(x) for x in r] for r in inv]}


def equality_objective(reference, candidate, budget):
    """Reduce affine forms modulo equality rows, retaining exact multipliers."""
    names = sorted(reference.variables)
    equalities = [(i, c) for i, c in enumerate(reference.constraints) if c.sense == "=="]
    if not equalities:
        return None
    m = len(equalities)
    basis = []
    for j, (_, c) in enumerate(equalities):
        if budget.remaining <= 0:
            raise old.Incomplete("objective_equality_time_limit")
        vector = [Q(str(c.coeffs.get(n, 0))) for n in names]+[Q(str(c.constant))]
        weights = [Q(i == j) for i in range(m)]
        for pivot, row, coeffs in basis:
            factor = vector[pivot]
            vector = [a-factor*b for a, b in zip(vector, row)]
            weights = [a-factor*b for a, b in zip(weights, coeffs)]
        pivot = next((i for i, a in enumerate(vector[:-1]) if a), None)
        if pivot is None:
            if vector[-1]:
                return None  # inconsistent equalities need separate emptiness evidence
            continue
        factor = vector[pivot]
        basis.append((pivot, [a/factor for a in vector], [a/factor for a in weights]))
    def reduce(ir):
        f, b = objective(ir)
        vector = [Q(f.get(n, 0)) for n in names]+[Q(b)]
        weights = [Q(0)]*m
        for pivot, row, coeffs in basis:
            factor = vector[pivot]
            vector = [a-factor*b for a, b in zip(vector, row)]
            weights = [a+factor*b for a, b in zip(weights, coeffs)]
        return vector, weights
    f, fw = reduce(reference); g, gw = reduce(candidate)
    pivot = next((i for i, x in enumerate(g[:-1]) if x), None)
    a = f[pivot]/g[pivot] if pivot is not None else Q(1)
    if a <= 0 or any(x != a*y for x, y in zip(f[:-1], g[:-1])):
        return None
    b = f[-1]-a*g[-1]
    weights = [x-a*y for x, y in zip(fw, gw)]
    def certificate(sign):
        result = {}
        for (i, row), w in zip(equalities, weights):
            w *= sign
            if w:
                result[f"{i}:{row.name}:"+("+" if w > 0 else "-")] = str(abs(w))
        return {"kind": "rational_nonnegative_combination", "weights": result}
    evidence = {"status": "certified", "kind": "positive_affine_on_equalities", "a": str(a), "b": str(b),
                "upper": certificate(1), "lower": certificate(-1)}
    return evidence if check_objective_evidence(reference, candidate, evidence) else None


def context(ref, cand, mapping, budget, limits, lattice=False):
    if not lattice:
        return old.continuous_context(ref, cand, mapping, budget, limits, prefer_sparse=True)
    def relaxation(ir):
        variables = {n: replace(v, var_type="continuous",
            lower_bound=max(0, v.lower_bound) if v.var_type.lower() in {"binary", "bin"} else v.lower_bound,
            upper_bound=min(1, v.upper_bound) if v.var_type.lower() in {"binary", "bin"} else v.upper_bound)
            for n, v in ir.variables.items()}
        return replace(ir, variables=variables)
    ctx, traces = old.continuous_context(relaxation(ref), relaxation(cand), mapping, budget, limits, prefer_sparse=True)
    # Preserve integrality in exact point checks; LP implications remain sufficient.
    originals = {**{"r:"+n: v for n, v in ref.variables.items()}, **{"c:"+n: v for n, v in cand.variables.items()}}
    for k, ir in ctx.items():
        ctx[k] = replace(
            ir,
            variables={
                n: replace(
                    v,
                    var_type="integer" if originals[n].var_type.lower() in {"binary", "bin"} else originals[n].var_type,
                )
                for n, v in ir.variables.items()
            },
        )
    return ctx, traces


def produce(reference, candidate, mapping, budget, limits=old.LIMITS):
    ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
    old.validate_input(ref); old.validate_input(cand)
    if budget.remaining <= 0:
        raise old.Incomplete("pair_time_limit")
    all_int = all(old.kind(v) == "integer" for v in [*ref.variables.values(), *cand.variables.values()])
    lattice = None
    if all_int:
        try:
            # Preserve full integer-hull/value/argmin checks when the original
            # finite enumeration is affordable; LP containment is sufficient
            # but incomplete even for an identity integer map.
            proof = old.finite_evidence(ref, cand, mapping, limits)
        except old.Incomplete:
            lattice = lattice_certificate(ref, cand, mapping)
    if not all_int or lattice is not None:
        ctx, traces = context(ref, cand, mapping, budget, limits, lattice is not None)
        obligations = {n: old.contained(ctx[s], ctx[t], budget) for n, (s, t) in {
            "candidate_image": ("candidate", "image"), "forward": ("projected", "reference"),
            "backward": ("reference", "projected")}.items()}
        feasible = "false" if any(p["status"] == "false" for p in obligations.values()) else (
            "true" if all(p["status"] == "true" for p in obligations.values()) else "unknown")
        objective_proof = None
        if feasible == "true":
            objective_proof = equality_objective(ctx["f"], ctx["g"], budget)
            if objective_proof is None:
                objective_proof = old.AffineObjectiveOracle(ctx["f"], budget).evaluate(ctx["g"])
        profile = {"feasible_projected": feasible, "objective_affine":
            {"certified": "true", "disproved": "false", "unresolved": "unknown"}.get((objective_proof or {}).get("status"), "absent"),
            "optimal_value": "unknown", "optimizer_set": "unknown"}
        proof = {"kind": "lattice_bijection" if lattice else "rational_projection", "traces": traces,
                 "obligations": obligations, "objective": objective_proof, "profile": profile}
        if lattice:
            proof["lattice"] = lattice
    proof.update(version=VERSION, inputs=digest([reference, candidate]), mapping=mapping,
                 limits=dict(limits), verdict=old.verdict(proof["profile"]))
    return proof


def replay(reference, candidate, proof):
    if not isinstance(proof, dict):
        return False
    try:
        limits = proof["limits"]
        if (proof["version"] != VERSION or proof["inputs"] != digest([reference, candidate])
                or proof.get("verdict") not in {"certified", "disproved"}
                or set(limits) != set(old.LIMITS) or any(type(v) is not int or not 0 < v <= old.LIMITS[k] for k, v in limits.items())):
            return False
        ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
        old.validate_input(ref); old.validate_input(cand)
        all_int = all(old.kind(v) == "integer" for v in [*ref.variables.values(), *cand.variables.values()])
        if proof["kind"] == "finite_enumeration":
            if not all_int:
                return False
            expected = old.finite_evidence(ref, cand, proof["mapping"], limits)
            return all(proof.get(k) == v for k, v in expected.items()) and proof["verdict"] == old.verdict(expected["profile"])
        lattice = proof["kind"] == "lattice_bijection"
        if proof["kind"] not in {"lattice_bijection", "rational_projection"} or all_int != lattice:
            return False
        if lattice and proof["lattice"] != lattice_certificate(ref, cand, proof["mapping"]):
            return False
        ctx, traces = context(ref, cand, proof["mapping"], QueryBudget(60), limits, lattice)
        obligations = {"candidate_image": ("candidate", "image"), "forward": ("projected", "reference"),
                       "backward": ("reference", "projected")}
        obs = proof["obligations"]
        if traces != proof["traces"] or set(obs) != set(obligations) or not all(
                old.check_contained(ctx[s], ctx[t], obs[n]) for n, (s, t) in obligations.items()):
            return False
        feasible = "false" if any(p["status"] == "false" for p in obs.values()) else (
            "true" if all(p["status"] == "true" for p in obs.values()) else "unknown")
        obj = proof.get("objective")
        if obj and (feasible != "true" or obj["status"] in {"certified", "disproved"}
                    and not check_objective_evidence(ctx["f"], ctx["g"], obj)):
            return False
        expected = {"feasible_projected": feasible, "objective_affine":
            {"certified": "true", "disproved": "false", "unresolved": "unknown"}.get((obj or {}).get("status"), "absent"),
            "optimal_value": "unknown", "optimizer_set": "unknown"}
        return proof["profile"] == expected and proof["verdict"] == old.verdict(expected)
    except (AttributeError, ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError):
        return False
