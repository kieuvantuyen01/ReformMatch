"""P1: rational projection and finite-domain evidence, with solver-free replay.

Maps are explicit relations, in either direction. Inverse maps must determine
every reference coordinate. Projection never substitutes an auxiliary optimum.
The replay shares this rational implementation with the producer; the study
oracle in oracle.py is a separate Z3 implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as Q
from itertools import product
from math import ceil, floor, isfinite, prod
from time import perf_counter

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.canonical_ir import CanonicalIR, CanonicalVariable, CanonicalConstraint
from src.equiceval.evidence import (find_implication_certificate, check_implication_certificate,
                                    find_infeasibility_certificate, check_infeasibility_certificate,
                                    point_is_feasible, snapped_point)
from src.equiceval.affine_objective import AffineObjectiveOracle, check_objective_evidence
from src.equiceval.llm_mapping import _matrix_rank
from src.equiceval.replay import digest
from src.utils.solver_wrapper import QueryBudget

VERSION = "fresh-p1-v2"
LIMITS = {"continuous_aux": 4, "derived_rows": 20000, "integer_box_points": 4096}
INTEGER = {"int", "integer", "bin", "binary"}


class Incomplete(ValueError):
    pass


def kind(v):
    return "integer" if v.var_type.lower() in INTEGER else "continuous"


def validate_input(ir):
    if ir.objective_sense not in {"minimize", "maximize"}:
        raise Incomplete("unsupported_objective_sense")
    if any(ir.metadata.get(key) for key in ("nonlinear", "has_nonlinear_terms", "unsupported_features")):
        raise Incomplete("unsupported_input_semantics")
    names = set(ir.variables)
    for v in ir.variables.values():
        if v.var_type.lower() not in INTEGER | {"continuous", "cont", "real"}:
            raise Incomplete("unsupported_variable_type")
        if str(v.lower_bound).lower() in {"inf", "+inf", "infinity", "+infinity"} or str(v.upper_bound).lower() in {"-inf", "-infinity"}:
            raise Incomplete("unsupported_infinite_bound_direction")
        for bound in (v.lower_bound, v.upper_bound):
            if str(bound).lower() not in {"inf", "-inf"}:
                Q(str(bound))
    for constraint in ir.constraints:
        if constraint.sense not in {"<=", ">=", "=="} or set(constraint.coeffs)-names:
            raise Incomplete("invalid_constraint")
        for a in [*constraint.coeffs.values(), constraint.constant]:
            Q(str(a))
    if set(ir.objective_coeffs)-names:
        raise Incomplete("undeclared_objective_variable")
    for a in [*ir.objective_coeffs.values(), ir.objective_constant]:
        Q(str(a))


def expression(e, point):
    return sum((Q(str(a))*point[n] for n, a in e["coeffs"].items()), Q(str(e.get("constant", 0))))


def validate_map(ref, cand, mapping):
    direction = mapping.get("direction")
    if direction not in {"candidate_from_reference", "reference_from_candidate"}:
        raise ValueError("invalid_mapping_direction")
    left, right = (cand, ref) if direction == "candidate_from_reference" else (ref, cand)
    exprs = mapping["expressions"]
    if not exprs or not set(exprs) <= set(left.variables):
        raise ValueError("invalid_mapping_coordinate")
    for e in exprs.values():
        if not set(e["coeffs"]) <= set(right.variables):
            raise ValueError("invalid_mapping_support")
        for a in [*e["coeffs"].values(), e.get("constant", 0)]:
            Q(str(a))
    if direction == "reference_from_candidate":
        if set(exprs) != set(ref.variables):
            raise Incomplete("reference_coordinates_not_covered")
    else:
        matrix = [[Q(str(exprs[y]["coeffs"].get(x, 0))) for x in sorted(ref.variables)]
                  for y in sorted(exprs)]
        if _matrix_rank(matrix) != len(ref.variables):
            raise Incomplete("inverse_relation_does_not_determine_reference")


@dataclass
class Row:
    a: dict
    b: Q = Q(0)
    equality: bool = False
    priority: bool = False

    def encoded(self):
        return {"coeffs": {n: str(v) for n, v in sorted(self.a.items()) if v},
                "constant": str(self.b), "equality": self.equality}


def rows(ir, prefix=""):
    result = []
    for c in ir.constraints:
        sign = -1 if c.sense == ">=" else 1
        if c.sense not in {"<=", ">=", "=="}:
            raise ValueError("unsupported_row_sense")
        result.append(Row({prefix+n: sign*Q(str(a)) for n, a in c.coeffs.items() if Q(str(a))},
                          sign*Q(str(c.constant)), c.sense == "=="))
    for n, v in ir.variables.items():
        lo, hi = v.lower_bound, v.upper_bound
        if v.var_type.lower() in {"bin", "binary"}:
            lo, hi = max(0, lo), min(1, hi)
        if isfinite(lo):
            result.append(Row({prefix+n: Q(-1)}, Q(str(lo))))
        if isfinite(hi):
            result.append(Row({prefix+n: Q(1)}, -Q(str(hi))))
    return result


def canonical(rs):
    unique = {}
    for r in rs:
        a = {n: v for n, v in r.a.items() if v}
        if not a and ((r.equality and r.b == 0) or (not r.equality and r.b <= 0)):
            continue
        scale = abs(next(iter(sorted(a.items())))[1]) if a else abs(r.b)
        t = Row({n: v/scale for n, v in a.items()}, r.b/scale, r.equality, r.priority)
        if t.equality and a and t.a[sorted(a)[0]] < 0:
            t = Row({n: -v for n, v in t.a.items()}, -t.b, True, t.priority)
        key = digest(t.encoded())
        if key not in unique or t.priority or not unique[key].priority:
            unique[key] = t
    return [unique[k] for k in sorted(unique)]


def project(rs, eliminate, budget, limits=LIMITS, *, prefer_sparse=False):
    """Equality substitution, then complete Fourier--Motzkin (no row sampling)."""
    rs, remaining, trace = canonical(rs), set(eliminate), []
    while remaining:
        if budget.remaining <= 0:
            raise Incomplete("projection_time_limit")
        pivots = [(n, r) for n in sorted(remaining) for r in rs if r.equality and r.a.get(n)]
        if prefer_sparse:
            pivots.sort(key=lambda item: (not item[1].priority, len(item[1].a), item[0], digest(item[1].encoded())))
        if pivots:
            n, pivot = pivots[0]
            output = []
            for r in rs:
                factor = r.a.get(n, 0)/pivot.a[n]
                output.append(Row({v: r.a.get(v, 0)-factor*pivot.a.get(v, 0)
                                   for v in set(r.a) | set(pivot.a) if v != n},
                                  r.b-factor*pivot.b, r.equality, r.priority))
            op = "equality_substitution"
        else:
            if len(remaining) > limits["continuous_aux"]:
                raise Incomplete("continuous_aux_limit")
            n = min(remaining, key=lambda v: (sum(r.a.get(v, 0)>0 for r in rs)*
                                              sum(r.a.get(v, 0)<0 for r in rs), v))
            positive = [r for r in rs if r.a.get(n, 0)>0]
            negative = [r for r in rs if r.a.get(n, 0)<0]
            output = [r for r in rs if not r.a.get(n)]
            if len(output)+len(positive)*len(negative) > limits["derived_rows"]:
                raise Incomplete("projection_row_limit")
            for p in positive:
                for m in negative:
                    output.append(Row({v: p.a.get(v, 0)/p.a[n]-m.a.get(v, 0)/m.a[n]
                                       for v in set(p.a) | set(m.a) if v != n},
                                      p.b/p.a[n]-m.b/m.a[n]))
            op = "fourier_motzkin"
        remaining.remove(n)
        rs = canonical(output)
        if len(rs) > limits["derived_rows"]:
            raise Incomplete("projection_row_limit")
        trace.append({"operation": op, "variable": n, "rows": len(rs),
                      "digest": digest([r.encoded() for r in rs])})
    return rs, trace


def relation_rows(mapping):
    left, right = (("c:", "r:") if mapping["direction"] == "candidate_from_reference" else ("r:", "c:"))
    return [Row({**{right+n: -Q(str(a)) for n, a in e["coeffs"].items()}, left+y: Q(1)},
                -Q(str(e.get("constant", 0))), True) for y, e in sorted(mapping["expressions"].items())]


def poly_ir(rs, variables, name="projection"):
    return CanonicalIR(name, variables,
        [CanonicalConstraint(f"row{i}", r.a, r.b, "==" if r.equality else "<=") for i, r in enumerate(rs)],
        "minimize", {})


def renamed_variables(ir, prefix):
    return {
        prefix+n: replace(
            v,
            name=prefix+n,
            var_type="integer" if v.var_type.lower() in {"binary", "bin"} else v.var_type,
            lower_bound=-float("inf"),
            upper_bound=float("inf"),
        )
        for n, v in ir.variables.items()
    }


def continuous_context(ref, cand, mapping, budget, limits, *, prefer_sparse=False):
    validate_map(ref, cand, mapping)
    # Mixed domains are safe only under signed, integral coordinate bijections.
    # General lattice maps go through the complete finite-domain branch instead.
    if any(kind(v) == "integer" for v in [*ref.variables.values(), *cand.variables.values()]):
        left, right = (cand, ref) if mapping["direction"] == "candidate_from_reference" else (ref, cand)
        used = []
        for n, e in mapping["expressions"].items():
            discrete = kind(left.variables[n]) == "integer"
            support = {v: Q(str(a)) for v, a in e["coeffs"].items() if Q(str(a))}
            if discrete:
                if (len(support) != 1 or next(iter(support.values())) not in {-1, 1}
                        or kind(right.variables[next(iter(support))]) != "integer"
                        or Q(str(e.get("constant", 0))).denominator != 1):
                    raise Incomplete("mixed_lattice_mapping_not_supported")
                used.extend(support)
            elif any(kind(right.variables[v]) == "integer" for v in support):
                raise Incomplete("mixed_lattice_mapping_not_supported")
        if len(used) != len(set(used)) or set(used) != {n for n, v in right.variables.items() if kind(v) == "integer"}:
            raise Incomplete("integer_projection_in_mixed_model_not_supported")
        if {n for n, v in left.variables.items() if kind(v) == "integer"} - set(mapping["expressions"]):
            raise Incomplete("integer_projection_in_mixed_model_not_supported")
    rel = relation_rows(mapping)
    if prefer_sparse:
        rel = [replace(r, priority=True) for r in rel]
    matrix = [[r.a.get("c:"+n, Q(0)) for n in sorted(cand.variables)] for r in rel]
    if len(cand.variables)-_matrix_rank(matrix) > limits["continuous_aux"]:
        raise Incomplete("continuous_aux_limit")
    joint_rows = rows(cand, "c:") + rel
    projected, trace = project(joint_rows, ["c:"+n for n in cand.variables], budget, limits, prefer_sparse=prefer_sparse)
    image, image_trace = project(rel, ["r:"+n for n in ref.variables], budget, limits, prefer_sparse=prefer_sparse)
    rv, cv = renamed_variables(ref, "r:"), renamed_variables(cand, "c:")
    joint = poly_ir(joint_rows, {**rv, **cv}, "joint")
    f = {"r:"+n: Q(str(a))*(1 if ref.objective_sense == "minimize" else -1)
         for n, a in ref.objective_coeffs.items()}
    g = {"c:"+n: Q(str(a))*(1 if cand.objective_sense == "minimize" else -1)
         for n, a in cand.objective_coeffs.items()}
    f_ir = replace(joint, objective_coeffs=f, objective_constant=Q(str(ref.objective_constant))*(1 if ref.objective_sense == "minimize" else -1))
    g_ir = replace(joint, objective_coeffs=g, objective_constant=Q(str(cand.objective_constant))*(1 if cand.objective_sense == "minimize" else -1))
    rpoly = poly_ir(rows(ref, "r:"), rv, "reference")
    cpoly = poly_ir(rows(cand, "c:"), cv, "candidate")
    ppoly, ipoly = poly_ir(projected, rv), poly_ir(image, cv, "image")
    return {"reference": rpoly, "candidate": cpoly, "projected": ppoly, "image": ipoly,
            "f": f_ir, "g": g_ir}, {"projection": trace, "image": image_trace}


def leq(ir):
    result = []
    for r in ir.constraints:
        result.append(r)
        if r.sense == "==":
            result.append(CanonicalConstraint(r.name+"-", {n: -a for n, a in r.coeffs.items()}, -r.constant, "<="))
    return result


def contained(source, target, budget, *, continue_rows=False):
    certificates = []
    for row in leq(target):
        if continue_rows and budget.remaining <= 0:
            return {"status": "unknown", "reason": "containment_not_proved"}
        certificate = find_implication_certificate(source, row, budget, "fresh_containment")
        if certificate is None:
            answer = budget.solve("fresh_witness", var_specs={n: (v.var_type, v.lower_bound, v.upper_bound) for n, v in source.variables.items()},
                objective_coeffs=row.coeffs, objective_sense="maximize",
                constraints_list=[(c.coeffs, c.sense, -c.constant) for c in source.constraints])
            point = snapped_point(answer.variable_values or {})
            if set(point) == set(source.variables) and point_is_feasible(source, point, snap=False, tolerance=0):
                if sum((Q(str(a))*point[n] for n, a in row.coeffs.items()), Q(str(row.constant))) > 0:
                    return {"status": "false", "point": {n: str(v) for n, v in point.items()}}
            if not continue_rows:
                return {"status": "unknown", "reason": "containment_not_proved"}
        certificates.append(certificate)
    if None in certificates:
        return {"status": "unknown", "reason": "containment_not_proved"}
    return {"status": "true", "certificates": certificates}


def check_contained(source, target, proof):
    if proof["status"] == "true":
        return len(proof["certificates"]) == len(leq(target)) and all(
            check_implication_certificate(source, r, c) for r, c in zip(leq(target), proof["certificates"]))
    if proof["status"] == "false":
        p = {n: Q(str(v)) for n, v in proof["point"].items()}
        return set(p) == set(source.variables) and point_is_feasible(source, p, snap=False, tolerance=0) and any(
            sum((Q(str(a))*p[n] for n, a in r.coeffs.items()), Q(str(r.constant))) > 0 for r in leq(target))
    return proof["status"] == "unknown"


def integer_points(ir, cap):
    domains = []
    names = sorted(ir.variables)
    for n in names:
        v = ir.variables[n]
        if kind(v) != "integer" or not isfinite(v.lower_bound) or not isfinite(v.upper_bound):
            raise Incomplete("finite_integer_domain_required")
        lo, hi = ceil(v.lower_bound), floor(v.upper_bound)
        if v.var_type.lower() in {"binary", "bin"}:
            lo, hi = max(0, lo), min(1, hi)
        domains.append(range(lo, hi+1))
    size = prod(len(d) for d in domains)
    if size > cap:
        raise Incomplete("integer_box_point_limit")
    points = [dict(zip(names, map(Q, p))) for p in product(*domains)]
    return size, [p for p in points if point_is_feasible(ir, p, snap=False, tolerance=0)]


def fit(values):
    if not values:
        return (Q(1), Q(0))
    f0, g0 = values[0]
    other = next(((f, g) for f, g in values if g != g0), None)
    if other is None:
        return (Q(1), f0-g0) if all(f == f0 for f, _ in values) else None
    f1, g1 = other
    a = (f1-f0)/(g1-g0)
    b = f0-a*g0
    return (a, b) if a > 0 and all(f == a*g+b for f, g in values) else None


def value(ir, p):
    return expression({"coeffs": ir.objective_coeffs, "constant": ir.objective_constant}, p)*(1 if ir.objective_sense == "minimize" else -1)


def finite_evidence(ref, cand, mapping, limits=LIMITS):
    validate_map(ref, cand, mapping)
    nr, rp = integer_points(ref, limits["integer_box_points"])
    nc, cp = integer_points(cand, limits["integer_box_points"]-nr)
    names = sorted(mapping["expressions"])
    forward = mapping["direction"] == "reference_from_candidate"
    def key(p, evaluate):
        return tuple(expression(mapping["expressions"][n], p) if evaluate else p[n] for n in names)
    ri, ci = {}, {}
    for i, p in enumerate(rp):
        ri.setdefault(key(p, not forward), []).append(i)
    for i, p in enumerate(cp):
        ci.setdefault(key(p, forward), []).append(i)
    pairs = [(i, j) for k in ri.keys() & ci.keys() for i in ri[k] for j in ci[k]]
    feasible = set(ri) == set(ci)
    affine = fit([(value(ref, rp[i]), value(cand, cp[j])) for i, j in pairs])
    # A pair missing from the relation cannot establish an objective profile.
    profile = {"feasible_projected": "true" if feasible else "false",
               "objective_affine": ("true" if affine is not None else "false") if feasible else "absent",
               "optimal_value": "not_applicable", "optimizer_set": "not_applicable"}
    if rp and cp:
        rf, cf = min(value(ref, p) for p in rp), min(value(cand, p) for p in cp)
        ro = {i for i, p in enumerate(rp) if value(ref, p) == rf}
        co = {j for j, p in enumerate(cp) if value(cand, p) == cf}
        profile["optimal_value"] = "true" if rf == cf else "false"
        matched = {(i, j) for i, j in pairs if j in co}
        profile["optimizer_set"] = "true" if {i for i, _ in matched} == ro and {j for _, j in matched} == co else "false"
    encode = lambda ps: [{n: str(v) for n, v in p.items()} for p in ps]
    return {"kind": "finite_enumeration", "box_points": nr+nc,
            "reference_points": encode(rp), "candidate_points": encode(cp),
            "affine": [str(x) for x in affine] if affine else None, "profile": profile}


def continuous_evidence(ref, cand, mapping, budget, limits=LIMITS):
    ctx, traces = continuous_context(ref, cand, mapping, budget, limits)
    obligations = {"candidate_image": ("candidate", "image"), "forward": ("projected", "reference"),
                   "backward": ("reference", "projected")}
    proofs = {n: contained(ctx[s], ctx[t], budget) for n, (s, t) in obligations.items()}
    feasible = "false" if any(p["status"] == "false" for p in proofs.values()) else (
        "true" if all(p["status"] == "true" for p in proofs.values()) else "unknown")
    objective = AffineObjectiveOracle(ctx["f"], budget).evaluate(ctx["g"]) if feasible == "true" else None
    profile = {"feasible_projected": feasible, "objective_affine":
               {"certified": "true", "disproved": "false", "unresolved": "unknown"}.get((objective or {}).get("status"), "absent"),
               "optimal_value": "unknown", "optimizer_set": "unknown"}
    # Value/argmin definedness needs separate evidence (empty/unbounded domains
    # must not acquire an optimizer claim just from an objective identity).
    return {"kind": "rational_projection", "traces": traces, "obligations": proofs,
            "objective": objective, "profile": profile}


def verdict(profile):
    if "false" in (profile["feasible_projected"], profile["objective_affine"]):
        return "disproved"
    return "certified" if profile["feasible_projected"] == profile["objective_affine"] == "true" else "unknown"


def produce(reference, candidate, mapping, budget, limits=LIMITS):
    ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
    validate_input(ref)
    validate_input(cand)
    if budget.remaining <= 0:
        raise Incomplete("pair_time_limit")
    all_integer = all(kind(v) == "integer" for v in [*ref.variables.values(), *cand.variables.values()])
    proof = finite_evidence(ref, cand, mapping, limits) if all_integer else continuous_evidence(ref, cand, mapping, budget, limits)
    proof.update({"version": VERSION, "inputs": digest([reference, candidate]), "mapping": mapping,
                  "limits": dict(limits), "verdict": verdict(proof["profile"])})
    return proof


def replay(reference, candidate, proof):
    """No solver calls: recompute elimination and check rational evidence."""
    if not isinstance(proof, dict):
        return False
    try:
        limits = proof["limits"]
        if (proof["version"] != VERSION or proof["inputs"] != digest([reference, candidate])
                or proof.get("verdict") not in {"certified", "disproved"}
                or set(limits) != set(LIMITS) or any(type(v) is not int or not 0 < v <= LIMITS[k] for k, v in limits.items())):
            return False
        ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
        validate_input(ref)
        validate_input(cand)
        if proof["kind"] == "finite_enumeration":
            expected = finite_evidence(ref, cand, proof["mapping"], limits)
            return all(proof.get(k) == v for k, v in expected.items()) and proof["verdict"] == verdict(expected["profile"])
        if proof["kind"] != "rational_projection":
            return False
        ctx, traces = continuous_context(ref, cand, proof["mapping"], QueryBudget(60), limits)
        if traces != proof["traces"]:
            return False
        obs = proof["obligations"]
        keys = {"candidate_image": ("candidate", "image"), "forward": ("projected", "reference"), "backward": ("reference", "projected")}
        if set(obs) != set(keys) or not all(check_contained(ctx[s], ctx[t], obs[n]) for n, (s, t) in keys.items()):
            return False
        feasible = "false" if any(p["status"] == "false" for p in obs.values()) else (
            "true" if all(p["status"] == "true" for p in obs.values()) else "unknown")
        obj = proof.get("objective")
        if obj is not None and (feasible != "true" or obj["status"] in {"certified", "disproved"}
                                and not check_objective_evidence(ctx["f"], ctx["g"], obj)):
            return False
        expected = {"feasible_projected": feasible, "objective_affine":
            {"certified": "true", "disproved": "false", "unresolved": "unknown"}.get((obj or {}).get("status"), "absent"),
            "optimal_value": "unknown", "optimizer_set": "unknown"}
        return proof["profile"] == expected and proof["verdict"] == verdict(expected)
    except (AttributeError, KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return False


def prescreen(reference, candidate, budget, limits=LIMITS):
    """Global emptiness mismatch, proved independently of any proposed map."""
    ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
    validate_input(ref)
    validate_input(cand)
    if all(kind(v) == "integer" for v in [*ref.variables.values(), *cand.variables.values()]):
        try:
            nr, rp = integer_points(ref, limits["integer_box_points"])
            nc, cp = integer_points(cand, limits["integer_box_points"] - nr)
        except Incomplete:
            return None
        if bool(rp) == bool(cp):
            return None
        empty_side, nonempty = ("reference", cp) if not rp else ("candidate", rp)
        evidence = {"kind": "enumeration", "box_points": nr+nc}
        point = nonempty[0]
    else:
        empty_side = None
        for name, empty, other in (("reference", ref, cand), ("candidate", cand, ref)):
            if budget.remaining <= 0:
                return None
            certificate = find_infeasibility_certificate(empty, budget)
            if certificate is None:
                continue
            solution = budget.solve("prescreen_feasible", var_specs={n: (v.var_type, v.lower_bound, v.upper_bound) for n, v in other.variables.items()},
                objective_coeffs={}, objective_sense="minimize",
                constraints_list=[(c.coeffs, c.sense, -c.constant) for c in other.constraints])
            point = snapped_point(solution.variable_values or {})
            if set(point) == set(other.variables) and point_is_feasible(other, point, snap=False, tolerance=0):
                empty_side, evidence = name, {"kind": "farkas", "certificate": certificate}
                break
        if empty_side is None:
            return None
    return {"version": "fresh-prescreen-v2", "kind": "emptiness_mismatch", "inputs": digest([reference, candidate]),
            "empty_side": empty_side, "emptiness": evidence, "limits": dict(limits),
            "feasible_point": {n: str(v) for n, v in point.items()}, "verdict": "disproved",
            "profile": {"feasible_projected": "false", "objective_affine": "absent",
                        "optimal_value": "not_applicable", "optimizer_set": "not_applicable"}}


def replay_prescreen(reference, candidate, proof):
    try:
        limits = proof["limits"]
        if (proof["version"] != "fresh-prescreen-v2" or proof["inputs"] != digest([reference, candidate])
                or proof["empty_side"] not in {"reference", "candidate"} or proof["verdict"] != "disproved"
                or set(limits) != set(LIMITS) or any(type(v) is not int or not 0 < v <= LIMITS[k] for k, v in limits.items())):
            return False
        ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
        validate_input(ref)
        validate_input(cand)
        empty, other = (ref, cand) if proof["empty_side"] == "reference" else (cand, ref)
        point = {n: Q(v) for n, v in proof["feasible_point"].items()}
        if set(point) != set(other.variables) or not point_is_feasible(other, point, snap=False, tolerance=0):
            return False
        if proof["emptiness"]["kind"] == "enumeration":
            nr, rp = integer_points(ref, limits["integer_box_points"])
            nc, cp = integer_points(cand, limits["integer_box_points"]-nr)
            valid = (not rp if proof["empty_side"] == "reference" else not cp) and proof["emptiness"]["box_points"] == nr+nc
        elif proof["emptiness"]["kind"] == "farkas":
            valid = check_infeasibility_certificate(empty, proof["emptiness"]["certificate"])
        else:
            return False
        return valid and proof["profile"] == {"feasible_projected": "false", "objective_affine": "absent",
                                              "optimal_value": "not_applicable", "optimizer_set": "not_applicable"}
    except (AttributeError, KeyError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return False
