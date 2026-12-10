"""Independent study oracle: stdlib + Z3 ONLY, never imports EquiCEval.

Checks the declared relation, not the existence of an arbitrary alternative map.
Unknowns are retained in the construction rejection ledger before test freeze.
"""
from fractions import Fraction
from math import isfinite
from math import ceil, floor, prod
from itertools import product
import z3


def unsupported_infinite_bounds(*models):
    """Independent domain check, without importing the evaluator validator."""
    return any(str(v.get("lower_bound")).lower() in {"inf", "+inf", "infinity", "+infinity"}
               or str(v.get("upper_bound")).lower() in {"-inf", "-infinity"}
               for model in models for v in model["variables"].values())


def validate_relation(reference, candidate, mapping):
    direction = mapping.get("direction")
    if direction not in {"candidate_from_reference", "reference_from_candidate"}:
        raise ValueError("Invalid mapping direction")
    left, right = (candidate, reference) if direction == "candidate_from_reference" else (reference, candidate)
    expressions = mapping["expressions"]
    if (not expressions or not set(expressions) <= set(left["variables"])
            or direction == "reference_from_candidate" and set(expressions) != set(reference["variables"])):
        raise ValueError("Incomplete/unknown mapping coordinates")
    for expression in expressions.values():
        if not set(expression["coeffs"]) <= set(right["variables"]):
            raise ValueError("Unknown mapping support")
        for a in [*expression["coeffs"].values(), expression.get("constant", 0)]:
            Fraction(str(a))
    for ir in (reference, candidate):
        if ir.get("objective_sense") not in {"minimize", "maximize"}:
            raise ValueError("Unsupported objective sense")
        if any(v["var_type"].lower() not in {"int", "integer", "bin", "binary", "continuous", "cont", "real"}
               for v in ir["variables"].values()):
            raise ValueError("Unsupported variable type")
        if any(ir.get("metadata", {}).get(key) for key in ("nonlinear", "unsupported_features", "has_nonlinear_terms")):
            raise ValueError("Unsupported input semantics")


def audit(reference, candidate, mapping, timeout_ms=60000, *, _logical_discrete=False):
    if unsupported_infinite_bounds(reference, candidate):
        return {"oracle": "independent-domain-guard-v1", "scope": "provided_mapping", "label": None,
                "reason": "unsupported_infinite_bound_direction", "profile": {"feasible_projected": "unknown", "objective_affine": "unknown"}}
    validate_relation(reference, candidate, mapping)
    if not _logical_discrete and all(v["var_type"].lower() in {"int", "integer", "binary", "bin"}
           for ir in (reference, candidate) for v in ir["variables"].values()):
        enumerated = audit_discrete(reference, candidate, mapping)
        if enumerated["label"] is not None:
            return enumerated
        from .oracle_lattice import audit as lattice_audit
        checked = lattice_audit(reference, candidate, mapping, timeout_ms)
        if checked is not None:
            return checked
        # Independent Presburger/linear logic fallback, without evaluator imports.
        return audit(reference, candidate, mapping, timeout_ms, _logical_discrete=True)
    def number(x):
        return z3.RealVal(str(Fraction(str(x))))

    def encode(ir, tag):
        vs = {n: (z3.Int(tag+n) if v["var_type"].lower() in {"int", "integer", "binary", "bin"}
                  else z3.Real(tag+n)) for n, v in ir["variables"].items()}
        terms = []
        for n, v in ir["variables"].items():
            for field, upper in (("lower_bound", False), ("upper_bound", True)):
                raw = v.get(field, "inf" if upper else 0)
                if raw is not None and isfinite(float(Fraction(str(raw))) if str(raw) not in {"inf", "-inf"} else float(raw)):
                    terms.append(vs[n] <= number(raw) if upper else vs[n] >= number(raw))
            if v["var_type"].lower() in {"binary", "bin"}:
                terms += [vs[n] >= 0, vs[n] <= 1]
        for row in ir["constraints"]:
            lhs = z3.Sum([number(a)*vs[n] for n, a in row["coeffs"].items()])+number(row.get("constant", 0))
            sense = row["sense"]
            if sense not in {"==", "<=", ">="}:
                raise ValueError("Invalid row sense")
            terms.append(lhs == 0 if sense == "==" else lhs <= 0 if sense == "<=" else lhs >= 0)
        objective = z3.Sum([number(a)*vs[n] for n, a in ir.get("objective_coeffs", {}).items()])+number(ir.get("objective_constant", 0))
        return vs, z3.And(terms), objective*(1 if ir.get("objective_sense", "minimize") == "minimize" else -1)

    r, fr, f = encode(reference, "oracle_r:")
    c, fc, g = encode(candidate, "oracle_c:")
    direction = mapping["direction"]
    if direction not in {"candidate_from_reference", "reference_from_candidate"}:
        raise ValueError("Invalid mapping direction")
    lhs, rhs = (c, r) if direction == "candidate_from_reference" else (r, c)
    if not set(mapping["expressions"]) <= set(lhs):
        raise ValueError("Unknown mapping coordinates")
    if direction == "reference_from_candidate" and set(mapping["expressions"]) != set(r):
        raise ValueError("Incomplete semantic coordinates")
    rel = z3.And([lhs[n] == z3.Sum([number(a)*rhs[v] for v, a in e["coeffs"].items()])+number(e.get("constant", 0))
                  for n, e in mapping["expressions"].items()])

    def solve(formula):
        solver = z3.Solver()
        solver.set(timeout=timeout_ms)
        solver.add(formula)
        result = solver.check()
        return result, solver.model() if result == z3.sat else None

    # Both directions include the FULL candidate domain.
    qr, mr = solve(z3.And(fr, z3.Not(z3.Exists(list(c.values()), z3.And(fc, rel)))))
    qc, mc = solve(z3.And(fc, z3.Not(z3.Exists(list(r.values()), z3.And(fr, rel)))))
    feasible = "false" if z3.sat in (qr, qc) else "true" if qr == qc == z3.unsat else "unknown"
    profile = {"feasible_projected": feasible, "objective_affine": "absent"}
    details = {"reference_not_covered": str(qr), "candidate_not_covered": str(qc)}
    if feasible == "true":
        joint = z3.And(fr, fc, rel)
        status, model = solve(joint)
        if status == z3.unsat:
            profile["objective_affine"] = "true"  # vacuous on an empty domain
        elif status == z3.unknown:
            profile["objective_affine"] = "unknown"
        else:
            def rational(v):
                if not (z3.is_rational_value(v) or z3.is_int_value(v)):
                    raise ValueError("Non-rational oracle model")
                return Fraction(v.numerator_as_long(), v.denominator_as_long()) if z3.is_rational_value(v) else Fraction(v.as_long())
            f0, g0 = rational(model.eval(f, model_completion=True)), rational(model.eval(g, model_completion=True))
            second, model2 = solve(z3.And(joint, g != number(g0)))
            if second == z3.sat:
                f1, g1 = rational(model2.eval(f, model_completion=True)), rational(model2.eval(g, model_completion=True))
                a = (f1-f0)/(g1-g0)
                b = f0-a*g0
                check, _ = solve(z3.And(joint, f != number(a)*g+number(b)))
                profile["objective_affine"] = "false" if a <= 0 or check == z3.sat else "true" if check == z3.unsat else "unknown"
                details["affine"] = {"a": str(a), "b": str(b)}
            elif second == z3.unsat:
                check, _ = solve(z3.And(joint, f != number(f0)))
                profile["objective_affine"] = "false" if check == z3.sat else "true" if check == z3.unsat else "unknown"
            else:
                profile["objective_affine"] = "unknown"
    verdict = False if "false" in profile.values() else True if all(v == "true" for v in profile.values()) else None
    witness = {}
    for label, model, vs in (("reference", mr, r), ("candidate", mc, c)):
        if model is not None:
            witness[label] = {n: str(model.eval(v, model_completion=True)) for n, v in vs.items()}
    return {"oracle": "independent-z3-v1", "scope": "provided_mapping", "label": verdict,
            "profile": profile, "checks": details, "witness": witness}


def _discrete_points(ir, cap):
    """Independent raw-JSON enumeration: no evaluator/IR/feasibility imports."""
    names, domains = sorted(ir["variables"]), []
    for name in names:
        v = ir["variables"][name]
        lo, hi = Fraction(str(v["lower_bound"])), Fraction(str(v["upper_bound"]))
        if v["var_type"].lower() in {"binary", "bin"}:
            lo, hi = max(0, lo), min(1, hi)
        domains.append(range(ceil(lo), floor(hi)+1))
    count = prod(len(d) for d in domains)
    if count > cap:
        raise ValueError("oracle_integer_box_limit")
    feasible = []
    for values in product(*domains):
        point = dict(zip(names, map(Fraction, values)))
        valid = True
        for row in ir["constraints"]:
            lhs = sum((Fraction(str(a))*point[n] for n, a in row["coeffs"].items()), Fraction(str(row.get("constant", 0))))
            if row["sense"] not in {"<=", ">=", "=="}:
                raise ValueError("Invalid row sense")
            if ((row["sense"] == "<=" and lhs > 0) or (row["sense"] == ">=" and lhs < 0)
                    or (row["sense"] == "==" and lhs != 0)):
                valid = False
                break
        if valid:
            feasible.append(point)
    return count, feasible


def _value(ir, point):
    answer = sum((Fraction(str(a))*point[n] for n, a in ir["objective_coeffs"].items()), Fraction(str(ir.get("objective_constant", 0))))
    return answer if ir.get("objective_sense", "minimize") == "minimize" else -answer


def audit_discrete(reference, candidate, mapping):
    validate_relation(reference, candidate, mapping)
    try:
        nr, rp = _discrete_points(reference, 4096)
        nc, cp = _discrete_points(candidate, 4096-nr)
    except (ValueError, OverflowError) as exc:
        return {"oracle": "independent-enumeration-v2", "scope": "provided_mapping", "label": None, "reason": str(exc)}
    direction = mapping["direction"]
    if direction not in {"reference_from_candidate", "candidate_from_reference"}:
        raise ValueError("Invalid mapping direction")
    names = sorted(mapping["expressions"])
    def transformed(p):
        return tuple(sum((Fraction(str(a))*p[v] for v, a in mapping["expressions"][n]["coeffs"].items()),
                         Fraction(str(mapping["expressions"][n].get("constant", 0)))) for n in names)
    def raw(p):
        return tuple(p[n] for n in names)
    ri, ci = {}, {}
    for i, p in enumerate(rp):
        ri.setdefault(raw(p) if direction == "reference_from_candidate" else transformed(p), []).append(i)
    for j, p in enumerate(cp):
        ci.setdefault(transformed(p) if direction == "reference_from_candidate" else raw(p), []).append(j)
    feasible = ri.keys() == ci.keys()
    pairs = [(i, j) for key in ri.keys() & ci.keys() for i in ri[key] for j in ci[key]]
    objectives = [(_value(reference, rp[i]), _value(candidate, cp[j])) for i, j in pairs]
    objective = "absent"
    if feasible:
        objective = "true"
        if objectives:
            f0, g0 = objectives[0]
            different = next(((f, g) for f, g in objectives if g != g0), None)
            if different:
                f1, g1 = different
                a = (f1-f0)/(g1-g0)
                b = f0-a*g0
                objective = "true" if a > 0 and all(f == a*g+b for f, g in objectives) else "false"
            elif any(f != f0 for f, _ in objectives):
                objective = "false"
    profile = {"feasible_projected": "true" if feasible else "false", "objective_affine": objective,
               "optimal_value": "not_applicable", "optimizer_set": "not_applicable"}
    if rp and cp:
        rmin, cmin = min(_value(reference, p) for p in rp), min(_value(candidate, p) for p in cp)
        ro = {i for i, p in enumerate(rp) if _value(reference, p) == rmin}
        co = {j for j, p in enumerate(cp) if _value(candidate, p) == cmin}
        links = {(i, j) for i, j in pairs if j in co}
        profile.update(optimal_value="true" if rmin == cmin else "false",
                       optimizer_set="true" if {i for i, _ in links} == ro and {j for _, j in links} == co else "false")
    return {"oracle": "independent-enumeration-v2", "scope": "provided_mapping",
            "label": feasible and objective == "true", "profile": profile, "box_points": nr+nc}


def audit_emptiness(reference, candidate):
    if unsupported_infinite_bounds(reference, candidate):
        return {"oracle": "independent-domain-guard-v1", "scope": "global_emptiness_mismatch", "label": None,
                "reason": "unsupported_infinite_bound_direction"}
    def nonempty(ir):
        if all(v["var_type"].lower() in {"integer", "int", "binary", "bin"} for v in ir["variables"].values()):
            try:
                return bool(_discrete_points(ir, 4096)[1])
            except ValueError:
                pass
        variables = {n: (z3.Int("empty:"+n) if v["var_type"].lower() in {"integer", "int", "binary", "bin"}
                         else z3.Real("empty:"+n)) for n, v in ir["variables"].items()}
        solver = z3.Solver()
        solver.set(timeout=60000)
        for n, v in ir["variables"].items():
            for field, upper in (("lower_bound", False), ("upper_bound", True)):
                raw = v.get(field, "inf" if upper else 0)
                if str(raw) not in {"inf", "-inf"} and raw is not None:
                    bound = z3.RealVal(str(Fraction(str(raw))))
                    solver.add(variables[n] <= bound if upper else variables[n] >= bound)
            if v["var_type"].lower() in {"binary", "bin"}:
                solver.add(variables[n] >= 0, variables[n] <= 1)
        for row in ir["constraints"]:
            lhs = sum((z3.RealVal(str(Fraction(str(a))))*variables[n] for n, a in row["coeffs"].items()),
                      z3.RealVal(str(Fraction(str(row.get("constant", 0))))))
            solver.add(lhs == 0 if row["sense"] == "==" else lhs <= 0 if row["sense"] == "<=" else lhs >= 0)
        answer = solver.check()
        return True if answer == z3.sat else False if answer == z3.unsat else None
    a, b = nonempty(reference), nonempty(candidate)
    return {"oracle": "independent-emptiness-v2", "scope": "global_emptiness_mismatch",
            "label": False if a is not None and b is not None and a != b else None,
            "reference_nonempty": a, "candidate_nonempty": b}
