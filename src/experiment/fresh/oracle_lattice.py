"""Independent raw-JSON integer-bijection oracle: stdlib and Z3 only.

No evaluator, IR, certificate or matrix helper is imported. Containment is
checked in each coordinate system by independent substitution, without QE.
"""
from fractions import Fraction as F
from time import monotonic
import z3


def audit(reference, candidate, mapping, timeout_ms):
    left, right = (reference, candidate) if mapping["direction"] == "reference_from_candidate" else (candidate, reference)
    ln, rn = sorted(left["variables"]), sorted(right["variables"])
    if len(ln) != len(rn) or set(mapping["expressions"]) != set(ln):
        return None
    n = len(ln)
    a = [[F(str(mapping["expressions"][name]["coeffs"].get(v, 0))) for v in rn] for name in ln]
    b = [F(str(mapping["expressions"][name].get("constant", 0))) for name in ln]
    if any(v.denominator != 1 for row in a for v in row) or any(v.denominator != 1 for v in b):
        return None
    work = [row+[F(i == j) for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        pivot = next((row for row in range(col, n) if work[row][col]), None)
        if pivot is None:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        divisor = work[col][col];work[col] = [v/divisor for v in work[col]]
        for row in range(n):
            if row != col:
                weight = work[row][col]
                work[row] = [v-weight*w for v, w in zip(work[row], work[col])]
    inv = [row[n:] for row in work]
    if any(v.denominator != 1 for row in inv for v in row):
        return None
    number = lambda x: z3.RealVal(str(F(str(x))))
    u = {v: z3.Int("independent_lattice_right:"+v) for v in rn}
    v = {name: z3.Sum([int(w)*u[key] for key, w in zip(rn, row)])+int(offset)
         for name, row, offset in zip(ln, a, b)}
    x = {name: z3.Int("independent_lattice_left:"+name) for name in ln}
    y = {name: z3.Sum([int(w)*(x[key]-int(offset)) for key, w, offset in zip(ln, row, b)])
         for name, row in zip(rn, inv)}
    def encode(model, coordinates):
        terms = []
        for name, spec in model["variables"].items():
            for key, upper in (("lower_bound", False), ("upper_bound", True)):
                raw = str(spec[key])
                if raw not in {"inf", "-inf"}:
                    terms.append(coordinates[name] <= number(raw) if upper else coordinates[name] >= number(raw))
            if spec["var_type"].lower() in {"bin", "binary"}:
                terms += [coordinates[name] >= 0, coordinates[name] <= 1]
        for row in model["constraints"]:
            expr = z3.Sum([number(w)*coordinates[name] for name, w in row["coeffs"].items()])+number(row["constant"])
            terms.append(expr == 0 if row["sense"] == "==" else expr <= 0 if row["sense"] == "<=" else expr >= 0)
        obj = z3.Sum([number(w)*coordinates[name] for name, w in model["objective_coeffs"].items()])+number(model.get("objective_constant", 0))
        return z3.And(terms), obj*(1 if model["objective_sense"] == "minimize" else -1)
    fl, ol = encode(left, v);fr, oright = encode(right, u)
    fl_reverse, _ = encode(left, x);fr_reverse, _ = encode(right, y)
    end = monotonic()+timeout_ms/1000
    def solve(formula):
        if monotonic() >= end:
            return z3.unknown, None
        solver = z3.Solver();solver.set(timeout=max(1, int((end-monotonic())*1000)))
        solver.add(formula);answer = solver.check()
        return answer, solver.model() if answer == z3.sat else None
    first, _ = solve(z3.And(fr, z3.Not(fl)))
    second, _ = solve(z3.And(fl_reverse, z3.Not(fr_reverse)))
    feasible = "false" if z3.sat in (first, second) else "true" if first == second == z3.unsat else "unknown"
    profile = {"feasible_projected": feasible, "objective_affine": "absent"}
    if feasible == "true":
        f, g = (ol, oright) if mapping["direction"] == "reference_from_candidate" else (oright, ol)
        def evaluate_at(expr, coordinates):
            q = z3.simplify(z3.substitute(expr, *[(u[n], z3.IntVal(coordinates.get(n, 0))) for n in rn]))
            return F(q.as_long()) if z3.is_int_value(q) else F(q.numerator_as_long(), q.denominator_as_long())
        f0, g0 = evaluate_at(f, {}), evaluate_at(g, {})
        fv = [evaluate_at(f, {n: 1})-f0 for n in rn]
        gv = [evaluate_at(g, {n: 1})-g0 for n in rn]
        pivot = next((i for i, a in enumerate(gv) if a), None)
        scale = fv[pivot]/gv[pivot] if pivot is not None else F(1)
        if scale > 0 and all(a == scale*b for a, b in zip(fv, gv)):
            profile["objective_affine"] = "true"
            return {"oracle": "independent-integer-substitution-v1", "scope": "provided_mapping", "label": True,
                    "profile": profile, "checks": {"right_not_covered": str(first), "left_not_covered": str(second),
                    "global_objective_scale": str(scale), "global_objective_offset": str(f0-scale*g0)}}
        joint = z3.And(fl, fr)
        answer, model = solve(joint)
        if answer == z3.unsat:
            profile["objective_affine"] = "true"
        elif answer == z3.unknown:
            profile["objective_affine"] = "unknown"
        else:
            def val(model, expr):
                q = model.eval(expr, model_completion=True)
                return F(q.as_long()) if z3.is_int_value(q) else F(q.numerator_as_long(), q.denominator_as_long())
            f0, g0 = val(model, f), val(model, g)
            another, model2 = solve(z3.And(joint, g != number(g0)))
            if another == z3.sat:
                f1, g1 = val(model2, f), val(model2, g)
                scale = (f1-f0)/(g1-g0);offset = f0-scale*g0
                bad, _ = solve(z3.And(joint, f != number(scale)*g+number(offset)))
                profile["objective_affine"] = "false" if scale <= 0 or bad == z3.sat else "true" if bad == z3.unsat else "unknown"
            elif another == z3.unsat:
                bad, _ = solve(z3.And(joint, f != number(f0)))
                profile["objective_affine"] = "false" if bad == z3.sat else "true" if bad == z3.unsat else "unknown"
            else:
                profile["objective_affine"] = "unknown"
    label = False if "false" in profile.values() else True if all(v == "true" for v in profile.values()) else None
    return {"oracle": "independent-integer-substitution-v1", "scope": "provided_mapping", "label": label,
            "profile": profile, "checks": {"right_not_covered": str(first), "left_not_covered": str(second)}}
