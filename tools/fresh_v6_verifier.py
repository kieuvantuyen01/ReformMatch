"""Replayable proof extensions for the ReformMatch ICISN study."""
from dataclasses import replace
from collections import Counter
from fractions import Fraction
from math import isfinite, lcm
from time import perf_counter

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.affine_objective import check_objective_evidence
from src.equiceval.evidence import (
    check_implication_certificate, find_implication_certificate, point_is_feasible, point_violates,
    rows as constraint_rows, verified_point,
)
from src.equiceval.replay import digest
from src.utils.solver_wrapper import QueryBudget

from src.experiment.fresh import exact, exact_v5, verification

VERSION = "reformmatch-v6-proof-v1"
REGION_VARIANTS = {
    "original": (False, False), "coordinate": (True, False),
    "continue_rows": (False, True), "combined": (True, True), "exact_rational": (True, True),
}
MAX_NODES = 128
LEGACY_SECONDS_PER_PAIR = 3
CONTRADICTION = exact.CanonicalConstraint("contradiction", {}, 1, "<=")
OBLIGATIONS = {
    "candidate_image": ("candidate", "image"),
    "forward": ("projected", "reference"),
    "backward": ("reference", "projected"),
}
V5_VERIFY = verification.verify
V5_REPLAY = verification.replay_proof


def coordinate_bijection(ref, cand, mapping, *, binary_only=False):
    left, right = (ref, cand) if mapping["direction"] == "reference_from_candidate" else (cand, ref)
    exprs = mapping["expressions"]
    if set(exprs) != set(left.variables) or len(exprs) != len(right.variables):
        return False
    used = set()
    for name, e in exprs.items():
        terms = [(n, Fraction(str(a))) for n, a in e["coeffs"].items() if Fraction(str(a))]
        if len(terms) != 1:
            return False
        source, coefficient = terms[0]
        offset = Fraction(str(e.get("constant", 0)))
        a, b = left.variables[name], right.variables[source]
        if source in used or exact.kind(a) != exact.kind(b):
            return False
        binary = a.var_type.lower() in {"binary", "bin"}
        if binary != (b.var_type.lower() in {"binary", "bin"}):
            return False
        if binary and (coefficient, offset) not in {(1, 0), (-1, 1)}:
            return False
        if binary_only and not binary:
            return False
        if exact.kind(a) == "integer" and (coefficient not in {-1, 1} or offset.denominator != 1):
            return False
        used.add(source)
    return True


def fixed(source, name, value):
    # Adding a row preserves an already tighter bound and the stable row order.
    row = exact.CanonicalConstraint("binary_split", {name: Fraction(1)}, -Fraction(value), "==")
    return replace(source, constraints=[*source.constraints, row])


def binary_names(source):
    lows, highs = {}, {}
    for _, row in constraint_rows(source):
        nz = [(n, Fraction(str(a))) for n, a in row.coeffs.items() if Fraction(str(a))]
        if len(nz) != 1:
            continue
        name, coeff = nz[0]
        bound = -Fraction(str(row.constant)) / coeff
        if coeff < 0:
            lows[name] = max(lows[name], bound) if name in lows else bound
        else:
            highs[name] = min(highs[name], bound) if name in highs else bound
    names = []
    for name, var in source.variables.items():
        if var.var_type.lower() in {"binary", "bin"}:
            names.append(name)
        elif exact.kind(var) == "integer":
            lb = lows.get(name)
            ub = highs.get(name)
            if isfinite(var.lower_bound):
                v_lb = Fraction(str(var.lower_bound))
                lb = max(lb, v_lb) if lb is not None else v_lb
            if isfinite(var.upper_bound):
                v_ub = Fraction(str(var.upper_bound))
                ub = min(ub, v_ub) if ub is not None else v_ub
            if lb is not None and ub is not None and lb >= 0 and ub <= 1:
                names.append(name)
    return sorted(names)


def split_tree(source, target, budget, nodes, *, priority=None):
    candidates = binary_names(source)
    coefficients = target.coeffs if priority is None else priority

    def visit(region, remaining):
        if budget.remaining <= 0 or nodes[0] == 0:
            return None
        nodes[0] -= 1
        leaf = find_implication_certificate(region, target, budget, "v6_binary_implication")
        if leaf is not None:
            return {"implication": leaf}
        empty = (find_implication_certificate(region, CONTRADICTION, budget, "v6_binary_empty_leaf")
                 if target != CONTRADICTION else None)
        if empty is not None:
            return {"empty": empty}
        if not remaining:
            return None
        name = min(remaining, key=lambda n: (-abs(coefficients.get(n, 0)), n))
        tail = [n for n in remaining if n != name]
        zero = visit(fixed(region, name, 0), tail)
        if zero is None:
            return None
        one = visit(fixed(region, name, 1), tail)
        return {"variable": name, "zero": zero, "one": one} if one is not None else None

    return visit(source, candidates)


def check_tree(source, target, tree, nodes):
    def visit(region, value, remaining):
        if nodes[0] <= 0 or not isinstance(value, dict):
            return False
        nodes[0] -= 1
        keys = set(value)
        if keys == {"implication"}:
            return check_implication_certificate(region, target, value["implication"])
        if keys == {"empty"}:
            return check_implication_certificate(region, CONTRADICTION, value["empty"])
        if keys != {"variable", "zero", "one"} or value["variable"] not in remaining:
            return False
        name = value["variable"]
        tail = remaining - {name}
        return visit(fixed(region, name, 0), value["zero"], tail) and visit(fixed(region, name, 1), value["one"], tail)

    return visit(source, tree, set(binary_names(source)))


def violating_integer_region(source, target):
    if not target.coeffs or any(exact.kind(source.variables[n]) != "integer" for n in target.coeffs):
        return None
    scale = lcm(Fraction(target.constant).denominator, *(Fraction(a).denominator for a in target.coeffs.values()))
    violation = exact.CanonicalConstraint("strict_integer_violation", {n: -a for n, a in target.coeffs.items()},
                                          Fraction(1, scale) - target.constant, "<=")
    return replace(source, constraints=[*source.constraints, violation])


def prove_row(source, row, budget):
    # Prefer a cheap ordinary implication for rows already implied by the LP.
    certificate = find_implication_certificate(source, row, budget, "v6_binary_root")
    if certificate is not None:
        return {"implication": certificate}
    violated = violating_integer_region(source, row)
    if violated is None:
        return split_tree(source, row, budget, [MAX_NODES])
    tree = split_tree(violated, CONTRADICTION, budget, [MAX_NODES], priority=row.coeffs)
    return {"integer_violation": tree} if tree is not None else None


def replay_row(source, row, proof):
    if not isinstance(proof, dict):
        return False
    if set(proof) != {"integer_violation"}:
        return check_tree(source, row, proof, [MAX_NODES])
    violated = violating_integer_region(source, row)
    return violated is not None and check_tree(violated, CONTRADICTION, proof["integer_violation"], [MAX_NODES])


def binary_proof(ref, cand, mapping, budget, limits):
    lattice = exact_v5.lattice_certificate(ref, cand, mapping)
    context, traces = exact_v5.context(ref, cand, mapping, budget, limits, True)
    trees = {}
    for name, (source, target) in OBLIGATIONS.items():
        trees[name] = []
        for row in exact.leq(context[target]):
            tree = prove_row(context[source], row, budget)
            if tree is None:
                return None
            trees[name].append(tree)
    obj = exact_v5.equality_objective(context["f"], context["g"], budget)
    if obj is None:
        obj = exact.AffineObjectiveOracle(context["f"], budget).evaluate(context["g"])
    if obj.get("status") not in {"certified", "disproved"}:
        return None
    profile = dict(feasible_projected="true", objective_affine="true" if obj["status"] == "certified" else "false",
                   optimal_value="unknown", optimizer_set="unknown")
    return dict(kind="binary_containment", traces=traces, lattice=lattice, trees=trees, objective=obj,
                limits=dict(limits), profile=profile, verdict=exact.verdict(profile))


def empty_status(reference, candidate, budget, proof_seconds=4):
    """Create pair-level evidence when at least one model is provably empty."""
    ref, cand = [ir_from_dict(ir) for ir in (reference, candidate)]
    exact.validate_input(ref)
    exact.validate_input(cand)
    local = QueryBudget(min(proof_seconds, budget.remaining))
    sides = {}
    try:
        # Materialize variable bounds, including implicit binary bounds, identically in replay.
        for name, ir in (("reference", ref), ("candidate", cand)):
            if local.remaining <= 0:
                return None
            cert = find_implication_certificate(ir, CONTRADICTION, local, "v6_empty")
            if cert is None:
                cert = exact_farkas(ir, local)
            if cert is not None:
                sides[name] = {"empty": {"implication": cert}}
                continue
            response = local.solve("v6_feasible_point", var_specs={
                n: (v.var_type, v.lower_bound, v.upper_bound) for n, v in ir.variables.items()},
                objective_coeffs={}, objective_sense="minimize",
                constraints_list=[(c.coeffs, c.sense, -c.constant) for c in ir.constraints])
            point = verified_point(ir, response.variable_values or {})
            if point is None:
                point = exact_feasible_point(ir, local)
            if point is not None:
                sides[name] = {"point": {n: str(x) for n, x in point.items()}}
            elif binary_names(ir):
                tree = split_tree(ir, CONTRADICTION, local, [MAX_NODES])
                if tree is None:
                    return None
                sides[name] = {"empty": tree}
            else:
                return None
    finally:
        budget.calls.extend(local.calls)
    statuses = [next(iter(v)) for v in sides.values()]
    if "empty" not in statuses:
        return None
    both = statuses.count("empty") == 2
    return dict(version=VERSION, kind="pair_emptiness", inputs=digest([reference, candidate]), sides=sides,
                profile=empty_profile(both), verdict="certified" if both else "disproved")


def rational_query(budget, phase, formulas, model_values):
    import z3

    seconds = min(1.0, budget.remaining)
    if seconds < .001:
        return None
    solver = z3.Solver()
    solver.set(timeout=int(1000 * seconds))
    started = perf_counter()
    solver.add(*formulas)
    status = solver.check()
    budget.calls.append({"phase": phase, "status": str(status), "elapsed_seconds": perf_counter() - started,
                         "time_limit": seconds})
    if status != z3.sat or budget.remaining <= 0:
        return None
    model = solver.model()
    values = {key: model.eval(var, model_completion=True) for key, var in model_values.items()}
    return {key: Fraction(var.as_long()) if z3.is_int_value(var) else var.as_fraction()
            for key, var in values.items()}


def dual(source, target, budget, phase):
    import z3

    def number(value):
        return z3.RealVal(str(value))

    rows = constraint_rows(source)
    weights = {name: z3.Real(f"weight_{i}") for i, (name, _) in enumerate(rows)}
    equations = [
        z3.Sum([weights[name] * number(row.coeffs[n]) for name, row in rows if n in row.coeffs])
        == number(target.coeffs.get(n, 0))
        for n in source.variables
    ]
    offsets = z3.Sum([weights[name] * number(row.constant) for name, row in rows])
    constraints = [*equations, offsets >= number(target.constant), *(w >= 0 for w in weights.values())]
    solution = rational_query(budget, phase, constraints, weights)
    if solution is None:
        return None
    certificate = {
        "kind": "rational_nonnegative_combination",
        "weights": {name: str(weight) for name, weight in solution.items() if weight},
    }
    return certificate if check_implication_certificate(source, target, certificate) else None


def exact_farkas(ir, budget):
    """Recover rational multipliers when floating-point reconstruction is inconclusive."""
    import z3

    rows = constraint_rows(ir)
    weights = {key: z3.Real(f"multiplier_{i}") for i, (key, _) in enumerate(rows)}
    as_num = lambda a: z3.RealVal(str(Fraction(str(a))))
    equalities = [
        z3.Sum([weights[key] * as_num(row.coeffs[n]) for key, row in rows if n in row.coeffs]) == 0
        for n in ir.variables
    ]
    contradiction = z3.Sum([weights[key] * as_num(row.constant) for key, row in rows]) >= 1
    values = rational_query(budget, "v6_exact_farkas", [*equalities, contradiction, *(w >= 0 for w in weights.values())], weights)
    if values is None:
        return None
    cert = {"kind": "rational_nonnegative_combination", "weights": {key: str(w) for key, w in values.items() if w}}
    return cert if check_implication_certificate(ir, CONTRADICTION, cert) else None


def exact_feasible_point(ir, budget):
    import z3

    variables = {n: (z3.Int if exact.kind(v) == "integer" else z3.Real)(f"value_{i}")
                 for i, (n, v) in enumerate(ir.variables.items())}
    constraints = [
        z3.Sum([variables[n] * z3.RealVal(str(Fraction(str(a)))) for n, a in row.coeffs.items()])
        + z3.RealVal(str(Fraction(str(row.constant)))) <= 0
        for _, row in constraint_rows(ir)
    ]
    point = rational_query(budget, "v6_exact_feasible_point", constraints, variables)
    return point if point is not None and point_is_feasible(ir, point, snap=False, tolerance=0) else None


def empty_profile(both):
    return dict(feasible_projected="true" if both else "false",
                objective_affine="not_applicable", optimal_value="not_applicable", optimizer_set="not_applicable")


def replay(reference, candidate, proof):
    if not isinstance(proof, dict):
        return False
    if proof.get("version") != VERSION:
        return V5_REPLAY(reference, candidate, proof)
    try:
        if proof["inputs"] != digest([reference, candidate]) or proof.get("verdict") not in {"certified", "disproved"}:
            return False
        ref, cand = [ir_from_dict(ir) for ir in (reference, candidate)]
        exact.validate_input(ref)
        exact.validate_input(cand)
        if proof["kind"] == "pair_emptiness":
            return replay_empty(ref, cand, proof)
        if proof["kind"] == "coordinate_region_counterexample":
            return (proof["verdict"] == "disproved"
                    and proof["profile"] == region_profile_for_verdict("disproved")
                    and check_coordinate_region_witness(ref, cand, proof["mapping"], proof["witness"]))
        if proof["kind"] == "projected_feasibility":
            ctx, traces = region_context(ref, cand, proof["mapping"], QueryBudget(60))
            obligations = proof["obligations"]
            if traces != proof["traces"] or set(obligations) != set(OBLIGATIONS):
                return False
            for name, (source, target) in OBLIGATIONS.items():
                value = obligations[name]
                if "trees" in value:
                    if not coordinate_bijection(ref, cand, proof["mapping"], binary_only=True):
                        return False
                    trees = value["trees"]
                    rows = exact.leq(ctx[target])
                    if (value["status"] != "true" or len(rows) != len(trees) or not all(
                            replay_row(ctx[source], row, tree) for row, tree in zip(rows, trees))):
                        return False
                elif not exact.check_contained(ctx[source], ctx[target], value):
                    return False
            return proof["profile"] == region_profile(obligations) and proof["verdict"] == region_verdict(obligations)
        if proof["kind"] != "binary_containment":
            return False
        mapping, limits = proof["mapping"], proof["limits"]
        exact.validate_map(ref, cand, mapping)
        if (not coordinate_bijection(ref, cand, mapping, binary_only=True) or limits != exact.LIMITS
                or proof["lattice"] != exact_v5.lattice_certificate(ref, cand, mapping)):
            return False
        ctx, traces = exact_v5.context(ref, cand, mapping, QueryBudget(60), limits, True)
        if traces != proof["traces"] or set(proof["trees"]) != set(OBLIGATIONS):
            return False
        for name, (source, target) in OBLIGATIONS.items():
            rows = exact.leq(ctx[target])
            trees = proof["trees"][name]
            if len(rows) != len(trees) or not all(
                    replay_row(ctx[source], row, tree) for row, tree in zip(rows, trees)):
                return False
        obj = proof["objective"]
        if obj.get("status") not in {"certified", "disproved"} or not check_objective_evidence(ctx["f"], ctx["g"], obj):
            return False
        profile = dict(feasible_projected="true", objective_affine="true" if obj["status"] == "certified" else "false",
                       optimal_value="unknown", optimizer_set="unknown")
        return proof["profile"] == profile and proof["verdict"] == exact.verdict(profile)
    except (AttributeError, ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError, exact.Incomplete):
        return False


def replay_empty(ref, cand, proof):
    if set(proof["sides"]) != {"reference", "candidate"}:
        return False
    count = 0
    for side, ir in (("reference", ref), ("candidate", cand)):
        evidence = proof["sides"][side]
        if set(evidence) == {"empty"} and check_tree(ir, CONTRADICTION, evidence["empty"], [MAX_NODES]):
            count += 1
        elif set(evidence) != {"point"} or not point_is_feasible(
                ir, {n: Fraction(x) for n, x in evidence["point"].items()}, snap=False, tolerance=0):
            return False
    both = count == 2
    return bool(count) and proof["profile"] == empty_profile(both) and proof["verdict"] == ("certified" if both else "disproved")


def region_context(ref, cand, mapping, budget):
    lattice = all(exact.kind(v) == "integer" for m in (ref, cand) for v in m.variables.values())
    if lattice:
        exact_v5.lattice_certificate(ref, cand, mapping)
    return exact_v5.context(ref, cand, mapping, budget, exact.LIMITS, lattice)


def region_verdict(obligations):
    values = {p["status"] for p in obligations.values()}
    return "disproved" if "false" in values else "certified" if values == {"true"} else "unknown"


def region_profile(obligations):
    return region_profile_for_verdict(region_verdict(obligations))


def region_profile_for_verdict(verdict):
    return {"feasible_projected": {"disproved": "false", "certified": "true"}.get(verdict, "unknown"),
            "objective_affine": "not_applicable", "optimal_value": "not_applicable", "optimizer_set": "not_applicable"}


def check_coordinate_region_witness(ref, cand, mapping, witness):
    """Use the unique lift of a rational reference point under a coordinate bijection."""
    exact.validate_map(ref, cand, mapping)
    if not coordinate_bijection(ref, cand, mapping):
        return False
    point = {name: Fraction(str(value)) for name, value in witness["point"].items()}
    if set(point) != set(ref.variables):
        return False
    expressions = mapping["expressions"]
    if mapping["direction"] == "candidate_from_reference":
        lift = {name: exact.expression(expr, point) for name, expr in expressions.items()}
    else:
        lift = {}
        for name, expr in expressions.items():
            variable, coefficient = next((v, Fraction(str(c))) for v, c in expr["coeffs"].items() if Fraction(str(c)))
            lift[variable] = (point[name] - Fraction(str(expr.get("constant", 0)))) / coefficient
    if witness["direction"] == "under_constraining":
        return point_is_feasible(cand, lift, snap=False, tolerance=0) and point_violates(ref, point, tolerance=0)
    return (witness["direction"] == "over_constraining"
            and point_is_feasible(ref, point, snap=False, tolerance=0) and point_violates(cand, lift, tolerance=0))


def coordinate_region_witness(reference, candidate, ref, cand, mapping, budget):
    from src.experiment.fresh.deadlines import PhaseTimeout, deadline
    from src.experiment.fresh.method import p0

    seconds = min(1, budget.remaining)
    if seconds <= 0:
        return None
    try:
        with deadline(seconds):
            legacy = p0(reference, candidate, mapping, seconds)
    except (exact.Incomplete, PhaseTimeout):
        return None
    if legacy["verdict"] != "disproved" or budget.remaining <= 0:
        return None
    diagnostic = (legacy.get("legacy_proof") or {}).get("diagnostic") or {}
    for key in ("right_evidence", "left_evidence"):
        evidence = diagnostic.get(key) or {}
        if evidence.get("direction") in {"under_constraining", "over_constraining"} and evidence.get("variable_assignment"):
            witness = {"direction": evidence["direction"], "point": evidence["variable_assignment"]}
            if check_coordinate_region_witness(ref, cand, mapping, witness):
                return witness
    return None


def rational_containment(source, target, budget):
    """Produce a replayable separating point or one implication certificate per target row."""
    import z3

    variables = {name: z3.Real(f"region_{i}") for i, name in enumerate(source.variables)}

    def term(row):
        return z3.RealVal(str(row.constant)) + z3.Sum([
            variables[name] * z3.RealVal(str(value)) for name, value in row.coeffs.items()
        ])

    target_rows = exact.leq(target)
    constraints = [term(row) <= 0 for _, row in constraint_rows(source)]
    violation = z3.Or([term(row) > 0 for row in target_rows])
    point = rational_query(budget, "region_rational_point", [*constraints, violation], variables)
    if point is not None:
        proof = {"status": "false", "point": {n: str(value) for n, value in point.items()}}
    else:
        certificates = []
        for row in target_rows:
            if budget.remaining < .001:
                return None
            certificate = dual(source, row, budget, "region_rational_implication")
            if certificate is None:
                return None
            certificates.append(certificate)
        proof = {"status": "true", "certificates": certificates}
    return proof if budget.remaining > 0 and exact.check_contained(source, target, proof) else None


def region_only(reference, candidate, mapping, budget, settings, *, variant="exact_rational"):
    """Check projected feasibility on its own clock for the ORSMT comparison."""
    if not mapping:
        return None
    coordinate_witness, continue_rows = REGION_VARIANTS[variant]
    ref, cand = [ir_from_dict(ir) for ir in (reference, candidate)]
    try:
        exact.validate_input(ref)
        exact.validate_input(cand)
        exact.validate_map(ref, cand, mapping)
        if coordinate_witness and coordinate_bijection(ref, cand, mapping):
            witness = coordinate_region_witness(reference, candidate, ref, cand, mapping, budget)
            if witness is not None:
                return {"version": VERSION, "kind": "coordinate_region_counterexample", "mapping": mapping,
                        "inputs": digest([reference, candidate]), "witness": witness,
                        "profile": region_profile_for_verdict("disproved"), "verdict": "disproved"}
        all_integer = all(exact.kind(v) == "integer" for model in (ref, cand) for v in model.variables.values())
        if all_integer:
            try:
                early = V5_VERIFY(reference, candidate, mapping, budget, settings=settings)
                if early["profile"]["feasible_projected"] in {"true", "false"}:
                    return early
            except exact.Incomplete:
                pass
        ctx, traces = region_context(ref, cand, mapping, budget)
    except exact.Incomplete:
        return None
    binary = coordinate_bijection(ref, cand, mapping, binary_only=True)
    obligations = {}
    for name, (source, target) in OBLIGATIONS.items():
        value = exact.contained(ctx[source], ctx[target], budget, continue_rows=continue_rows)
        if value["status"] == "unknown" and binary:
            trees = []
            for row in exact.leq(ctx[target]):
                tree = prove_row(ctx[source], row, budget)
                if tree is None:
                    break
                trees.append(tree)
            else:
                value = {"status": "true", "trees": trees}
        obligations[name] = value
    if (variant == "exact_rational" and region_verdict(obligations) == "unknown"
            and all(exact.kind(v) == "continuous" for model in (ref, cand) for v in model.variables.values())
            and coordinate_bijection(ref, cand, mapping)):
        for name, (source, target) in OBLIGATIONS.items():
            if obligations[name]["status"] != "unknown" or budget.remaining < .001:
                continue
            evidence = rational_containment(ctx[source], ctx[target], budget)
            if evidence is not None:
                obligations[name] = evidence
                if evidence["status"] == "false":
                    break
    return {"version": VERSION, "kind": "projected_feasibility", "mapping": mapping,
            "inputs": digest([reference, candidate]), "traces": traces, "obligations": obligations,
            "profile": region_profile(obligations), "verdict": region_verdict(obligations)}


class Verifier:
    def __init__(self, *, with_binary):
        self.with_binary = with_binary
        self.legacy_seconds = LEGACY_SECONDS_PER_PAIR
        self.paths = Counter()

    def verify(self, reference, candidate, mapping, budget, *, projection="P1", settings=None):
        if projection != "P1":
            return V5_VERIFY(reference, candidate, mapping, budget, projection=projection, settings=settings)
        ref, cand = [ir_from_dict(ir) for ir in (reference, candidate)]
        exact.validate_input(ref)
        exact.validate_input(cand)
        exact.validate_map(ref, cand, mapping)
        if self.legacy_seconds > 0 and coordinate_bijection(ref, cand, mapping):
            from src.experiment.fresh.method import p0
            seconds = min(1, self.legacy_seconds, budget.remaining)
            if seconds > 0:
                start = perf_counter()
                try:
                    legacy = p0(reference, candidate, mapping, seconds)
                    if (perf_counter() - start < seconds and legacy["verdict"] == "disproved"
                            and replay(reference, candidate, legacy)):
                        self.paths["coordinate_counterexample"] += 1
                        return legacy
                except exact.Incomplete:
                    pass
                finally:
                    self.legacy_seconds -= perf_counter() - start
        try:
            proof = V5_VERIFY(reference, candidate, mapping, budget, settings=settings)
        except exact.Incomplete as exc:
            self.paths[str(exc)] += 1
            raise
        self.paths["projection_" + proof["verdict"]] += 1
        if (proof["verdict"] == "unknown" and self.with_binary and budget.remaining > 0
                and coordinate_bijection(ref, cand, mapping, binary_only=True)):
            local = QueryBudget(min(4, budget.remaining))
            try:
                extended = binary_proof(ref, cand, mapping, local, proof["limits"])
                if extended is not None and local.remaining > 0:
                    self.paths["binary_" + extended["verdict"]] += 1
                    return dict(extended, version=VERSION, inputs=digest([reference, candidate]), mapping=mapping)
                self.paths["binary_budget_limit" if local.remaining <= 0 else "binary_proof_incomplete"] += 1
            except exact.Incomplete:
                self.paths["binary_proof_incomplete"] += 1
            finally:
                budget.calls.extend(local.calls)
        return proof
