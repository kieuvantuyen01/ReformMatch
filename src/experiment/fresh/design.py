"""Reproducible fresh cohorts. No historical records or evaluator decisions."""
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
import random
from .oracle import audit

FAMILIES = ("blending", "production", "transportation", "assignment", "knapsack_covering", "network")
RELATIONS = ("rename", "coordinate_affine", "sparse_affine", "continuous_projection", "objective_rows", "integer_projection")
SEED = 20261105


def variable(kind="continuous", lower=0, upper=2, auxiliary=False):
    return {"var_type": kind, "lower_bound": str(lower), "upper_bound": str(upper), "is_auxiliary": auxiliary}


def row(a, b=0, sense="<=", name="row"):
    return {"name": name, "coeffs": {n: str(v) for n, v in a.items() if v}, "constant": str(b), "sense": sense}


def model(variables, constraints, objective, name="fresh", constant=0):
    return {"problem_name": name, "variables": variables, "constraints": constraints,
            "objective_sense": "minimize", "objective_coeffs": {n: str(v) for n, v in objective.items()},
            "objective_constant": str(constant), "metadata": {"source": "fresh-study-v2"}}


def mapping(expressions, forward=False):
    return {"direction": "reference_from_candidate" if forward else "candidate_from_reference",
            "expressions": {n: {"coeffs": {v: str(a) for v, a in e.items()}, "constant": "0"} for n, e in expressions.items()}}


def base(family, index, split, seed=SEED):
    rng = random.Random(f"{seed}:{family}:{index}:{split}")
    integer = index % 2 == 1
    kind = "integer" if integer else "continuous"
    names = ["x0", "x1", "x2", "x3"] if family in {"transportation", "assignment"} else ["x0", "x1", "x2"]
    variables = {n: variable(kind, 0, 2+index % 3) for n in names}
    costs = {n: rng.randint(1, 9) for n in names}
    anchor = {n: Q(1) for n in names}
    if family == "blending":
        constraints = [row({n: -1 for n in names}, 2), row({"x0": 2, "x1": -1, "x2": -1})]
    elif family == "production":
        constraints = [row({"x0": 2, "x1": 1, "x2": 1}, -6), row({"x0": -1, "x1": -1}, 1)]
    elif family == "transportation":
        constraints = [row({"x0": 1, "x1": 1}, -2, "=="), row({"x2": 1, "x3": 1}, -2, "=="),
                       row({"x0": 1, "x2": 1}, -2, "==")]
    elif family == "assignment":
        variables = {n: variable("binary" if integer else kind, 0, 1) for n in names}
        constraints = [row({"x0": 1, "x1": 1}, -1, "=="), row({"x2": 1, "x3": 1}, -1, "=="),
                       row({"x0": 1, "x2": 1}, -1, "==")]
        anchor = {"x0": Q(1), "x1": Q(0), "x2": Q(0), "x3": Q(1)}
    elif family == "knapsack_covering":
        constraints = [row({"x0": 2, "x1": 3, "x2": 1}, -8), row({n: -1 for n in names}, 1)]
        costs = {n: -a for n, a in costs.items()}
    else:
        constraints = [row({"x0": 1, "x1": -1, "x2": -1}, 1, "=="), row({"x1": -1, "x2": -1}, 1)]
        anchor = {"x0": Q(1), "x1": Q(1), "x2": Q(1)}
    # Parameters genuinely vary, while feasibility of the stored construction
    # anchor is maintained. Cost variation alone is not called new structure.
    for c in constraints:
        c["name"] = f"r{constraints.index(c)}"
    if seed != SEED:
        # New costs, bounds and row geometry; positive row scaling alone would
        # merely disguise the old feasible set. Preserve a construction anchor.
        if family != 'assignment':
            for spec in variables.values():
                spec['upper_bound'] = str(rng.randint(2, 4))
        if family in {'transportation', 'network'}:
            anchor = {n: Q(rng.randint(1, int(spec['upper_bound']))) for n,spec in variables.items()}
        if family == 'assignment':
            anchor = ({'x0': Q(0), 'x1': Q(1), 'x2': Q(1), 'x3': Q(0)}
                      if rng.randrange(2) else anchor)
        for constraint in constraints:
            preserve_incidence = family in {'assignment', 'transportation', 'network'}
            coefficients = {n: Q(a)*(1 if preserve_incidence else rng.randint(1, 3))
                            for n, a in constraint['coeffs'].items()}
            slack = 0 if constraint['sense'] == '==' else rng.randint(0, 3)
            constraint['coeffs'] = {n: str(a) for n, a in coefficients.items()}
            constraint['constant'] = str(-sum(a*anchor[n] for n,a in coefficients.items())-slack)
    return model(variables, constraints, costs, f"fresh_{split}_{family}_{index}"), anchor


def pullback(reference, forward, candidate_variables):
    """Construct C(y) = R(Ay+b), retaining all reference bounds as rows."""
    c = model(deepcopy(candidate_variables), [], {}, reference["problem_name"]+"_candidate")
    source = list(reference["constraints"])
    for n, v in reference["variables"].items():
        source += [row({n: -1}, v["lower_bound"]), row({n: 1}, -Q(v["upper_bound"]))]
    def substitute(coeffs, const):
        a, b = {}, Q(str(const))
        for n, v in coeffs.items():
            e = forward["expressions"][n]
            b += Q(str(v))*Q(e.get("constant", 0))
            for y, t in e["coeffs"].items():
                a[y] = a.get(y, Q(0))+Q(str(v))*Q(str(t))
        return a, b
    for i, r in enumerate(source):
        a, b = substitute(r["coeffs"], r["constant"])
        c["constraints"].append(row(a, b, r["sense"], f"c{i}"))
    a, b = substitute(reference["objective_coeffs"], reference["objective_constant"])
    c["objective_coeffs"], c["objective_constant"] = {n: str(v) for n, v in a.items()}, str(b)
    return c


def transformed(reference, relation, anchor):
    names = sorted(reference["variables"])
    translate = {n: f"v{len(names)-i}" for i, n in enumerate(names)}
    forward = mapping({n: {translate[n]: 1} for n in names}, True)
    variables = {translate[n]: deepcopy(reference["variables"][n]) for n in names}
    if relation == "coordinate_affine":
        n, y = names[0], translate[names[0]]
        if reference["variables"][n]["var_type"] in {"integer", "binary"}:
            forward["expressions"][n]["coeffs"][y] = "-1"
            variables[y] = variable("integer", -Q(reference["variables"][n]["upper_bound"]), 0)
        else:
            forward["expressions"][n] = {"coeffs": {y: "1/2"}, "constant": "-1/2"}
            variables[y] = variable("continuous", 1, 2*Q(reference["variables"][n]["upper_bound"])+1)
    if relation == "sparse_affine":
        first, second = translate[names[0]], translate[names[1]]
        forward["expressions"][names[0]]["coeffs"][second] = "2"
        third = translate[names[2]]
        forward["expressions"][names[0]]["coeffs"][third] = "-1"
        upper = Q(reference["variables"][names[1]]["upper_bound"])
        extent = Q(reference["variables"][names[0]]["upper_bound"])+Q(reference["variables"][names[2]]["upper_bound"])
        variables[first] = variable("integer" if variables[first]["var_type"] in {"integer", "binary"} else "continuous", -2*upper, extent)
    if relation == "integer_projection":
        n = translate[names[0]]
        upper = Q(reference["variables"][names[0]]["upper_bound"])
        variables[n] = variable("binary", 0, 1)
        variables["aux"] = variable("integer", 0, upper//2, True)
        forward["expressions"][names[0]]["coeffs"]["aux"] = "2"
    candidate = pullback(reference, forward, variables)
    if relation == "continuous_projection":
        n = translate[names[0]]
        candidate["variables"]["aux"] = variable("continuous", 0, reference["variables"][names[0]]["upper_bound"], True)
        # Replace a real row by an existential interval, not aux == coordinate.
        original = candidate["constraints"].pop(0)
        if original["sense"] == "==":
            candidate["constraints"].append(row({v: -Q(a) for v, a in original["coeffs"].items()}, -Q(original["constant"])))
        a = Q(original["coeffs"].pop(n))
        original["coeffs"]["aux"] = str(a)
        original["sense"] = "<="
        candidate["constraints"].append(original)
        candidate["constraints"].append(row({n: 1, "aux": -1} if a > 0 else {n: -1, "aux": 1}, name="aux_interval"))
    if relation == "objective_rows":
        candidate["objective_coeffs"] = {n: str(2*Q(v)) for n, v in candidate["objective_coeffs"].items()}
        candidate["objective_constant"] = "3"
        candidate["constraints"] = [row({n: 2*Q(v) for n, v in r["coeffs"].items()}, 2*Q(r["constant"]), r["sense"], r["name"])
                                      for r in candidate["constraints"]]
    # One semantic edit removes a known feasible reference point under the
    # supplied map. It is not a label over all possible alternative maps.
    negative = deepcopy(candidate)
    e = forward["expressions"][names[0]]
    negative["constraints"].append(row({n: Q(a) for n, a in e["coeffs"].items()},
        Q(e.get("constant", 0))-anchor[names[0]]+Q(1, 2), name="semantic_edit"))
    if relation == "integer_projection":
        # Remove odd image points; the continuous relaxation fills these holes.
        negative["constraints"].pop()
        # Exclude the known feasible anchor's parity. New capacity instances
        # can have an even-only feasible coordinate, so always choosing zero
        # would sometimes produce an equivalent perturbation.
        bit = str(1-int(anchor[names[0]]) % 2)
        negative["variables"][translate[names[0]]]["lower_bound"] = bit
        negative["variables"][translate[names[0]]]["upper_bound"] = bit
    return candidate, negative, forward


def controlled(split, ledger, seed=SEED):
    count = 4 if split == "development" else 8
    result = []
    for family in FAMILIES:
        for i in range(count):
            reference, anchor = base(family, i, split, seed)
            prefix = "" if seed == SEED else f"v3-{seed}:"
            ancestor = f"{prefix}{split}:{family}:{i}"
            for relation in RELATIONS:
                if relation == "integer_projection" and i % 2 == 0:
                    continue
                positive, negative, supplied = transformed(reference, relation, anchor)
                for equivalent, candidate in ((True, positive), (False, negative)):
                    record_id = f"{ancestor}:{relation}:{'positive' if equivalent else 'perturbed'}"
                    oracle = audit(reference, candidate, supplied)
                    if oracle["label"] is not equivalent:
                        ledger.append({"record_id": record_id, "expected": equivalent, "oracle": oracle,
                            "reference_ir": reference, "candidate_ir": candidate, "supplied_mapping": supplied,
                            "action": "rejected_before_method_run", "reason": "oracle_unknown_or_label_mismatch"})
                        raise ValueError(f"Independent oracle rejected construction: {record_id}: {oracle}")
                    result.append({"record_id": record_id, "ancestor_id": ancestor, "family": family,
                        "split": split, "cohort": "controlled", "relation": relation, "reference_ir": reference,
                        "candidate_ir": candidate, "supplied_mapping": supplied,
                        "gold": {"scope": "provided_mapping", "supplied_map": equivalent,
                                 "discovery_positive": equivalent, "global_negative": None, "oracle": oracle},
                        "mechanism": {"sparse_affine": "three_variable_weighted_map", "continuous_projection": "inequality_elimination",
                                      "integer_projection": "finite_lattice_projection"}.get(relation, relation)})
    return result


def boundaries():
    templates = ("same_value", "same_optimizers", "objective_order", "epigraph", "integer_holes",
                 "empty_unbounded", "below_tolerance", "outside_grammar")
    result = []
    for template in templates:
        for j in range(6):
            upper = 2+j
            ref = model({"x": variable("continuous", 0, upper)}, [], {"x": 1})
            cand = deepcopy(ref)
            supplied = mapping({"x": {"x": 1}})
            if template == "same_value":
                cand["variables"]["x"]["lower_bound"] = "-1"
                cand["variables"]["x"]["upper_bound"] = str(upper+1)
                cand["objective_constant"] = "1"
            elif template == "same_optimizers":
                cand["variables"]["x"]["upper_bound"] = str(upper+1)
            elif template == "objective_order":
                cand["objective_coeffs"]["x"] = "-1"
            elif template == "epigraph":
                cand["variables"]["t"] = variable("continuous", 0, upper+1, True)
                cand["constraints"] = [row({"x": 1, "t": -1})]
                cand["objective_coeffs"] = {"t": "1"}
                supplied = mapping({"x": {"x": 1}}, True)
            elif template == "integer_holes":
                ref["variables"]["x"] = variable("integer", 0, 2*upper)
                cand = model({"z": variable("integer", 0, upper)}, [], {"z": 2})
                supplied = mapping({"x": {"z": 2}}, True)
            elif template == "empty_unbounded":
                if j % 2:
                    ref["variables"]["x"]["upper_bound"] = "inf"
                    cand = deepcopy(ref)
                    ref["objective_coeffs"]["x"] = cand["objective_coeffs"]["x"] = "-1"
                else:
                    if j in {0, 2}:
                        ref["constraints"] = [row({"x": 1}, 1)]
                    if j in {0, 4}:
                        cand["constraints"] = [row({"x": 1}, 1)]
            elif template == "below_tolerance":
                cand["variables"]["x"]["upper_bound"] = str(Q(upper)-Q(1, 10**10))
            else:
                ref = model({f"x{i}": variable("continuous", 0, upper) for i in range(5)}, [], {"x0": 1})
                supplied = mapping({f"x{i}": {f"y{i}": 1} for i in range(5)}, True)
                supplied["expressions"]["x0"]["coeffs"].update({"y1": "3", "y2": "5", "y3": "7", "y4": "11"})
                cv = {f"y{i}": variable("continuous", -26*upper, upper) for i in range(5)}
                cand = pullback(ref, supplied, cv)
            oracle = audit(ref, cand, supplied)
            from .oracle import audit_emptiness
            global_negative = (audit_emptiness(ref, cand)["label"] is False) if template == "empty_unbounded" else None
            result.append({"record_id": f"boundary:{template}:{j}", "ancestor_id": f"boundary:{template}",
                "family": template, "split": "test", "cohort": "boundary", "relation": template,
                "reference_ir": ref, "candidate_ir": cand, "supplied_mapping": supplied,
                "gold": {"scope": "provided_mapping", "supplied_map": oracle["label"],
                         "discovery_positive": oracle["label"] is True,
                         "global_negative": global_negative, "oracle": oracle}})
    return result


def natural_tasks(seed=SEED):
    tasks = []
    for family in FAMILIES:
        for i in range(4):
            ref, _ = base(family, i, "natural", seed)
            # Explicit numerical specifications make the reference auditable;
            # these are new parameter instances of six templates, not a claim
            # of broad out-of-distribution natural-language coverage.
            text = f"A {family.replace('_', ' ')} planning task. Choose quantities "
            text += ", ".join(f"{n} ({v['var_type']}, between {v['lower_bound']} and {v['upper_bound']})" for n, v in ref["variables"].items())+". "
            text += "Minimize "+" + ".join(f"({a}) times {n}" for n, a in ref["objective_coeffs"].items())+". Requirements: "
            text += "; ".join(" + ".join(f"({a}) times {n}" for n, a in r["coeffs"].items())+f" {r['sense']} {-Q(r['constant'])}" for r in ref["constraints"])+"."
            for style in ("direct", "alternative"):
                prefix = "" if seed == SEED else f"v3-{seed}:"
                tasks.append({"record_id": f"{prefix}natural:{family}:{i}:{style}", "ancestor_id": f"{prefix}natural:{family}:{i}",
                              "family": family, "prompt_id": style, "text": text, "reference_ir": ref,
                              "reference_audit": "pending_two_reviewers", "split": "test", "cohort": "natural"})
    return tasks
