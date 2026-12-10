"""Fresh controlled formulations for the structure-based search experiment."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from random import Random

from src.experiment.fresh import independent
from tools.reformmatch_next import data as predecessor

SEED = 20261203
SIZE = {"development": 4, "test": 20}


def substitute_name(model, names, rng):
    result = deepcopy(model)
    variables = sorted(names)
    rng.shuffle(variables)
    result["variables"] = {names[n]: model["variables"][n] for n in variables}
    result["objective_coeffs"] = {names[n]: a for n, a in model["objective_coeffs"].items()}
    rng.shuffle(result["constraints"])
    for i, row in enumerate(result["constraints"]):
        ratio = rng.choice((1, 2, 3))
        row["name"] = f"row_{i}"
        row["coeffs"] = {names[n]: str(ratio * Fraction(a)) for n, a in row["coeffs"].items()}
        row["constant"] = str(ratio * Fraction(row["constant"]))
    return result


def mix(row, equality, factor):
    a, b = row["coeffs"], equality["coeffs"]
    values = {n: Fraction(a.get(n, 0)) + factor * Fraction(b.get(n, 0)) for n in a.keys() | b.keys()}
    row["coeffs"] = {n: str(value) for n, value in sorted(values.items()) if value}
    row["constant"] = str(Fraction(row["constant"]) + factor * Fraction(equality["constant"]))


def rewrite(candidate, seed):
    """Use reversible row changes when equalities are present, or add redundancy."""
    clone = deepcopy(candidate)
    rng = Random(seed)
    constraints = clone["constraints"]
    equality = [r for r in constraints if r["sense"] == "=="]
    inequality = [r for r in constraints if r["sense"] == "<=" and len(r["coeffs"]) > 1]
    if equality:
        if inequality:
            mix(rng.choice(inequality), equality[0], rng.choice((-2, -1, 1, 2)))
        if len(equality) > 1:
            mix(equality[1], equality[0], rng.choice((-2, -1, 1, 2)))
    elif len(inequality) > 1:
        first, second = rng.sample(inequality, 2)
        redundant = deepcopy(first)
        mix(redundant, second, 1)
        constraints.append(redundant)
    return clone


def aliases(model, seed):
    return {n: "q" + sha256(f"{seed}:{n}".encode()).hexdigest()[:16] for n in model["variables"]}


def case(family, i, split, relation):
    offset = 104 if split == "development" else 216
    variants = list(predecessor.case(family, offset + i, f"structural-{SEED}-{split}", relation))
    match, mismatch = variants
    seed = f"{SEED}:{split}:{family}:{i}"
    reference = match["reference_ir"]
    positive = match["candidate_ir"]
    original_id = independent.model_identity(reference)
    # Six positive transformations are balanced. Within each family, half of
    # the instances use opaque names and half use the labelled coordinate axes.
    opaque = (i // 2) % 2 == 0
    rewritten = (i + i // 4) % 4 in (1, 2)
    ref_names = aliases(reference, seed + ":reference") if opaque else {n: n for n in reference["variables"]}
    cand_names = aliases(positive, seed + ":candidate") if opaque else {n: n for n in positive["variables"]}
    ref = substitute_name(reference, ref_names, Random(seed + ":order:reference"))
    mapping = {"direction": "reference_from_candidate", "expressions": {}}
    for name, expression in match["supplied_mapping"]["expressions"].items():
        mapping["expressions"][ref_names[name]] = {
            "coeffs": {cand_names[n]: a for n, a in expression["coeffs"].items()}, "constant": expression["constant"]}
    base = f"structural:{SEED}:{split}:{family}:{i}"
    for row, suffix in ((match, "positive"), (mismatch, "perturbed")):
        candidate = row["candidate_ir"]
        if rewritten:
            candidate = rewrite(candidate, seed + ":rewrite")
        candidate = substitute_name(candidate, cand_names, Random(seed + ":order:candidate"))
        yield {
            **row, "record_id": f"{base}:{relation}:{suffix}", "ancestor_id": base, "split": split,
            "reference_ir": ref, "candidate_ir": candidate, "supplied_mapping": mapping,
            "source_base_id": original_id, "opaque": opaque, "row_rewrite": rewritten,
        }


def cases(split):
    for index, family in enumerate(predecessor.FAMILIES):
        for i in range(SIZE[split]):
            relation = predecessor.RELATIONS[(index + i) % len(predecessor.RELATIONS)]
            yield from case(family, i, split, relation)


def make(split, workers=6):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(predecessor.check_controlled, cases(split)))
    accepted = [row for row in records if "gold" in row]
    rejected = [row for row in records if "gold" not in row]
    positive = [r for r in accepted if r["gold"]["discovery_positive"]]
    bases = {r["source_base_id"] for r in positive}
    summary = {
        "pairs": len(accepted), "bases": len(bases),
        "families": dict(Counter(row["family"] for row in positive)),
        "relations": dict(Counter(row["relation"] for row in positive)),
        "opaque": sum(row["opaque"] for row in positive),
        "row_rewrite": sum(row["row_rewrite"] for row in positive),
    }
    return {"version": "reformmatch-structural-controlled-v1", "seed": SEED, "summary": summary, "records": accepted}, rejected
