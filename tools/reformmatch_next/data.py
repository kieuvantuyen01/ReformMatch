"""Create independent controlled pairs and a ranked Bench4Opt review pool."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
import random

from src.experiment.fresh import design, independent
from src.experiment.fresh.oracle import audit, audit_emptiness
from tools import fresh_v6 as v6, fresh_v6_data as old_data

SEED = 20261202
FAMILIES = design.FAMILIES
RELATIONS = ("indexed_rename", "coordinate_affine", "sparse_affine", "continuous_projection",
             "objective_rows", "integer_projection")
DEVELOPMENT_SIZE = 4
TEST_SIZE = 20
SMALL_BUCKET = "5–16"
LARGE_BUCKET = "17–128"
REFERENCE_QUOTA = 12
REFERENCE_REVIEW_RESERVE = 12


def reference(family, index, split):
    rng = random.Random(f"{SEED}:{split}:{family}:{index}")
    rows = 3 + index % 4
    columns = 2 + (index // 4) % 3
    discrete = family in {"assignment", "knapsack_covering"} or family != "blending" and index % 2 == 1
    binary = family in {"assignment", "knapsack_covering"}
    kind = "binary" if binary else "integer" if discrete else "continuous"

    axes = [(i, j) for i in range(rows) for j in range(columns)]
    if family == "network":
        columns = rows
        axes = [(i, j) for i in range(rows) for j in range(rows) if j != i and ((j - i) % rows in (1, 2))]
    name = lambda i, j: f"x_{i}_{j}"
    anchor = {name(i, j): Q(int(j == (i + index) % columns) if binary else rng.randint(1, 3)) for i, j in axes}
    variables = {
        n: design.variable(kind, 0, 1 if binary else int(value) + rng.randint(1, 4))
        for n, value in anchor.items()
    }

    constraints = []
    def add(coefficients, sense, slack=0):
        if coefficients:
            constant = -sum(value * anchor[n] for n, value in coefficients.items()) - slack
            constraints.append(design.row(coefficients, constant, sense, f"row_{len(constraints)}"))

    for i in range(rows):
        support = [name(i, j) for a, j in axes if a == i]
        if family == "assignment":
            add(dict.fromkeys(support, 1), "==")
        elif family in {"blending", "transportation", "network"}:
            add(dict.fromkeys(support, 1), "<=", rng.randint(0, 2))
        elif family == "production":
            add(dict.fromkeys(support, -1), "<=", rng.randint(0, 1))
        else:
            add(dict.fromkeys(support, -1), "<=")
    for j in range(columns):
        support = [name(i, j) for i, b in axes if b == j]
        if family in {"blending", "transportation"}:
            add(dict.fromkeys(support, 1), "==")
        elif family == "network":
            flow = {name(i, j): -1 for i, k in axes if k == j}
            flow.update({name(j, k): 1 for i, k in axes if i == j})
            add(flow, "==")
        else:
            add({n: rng.randint(1, 3) for n in support}, "<=", rng.randint(0, 2))
    if family in {"blending", "knapsack_covering", "production"}:
        add({n: rng.randint(1, 5) for n in variables}, "<=", rng.randint(0, 5))

    cost = {n: rng.randint(1, 12) for n in variables}
    model = design.model(variables, constraints, cost, f"next_{split}_{family}_{index}")
    model["metadata"] = {"source": "reformmatch-v7-controlled"}
    return model, anchor


def indexed_rename(model, anchor):
    renamed = {}
    for name, spec in model["variables"].items():
        _, i, j = name.split("_")
        renamed[name] = (f"y_{j}_{i}", spec)
    correspondence = design.mapping({name: {new: 1} for name, (new, _) in renamed.items()}, True)
    candidate = design.pullback(model, correspondence, {new: spec for new, spec in renamed.values()})
    return candidate, perturb(candidate, anchor, correspondence), correspondence


def perturb(candidate, anchor, correspondence):
    fault = deepcopy(candidate)
    n = sorted(anchor)[0]
    expression = correspondence["expressions"][n]
    fault["constraints"].append(design.row({n: Q(a) for n, a in expression["coeffs"].items()},
        Q(expression.get("constant", 0)) - anchor[n] + Q(1, 2), name="semantic_edit"))
    return fault


def transformed(model, anchor, relation):
    if relation == "indexed_rename":
        return indexed_rename(model, anchor)
    positive, negative, mapping = design.transformed(model, relation, anchor)
    if relation == "objective_rows" and all(v["var_type"] in {"integer", "binary"} for v in model["variables"].values()):
        for row in positive["constraints"]:
            if row["sense"] == "<=":
                row["constant"] = str(Q(row["constant"]) - Q(1, 2))
        negative = perturb(positive, anchor, mapping)
    return positive, negative, mapping


def case(family, index, split, relation):
    if relation == "integer_projection":
        ref, anchor = design.base(family, 2*index+1, split, SEED)
        ref["metadata"] = {"source": "reformmatch-v7-small-integer"}
    else:
        ref, anchor = reference(family, index, split)
    pos, neg, mapping = transformed(ref, anchor, relation)
    name = f"reformmatch-v7:{split}:{family}:{index}"
    for expected, candidate, suffix in ((True, pos, "positive"), (False, neg, "perturbed")):
        yield dict(record_id=f"{name}:{relation}:{suffix}", ancestor_id=name, family=family,
                   split=split, cohort="controlled", relation=relation, reference_ir=ref,
                   candidate_ir=candidate, supplied_mapping=mapping, expected=expected)


def controlled(split, start=0, step=1):
    if split not in {"development", "test"}:
        raise ValueError("Unsupported split")
    count = DEVELOPMENT_SIZE if split == "development" else TEST_SIZE
    schedule = [(family_index, family, index) for family_index, family in enumerate(FAMILIES) for index in range(count)]
    for offset in range(start, len(schedule), step):
        i, family, index = schedule[offset]
        yield from case(family, index, split, RELATIONS[(i + index) % len(RELATIONS)])


def project_one_auxiliary(candidate, mapping):
    """Exact oracle preprocessing for a single, unobserved continuous interval."""
    aux = [n for n, v in candidate["variables"].items() if v.get("is_auxiliary") and v["var_type"] == "continuous"]
    if len(aux) != 1 or mapping["direction"] != "reference_from_candidate":
        return None
    name = aux[0]
    if name in candidate["objective_coeffs"] or any(name in r["coeffs"] for r in mapping["expressions"].values()):
        return None
    spec = candidate["variables"][name]
    try:
        lo, hi = Q(str(spec["lower_bound"])), Q(str(spec["upper_bound"]))
    except (ValueError, ZeroDivisionError):
        return None
    lower = [({name: Q(-1)}, lo)]
    upper = [({name: Q(1)}, -hi)]
    projected = deepcopy(candidate)
    projected["variables"].pop(name)
    projected["constraints"] = []
    for row in candidate["constraints"]:
        if not Q(str(row["coeffs"].get(name, 0))):
            projected["constraints"].append({**row, "coeffs": {n: a for n, a in row["coeffs"].items() if n != name}})
            continue
        signs = (1, -1) if row["sense"] == "==" else (-1,) if row["sense"] == ">=" else (1,)
        for sign in signs:
            coefficients = {n: sign * Q(a) for n, a in row["coeffs"].items()}
            bound = sign * Q(row["constant"])
            (upper if coefficients[name] > 0 else lower).append((coefficients, bound))
    for low, a in lower:
        for high, b in upper:
            g, h = high[name], -low[name]
            terms = {n: g * low.get(n, 0) + h * high.get(n, 0) for n in set(low) | set(high) if n != name}
            projected["constraints"].append(design.row(terms, g * a + h * b, name=f"oracle_interval_{len(projected['constraints'])}"))
    return projected


def audit_mapping(reference, candidate, mapping):
    reduced = project_one_auxiliary(candidate, mapping)
    checked = audit(reference, reduced if reduced is not None else candidate, mapping)
    if reduced is not None:
        checked["preprocessing"] = {"kind": "one_unobserved_continuous_interval", "projected_sha256": v6.v5.digest(reduced)}
    return checked


def check_controlled(row):
    checked = audit_mapping(row["reference_ir"], row["candidate_ir"], row["supplied_mapping"])
    expected = row["expected"]
    nonempty = audit_emptiness(row["reference_ir"], row["candidate_ir"]) if expected else {}
    if checked["label"] is not expected or expected and (
            nonempty.get("reference_nonempty") is not True or nonempty.get("candidate_nonempty") is not True):
        return {"record": row, "reason": "construction_not_independently_resolved", "oracle": checked, "nonempty": nonempty}
    record = {k: v for k, v in row.items() if k != "expected"}
    record["gold"] = {"scope": "provided_mapping", "supplied_map": expected, "discovery_positive": expected,
                      "global_negative": None, "oracle": checked}
    if expected:
        record["gold"]["nonemptiness"] = nonempty
    return record


def benchmark_pool(source, predecessor, previous_v6, *, max_small=24):
    past = v6.v5.read(predecessor / "preparation.json")["source_groups"]
    excluded = {identity for group in past.values() for identity in group}
    for root in (predecessor, previous_v6):
        path = root / "reference_packets.json"
        if path.exists():
            excluded.update(r["source"]["source_group"] for r in v6.v5.read(path))
    for row in v6.v5.read(predecessor / "reference_revision.json")["replacements"]:
        excluded.update(row[k]["source_group"] for k in ("removed_source", "replacement_source"))
    excluded.update(v6.v5.read(previous_v6 / "selection.json")["prior_source_groups"])
    receipt = v6.v5.read(predecessor / "source_receipt.json")
    if receipt != v6.v5.read(source / "source.json") or v6.v5.sha(source / "test.jsonl") != receipt["files"]["test.jsonl"]:
        raise ValueError("Bench4Opt source revision changed")
    rows = {r["id"]: r for r in map(json.loads, (source / "test.jsonl").read_text().splitlines())}
    grouped = {}
    _, inventory, actual_receipt = independent.inventory(source, max_variables=128)
    if actual_receipt != receipt:
        raise ValueError("Bench4Opt inventory provenance changed")
    for row in inventory:
        identity, count = row.get("identity"), row.get("variables", 0)
        if row["status"] == "eligible" and identity not in excluded and identity[:20] not in excluded and 5 <= count <= 128:
            grouped.setdefault(identity, []).append(row)
    pool, skipped, counts = [], [], Counter()
    for identity, group in sorted(grouped.items(), key=lambda item: (v6.v5.digest([SEED, item[0]]), item[0])):
        bucket = old_data.reference_bucket(group[0]["variables"], large_max=128)
        cap = max_small if bucket == SMALL_BUCKET else REFERENCE_QUOTA + REFERENCE_REVIEW_RESERVE
        if counts[bucket] >= cap:
            continue
        ids = sorted((item["source_id"] for item in group), key=lambda key: (bool(rows[key].get("wp_type")), key))
        packet = old_data.load_reference(rows[ids[0]], identity, ids, source, receipt)
        report = audit_emptiness(packet["reference_ir"], packet["reference_ir"])
        if report["reference_nonempty"] is not True:
            skipped.append({"source_group": identity, "oracle": report, "reason": "nonempty_not_established"})
            continue
        counts[bucket] += 1
        pool.append(dict(packet, bucket=bucket, rank=counts[bucket]))
    if counts[SMALL_BUCKET] < REFERENCE_QUOTA or sum(counts.values()) < 2 * REFERENCE_QUOTA:
        raise ValueError("Not enough nonempty, disjoint Bench4Opt problems for the locked quotas")
    return {"seed": SEED, "excluded_groups": sorted(excluded), "review_pools": dict(counts), "records": pool, "excluded": skipped}
