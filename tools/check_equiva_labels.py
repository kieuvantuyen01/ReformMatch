"""Check EquivaFormulation disagreements at the original parsed precision."""
from collections import Counter
import json
from pathlib import Path
import z3

from src.benchmark.verified_evaluation import ir_from_dict
from src.experiment.fresh import exact
from tools.reformmatch_next import integrated


def redundant(ref, cand):
    a, b = map(ir_from_dict, (ref, cand))
    if {n: exact.kind(v) for n, v in a.variables.items()} != {n: exact.kind(v) for n, v in b.variables.items()}:
        raise ValueError("Different variable domains")
    x = {n: (z3.Int if exact.kind(v) == "integer" else z3.Real)(n) for n, v in a.variables.items()}

    def region(model):
        rows = []
        for row in exact.rows(model):
            lhs = sum(z3.RealVal(str(v))*x[n] for n, v in row.a.items()) + z3.RealVal(str(row.b))
            rows.append(lhs == 0 if row.equality else lhs <= 0)
        return z3.And(*rows)

    solver = z3.Solver()
    solver.set(timeout=10000)
    solver.add(z3.Xor(region(a), region(b)))
    return solver.check() == z3.unsat


def main():
    inputs = json.loads(Path("data/integrated/equiva/inputs.json").read_text())
    decisions = json.loads(Path("results/integrated/equiva/decisions.json").read_text())
    cases = {(x["record_id"], x["condition"]): x for x in inputs}
    current = Path("results/alignment/affine.jsonl")
    def negatives(rows):
        return Counter((r["record_id"], r["condition"], r["verdict"]) for r in rows
                       if r["arm"] == "struct_affine" and r["label"] == "false")
    if negatives(decisions) != negatives(map(json.loads, current.read_text().splitlines())):
        raise ValueError("The two affine runs disagree on a negative-labeled pair")
    outcomes = Counter()
    for r in decisions:
        if r["arm"] != "struct_affine" or r["label"] != "false":
            continue
        name = r["record_id"]
        mode = r["condition"]
        outcomes[mode, r["verdict"]] += 1
        if r["verdict"] == "unknown":
            continue
        case = cases[name, mode]
        ref, cand, proof = case["reference_ir"], case["candidate_ir"], r["proof"]
        if r["verdict"] != proof["verdict"] or not integrated.replay(ref, cand, proof):
            raise ValueError(name)
        if r["verdict"] == "disproved":
            if proof["kind"] != "emptiness_mismatch" or proof["empty_side"] != "candidate":
                raise ValueError(name)
        elif mode == "original_names":
            expressions = proof["mapping"]["expressions"]
            if not all(e["coeffs"] == {k: "1"} and e["constant"] == "0" for k, e in expressions.items()):
                raise ValueError(name)
            if not redundant(ref, cand):
                raise ValueError(name)
        print(name, mode, proof["kind"])
    for mode in ("original_names", "renamed"):
        if [outcomes[mode, v] for v in ("certified", "disproved", "unknown")] != [23, 10, 651]:
            raise ValueError("Unexpected disagreement count")
    print(outcomes)


if __name__ == "__main__":
    main()
