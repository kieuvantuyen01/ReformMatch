"""Targeted LP stress test. The model family was developed on separate pilot instances."""
from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
from random import Random

from src.experiment.fresh import design
from src.experiment.fresh.exact import point_is_feasible
from src.benchmark.verified_evaluation import ir_from_dict
from tools.run_reformmatch_comparisons import SECONDS, study, task, V8_ROOT

SECONDS["rational_supplied"] = 30


def cases():
    for i in range(12):
        seed = 20261214 + i
        rng = Random(seed)
        n = (2, 3, 5, 10)[i % 4]
        names = [f"x{j}" for j in range(n)]
        anchor = {k: Q(rng.randint(12000000, 17000000), 11233417) for k in names}
        rows = []
        for j in range(n):
            a = {k: Q(rng.randint(1, 10), rng.randint(17, 100)) for k in names}
            rows.append(design.row(a, -sum(a[k] * anchor[k] for k in names), name=f"c{j}"))
        coeffs = {k: sum(Q(r["coeffs"][k]) for r in rows) for k in names}
        offset = sum(Q(r["constant"]) for r in rows)
        variables = {k: design.variable(upper="inf") for k in names}
        base = design.model(variables, rows, {names[0]: 1})
        for condition in ("redundant", "forward", "reverse"):
            gap = Q(0) if condition == "redundant" else Q(1, 10 ** (6, 10, 15)[i // 4])
            amended = deepcopy(base)
            amended["constraints"].append(design.row(coeffs, offset + gap, name="sum"))
            assert point_is_feasible(ir_from_dict(base), anchor, snap=False, tolerance=0)
            assert point_is_feasible(ir_from_dict(amended), anchor, snap=False, tolerance=0) == (gap == 0)
            ref, cand = (amended, base) if condition == "forward" else (base, amended)
            yield dict(record_id=f"rational:{seed}:{condition}", ancestor_id=str(seed), condition=condition,
                       label=str(gap == 0).lower(), stratum=str(n), reference_ir=ref, candidate_ir=cand,
                       supplied_mapping=design.mapping({k: {k: 1} for k in names}, True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    config = study.settings(V8_ROOT)
    with args.destination.open("x") as f:
        for record in cases():
            for method in ("original", "integrated"):
                result = task("rational_supplied", method, record, config, unified=True)
                result.pop("maps")
                if result["verdict"] != "unknown" and (result["verdict"] == "certified") != (record["label"] == "true"):
                    raise ValueError("Incorrect verdict")
                f.write(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
