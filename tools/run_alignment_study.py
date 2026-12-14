"""CPU-only matched comparisons using the released normalized inputs."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
from time import perf_counter
from unittest.mock import patch

import z3

from src.benchmark.verified_evaluation import ir_from_dict
from src.experiment.fresh import design, recent_baselines
from tools import reformmatch_structure as structure
from tools.reformmatch_bounds import prepare
from tools.run_reformmatch_comparisons import study, V8_ROOT, task, SECONDS
from tools.reformmatch_next import integrated, verifier

PANELS = {
    "syntax": ("controlled", "bench_discovery"),
    "eligibility": ("equiva", "controlled", "bench_discovery"),
    "lp": ("lp_supplied",),
    "sample": ("equiva",),
    "auxiliary": ("auxiliary",),
    "ablation": ("controlled",),
    "bench": ("bench_discovery",),
    "affine": ("equiva",),
    "order": ("equiva",),
}
SECONDS["lp_supplied"] = 30


def normalize(ir):
    """Change syntactic indices only, never infer a permutation from labels."""
    out = deepcopy(ir)
    def name(n):
        m = re.fullmatch(r"([A-Za-z]+)_?(\d+(?:_\d+)*)", n)
        return m[1] + "[" + m[2].replace("_", ",") + "]" if m else n
    def remap(d):
        mapped = {name(k): v for k, v in d.items()}
        if len(mapped) != len(d):
            raise ValueError("Non-injective normalization")
        return mapped
    out["variables"] = remap(out["variables"])
    for n, v in out["variables"].items():
        if "name" in v:
            v["name"] = n
    out["objective_coeffs"] = remap(out["objective_coeffs"])
    for row in out["constraints"]:
        row["coeffs"] = remap(row["coeffs"])
    return out


def lp_cases():
    """Independent rational simplex pairs with analytically known witnesses."""
    for i in range(12):
        n = 2 + i % 4
        den = (7, 101, 10007, 1000003)[i // 3]
        names = [f"x{j}" for j in range(n)]
        coeffs = {k: j + 1 for j, k in enumerate(names)}
        variables = {k: design.variable(upper="inf") for k in names}
        rhs = (i + 2) * den + 1
        for j, delta in enumerate((0, -1, 1)):
            ref = design.model(variables, [design.row(coeffs, f"-{rhs}/{den}")], coeffs)
            cand = design.model(variables, [design.row(coeffs, f"-{rhs+delta}/{den}")], coeffs)
            yield dict(record_id=f"simplex:{i}:{j}", ancestor_id=f"simplex:{i}",
                       condition="supplied", label=str(delta == 0).lower(),
                       stratum=("valid", "missing", "extra")[j], reference_ir=ref, candidate_ir=cand,
                       supplied_mapping=design.mapping({k: {k: 1} for k in names}, True))


def load(root, panel):
    if panel == "lp_supplied":
        return list(lp_cases())
    return json.loads((root / "integrated" / panel / "inputs.json").read_text())


def jobs(root, panel):
    sample = {i["record_id"] for i in json.loads((root / "baseline_llm/equiva_llm/inputs.json").read_text())}
    for group in PANELS[panel]:
        for row in load(root, group):
            if panel == "sample" and row["record_id"] not in sample:
                continue
            if panel == "affine" and row["record_id"] in sample:
                continue
            if panel == "order" and row["label"] != "true":
                continue
            if panel == "auxiliary" and row["condition"] != "without_tags":
                continue
            arms = {
                "syntax": ("raw", "brackets"), "eligibility": ("explicit", "inferred"),
                "lp": ("original", "integrated"), "sample": ("bounds", "index"),
                "affine": ("bounds", "index"), "order": ("bounds_order", "index_order"),
                "bench": ("bounds", "index"), "auxiliary": ("bounds", "index"),
                "ablation": ("bounds", "direct_only", "no_projection", "no_lattice", "index"),
            }[panel]
            if int(sha256(row["record_id"].encode()).hexdigest(), 16) % 2:
                arms = arms[::-1]
            for arm in arms:
                yield panel, group, arm, row


def init():
    global installed
    z3.set_param("parallel.enable", False)
    z3.set_param("smt.threads", 1)
    installed = recent_baselines.check_orsmt()


def execute(job):
    panel, group, arm, record = job
    config = study.settings(V8_ROOT)
    config["alignment"] = dict(infer_bounds=True, direct_only=arm == "direct_only")
    if panel == "eligibility":
        r, c = (ir_from_dict(record[k]) for k in ("reference_ir", "candidate_ir"))
        r, c, status = prepare(r, c, min(24, SECONDS[group]/4), arm == "inferred")
        gate = status
        if status in ("inferred", "explicit"):
            opts = structure.atoms(r, structure.remove_auxiliaries(c, config, 3), config)
            gate = ("no_expressions" if not opts else "cap" if sum(map(len, opts.values())) > 1600
                    else "eligible")
        return dict(record_id=record["record_id"], condition=record["condition"], label=record["label"],
                    group=group, method=arm, bounds=status, gate=gate)
    if arm == "brackets":
        record = dict(record, **{k: normalize(record[k]) for k in ("reference_ir", "candidate_ir")})
    trace = {}
    actual = {"raw": "orsmt_affine", "brackets": "orsmt_affine", "index": "index_affine",
              "index_order": "index_order", "bounds_order": "struct_order",
              "integrated": "integrated", "original": "original"}.get(arm, "struct_affine")
    with ExitStack() as stack:
        stack.enter_context(patch.object(recent_baselines, "check_orsmt", return_value=installed))
        stack.enter_context(patch.object(structure, "proposals", partial(structure.proposals, trace=trace)))
        if arm == "no_projection":
            stack.enter_context(patch.object(structure, "remove_auxiliaries", lambda m, cfg, seconds: m))
        if arm == "no_lattice":
            stack.enter_context(patch.object(structure, "int_rows", lambda rows, ir: rows))
        out = task(group, actual, record, config, unified=True)
    out.update(group=group, method=arm, trace=trace, proposal_count=len(out.pop("maps")))
    if not out.get("proof") and "failed" in out.get("reason", "").lower():
        raise RuntimeError(out)
    if panel == "lp" and out["verdict"] != "unknown":
        if (out["verdict"] == "certified") != (record["label"] == "true"):
            raise ValueError("Simplex verdict mismatch")
    return out


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("panels", nargs="+", choices=list(PANELS))
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    config = dict(workers=args.workers, python=platform.python_version(),
                  packages={k: version(k) for k in ("highspy", "pyscipopt", "z3-solver")},
                  source={str(f): sha256(f.read_bytes()).hexdigest() for root in ("tools","src")
                          for f in sorted(Path(root).rglob("*.py"))},
                  inputs={str(f.relative_to(args.data)): sha256(f.read_bytes()).hexdigest()
                          for f in sorted(args.data.glob("*/*/inputs.json"))},
                  baseline=recent_baselines.check_orsmt(), study=study.settings(V8_ROOT))
    freeze = args.destination / "config.json"
    payload = json.dumps(config, sort_keys=True, indent=2)
    if freeze.exists() and freeze.read_text() != payload:
        raise ValueError("New configuration needs a separate destination")
    freeze.write_text(payload)
    for panel in args.panels:
        start = perf_counter()
        tasks = list(jobs(args.data, panel))
        path = args.destination / (panel + ".jsonl")
        existing = {}
        if path.exists():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                existing[r["index"]] = r
        print(panel, len(tasks), "resume", len(existing), flush=True)
        with path.open("a") as f, ProcessPoolExecutor(args.workers, initializer=init) as pool:
            futures = {pool.submit(execute, job): i for i, job in enumerate(tasks) if i not in existing}
            for future in as_completed(futures):
                i = futures[future]
                r = dict(index=i, **future.result())
                f.write(json.dumps(r, separators=(",", ":"))+"\n")
                f.flush()
                existing[i] = r
                if len(existing) % 100 == 0:
                    print(panel, len(existing), round(perf_counter()-start), flush=True)
        if set(existing) != set(range(len(tasks))):
            raise ValueError("Panel incomplete")
        print("done", panel, Counter((r["method"],r.get("verdict",r.get("gate"))) for r in existing.values()),flush=True)


if __name__ == "__main__":
    main()
