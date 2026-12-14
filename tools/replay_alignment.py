"""Check input binding, panel completeness and exact proofs in the alignment study."""
from argparse import ArgumentParser
from pathlib import Path
import json
from time import perf_counter_ns
from statistics import median
from unittest.mock import patch

from src.equiceval.replay import digest
from src.utils.solver_wrapper import QueryBudget
from tools import run_alignment_study as run
from tools.run_rational_lp import cases
from tools.reformmatch_next import integrated, verifier


def check(panel, data, folder):
    if panel in ("rational", "rational_isolated"):
        tasks = [(panel, "rational_supplied", arm, x) for x in cases() for arm in ("original", "integrated")]
    else:
        tasks = list(run.jobs(data, panel))
    rows = [json.loads(line) for line in (folder / (panel + ".jsonl")).read_text().splitlines()]
    if len(rows) != len(tasks):
        raise ValueError(f"Incomplete {panel}, got {len(rows)} of {len(tasks)}")
    sizes, times, seen = [], [], set()
    for pos, row in enumerate(rows):
        i = row.get("index", pos)
        _, group, arm, x = tasks[i]
        if (i in seen or any(row[k] != x[k] for k in ("record_id", "condition", "label"))
                or row.get("method", row.get("arm")) != arm or row.get("group", group) != group):
            raise ValueError((panel, i, "record mismatch"))
        seen.add(i)
        if panel == "eligibility":
            continue
        ref, cand = x["reference_ir"], x["candidate_ir"]
        if arm == "brackets":
            ref, cand = map(run.normalize, (ref, cand))
        if digest([ref, cand, x.get("supplied_mapping")]) != row["input_sha256"]:
            raise ValueError((panel, i, "model mismatch"))
        if row["verdict"] == "unknown":
            continue
        if arm.endswith("_order"):
            if row["verdict"] != "certified" or not row.get("accepted_map") or len(row["native_evidence"]) != 3 or any(
                    e["verdict"] != "CERTIFIED" for e in row["native_evidence"]):
                raise ValueError((panel, i, "order records"))
            continue
        proof = row["proof"]
        if (proof["verdict"] != row["verdict"] or
                (group.endswith("supplied") and proof["mapping"] != x["supplied_mapping"]) or
                (not group.endswith("supplied") and row["verdict"] == "disproved" and
                 proof["kind"] != "emptiness_mismatch")):
            raise ValueError((panel, i, "scope mismatch"))
        checker = verifier if arm == "original" else integrated
        start = perf_counter_ns()
        if not checker.replay(ref, cand, proof):
            raise ValueError((panel, i, "replay failed"))
        times.append((perf_counter_ns() - start) / 1e6)
        sizes.append(len(json.dumps(proof, separators=(",", ":")).encode()))
    if seen != set(range(len(tasks))):
        raise ValueError("Missing panel records")
    report = dict(rows=len(rows), proofs=len(times))
    if times:
        report.update(median_ms=median(times), median_bytes=median(sizes))
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--results", type=Path, default=Path("results/alignment"))
    p.add_argument("panels", nargs="*")
    args = p.parse_args()
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("unexpected solver query")):
        for panel in args.panels or [*run.PANELS, "rational", "rational_isolated"]:
            print(panel, json.dumps(check(panel, args.data, args.results)), flush=True)


if __name__ == "__main__":
    main()
