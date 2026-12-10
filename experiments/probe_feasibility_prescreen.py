#!/usr/bin/env python3
"""Probe a one-sided infeasibility prescreen (experiment branch only).

Rationale
---------
The contract is ``feasible_set_and_objective_affine``.  If exactly one of the
two models has an empty feasible set, the sets differ and the pair is faulty
regardless of any variable mapping.  A *sound* way to establish emptiness is
to prove that the **LP relaxation** is infeasible: relaxing integrality only
enlarges the feasible set, so an empty relaxation implies an empty integer
set.  For linear programs this is the Farkas alternative (Schrijver, *Theory of
Linear and Integer Programming*, 1986, §7).

The probe does not change the engine.  It reports, for every pair, the
feasibility status of both models, the LP relaxation status of the infeasible
side, and the verdict the rule would produce, so the recall/FPR effect can be
audited before any implementation decision.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.experiment.adapters.common import load_pairs
from src.utils.solver_wrapper import UnifiedSolver


def _solve(ir, *, relax: bool, time_limit: float):
    if relax:
        ir = replace(
            ir,
            variables={
                name: replace(variable, var_type="continuous")
                for name, variable in ir.variables.items()
            },
        )
    merged = ir.merge_bounds_into_constraints()
    specs = {
        name: (variable.var_type, variable.lower_bound, variable.upper_bound)
        for name, variable in merged.variables.items()
    }
    constraints = [
        (row.coeffs, row.sense, -row.constant) for row in merged.constraints
    ]
    started = time.perf_counter()
    result = UnifiedSolver.solve(
        var_specs=specs,
        objective_coeffs={},
        objective_sense="minimize",
        constraints_list=constraints,
        time_limit=time_limit,
    )
    return result.status, round(time.perf_counter() - started, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Refusing to overwrite existing probe report: {args.output}")

    pairs = load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    if args.limit:
        pairs = pairs[: args.limit]

    records = []
    for pair in pairs:
        reference = ir_from_dict(pair.reference_ir)
        candidate = ir_from_dict(pair.candidate_ir)
        ref_status, ref_time = _solve(reference, relax=False, time_limit=args.seconds)
        cand_status, cand_time = _solve(candidate, relax=False, time_limit=args.seconds)
        record = {
            "pair_id": pair.pair_id,
            "family": pair.family,
            "label": pair.label,
            "reference_status": ref_status,
            "candidate_status": cand_status,
            "elapsed_seconds": round(ref_time + cand_time, 4),
            "verdict": "unresolved",
        }
        infeasible_side = None
        if ref_status == "Infeasible" and cand_status == "Optimal":
            infeasible_side = "reference"
        elif cand_status == "Infeasible" and ref_status == "Optimal":
            infeasible_side = "candidate"
        if infeasible_side:
            target = reference if infeasible_side == "reference" else candidate
            relaxed_status, relaxed_time = _solve(
                target, relax=True, time_limit=args.seconds
            )
            record.update({
                "infeasible_side": infeasible_side,
                "lp_relaxation_status": relaxed_status,
                "verdict": (
                    "disproved"
                    if relaxed_status == "Infeasible"
                    else "unresolved"
                ),
            })
            record["elapsed_seconds"] = round(
                record["elapsed_seconds"] + relaxed_time, 4
            )
        elif ref_status == cand_status == "Infeasible":
            record["infeasible_side"] = "both"
        records.append(record)

    verdicts = Counter(record["verdict"] for record in records)
    flipped = [record for record in records if record["verdict"] == "disproved"]
    wrong = [record for record in flipped if record["label"] is True]
    correct = [record for record in flipped if record["label"] is False]
    report = {
        "schema_version": "equiceval-feasibility-prescreen-probe-v1",
        "config": {
            "pairs": str(args.pairs),
            "n_pairs": len(pairs),
            "seconds_per_solve": args.seconds,
        },
        "verdicts": dict(verdicts),
        "flipped_to_disproved": len(flipped),
        "flipped_correct": len(correct),
        "flipped_false_alarms": len(wrong),
        "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in records), 2),
        "by_family": dict(Counter(
            (record["family"], record["verdict"]) for record in records
        ).most_common()),
        "records": records,
    }
    # Counter keys are tuples; serialise them readably.
    report["by_family"] = {
        f"{family}|{verdict}": count
        for (family, verdict), count in Counter(
            (record["family"], record["verdict"]) for record in records
        ).items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: report[key] for key in (
        "verdicts", "flipped_to_disproved", "flipped_correct",
        "flipped_false_alarms", "elapsed_seconds",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
