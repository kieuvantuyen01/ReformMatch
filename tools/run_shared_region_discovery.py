"""Compare map proposers with one fixed, native region-only verifier."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.replay import digest
from src.experiment.fresh.deadlines import PhaseTimeout, deadline
from src.experiment.fresh.recent_baselines import _mapping_from_alignment, check_orsmt, to_orsmt
from src.utils.solver_wrapper import QueryBudget
from tools import fresh_v5_supplied_orsmt, reformmatch_structure
from tools.reformmatch_structural import study
from tools.run_vm_phase2a import (
    EQUIVA_ZIP, EQUIVA_ZIP_SHA256, V8_ROOT, _anonymize_ir, build_equivaformulation_dataset, file_sha256, run_bounded,
    stamp, write_json,
)

SEARCH_SECONDS = 10
VERIFIER_SECONDS = 30
MAX_PROPOSALS = 4
SUFFIXES = "defghi"
MODES = ("published", "renamed")
ARMS = ("struct", "orsmt")


def propose(arm, reference, candidate, config):
    proposals = []
    try:
        # Leave time to return already generated maps before the hard worker limit.
        with deadline(SEARCH_SECONDS - .1):
            if arm == "orsmt":
                check_orsmt()
                from orsmt.alignment import align_variable_families
                ref, cand = to_orsmt(reference), to_orsmt(candidate)
                alignment = align_variable_families(ref, cand, semantic_mode="all_variables")
                if alignment.available:
                    try:
                        proposals.append(_mapping_from_alignment(ref, cand, alignment))
                    except ValueError:
                        return {"mappings": [], "reason": "no_complete_reference_map"}
                return {"mappings": proposals, "reason": alignment.reason}
            seen = set()
            budget = QueryBudget(SEARCH_SECONDS - .1)
            for mapping in reformmatch_structure.proposals(ir_from_dict(reference), ir_from_dict(candidate),
                                                           "G1", True, budget, MAX_PROPOSALS, config):
                key = digest(mapping)
                if key not in seen:
                    seen.add(key)
                    proposals.append(mapping)
                if len(proposals) == MAX_PROPOSALS or budget.remaining <= 0:
                    break
    except PhaseTimeout:
        return {"mappings": proposals, "reason": "proposal_time_limit"}
    return {"mappings": proposals, "reason": "proposal_search_finished"}


def check_proposals(reference, candidate, mappings):
    checks = []
    try:
        with deadline(VERIFIER_SECONDS - .1):
            for mapping in mappings:
                result = fresh_v5_supplied_orsmt.audit_pair(reference, candidate, mapping)
                checks.append(result)
                if result["outcome"] == "true":
                    return {"accepted": True, "checks": checks}
    except PhaseTimeout:
        return {"accepted": False, "checks": checks, "reason": "verification_time_limit"}
    return {"accepted": False, "checks": checks}


def evaluate(record, mode, arm, config):
    candidate = record["candidate_ir"]
    if mode == "renamed":
        renamed = _anonymize_ir(candidate, f"eq_opaque:{record['record_id']}")
        for row, original in zip(renamed["constraints"], candidate["constraints"]):
            row["name"] = original["name"]
        candidate = renamed
    problem = {"reference": record["reference_ir"], "candidate": candidate}
    reply = run_bounded("shared_region_proposals", dict(problem, arm=arm, config=config), SEARCH_SECONDS)
    proposals = reply.get("value") or {"mappings": [], "reason": reply.get("error")}
    checked = {"accepted": False, "checks": [], "reason": "no_mapping"}
    if proposals["mappings"]:
        reply = run_bounded("shared_region_check", dict(problem, mappings=proposals["mappings"]), VERIFIER_SECONDS)
        checked = reply.get("value") or {"accepted": False, "checks": [], "reason": reply.get("error")}
    return {"record_id": record["record_id"], "suffix": record["suffix"], "mode": mode, "arm": arm,
            "input_sha256": digest(problem), "proposals": proposals, "verification": checked}


def sample(records):
    selected, seen = [], set()
    for suffix in SUFFIXES:
        for milp in (False, True):
            eligible = [r for r in records if r["published_equivalent"] and r["suffix"] == suffix
                        and r["is_milp"] == milp]
            eligible.sort(key=lambda r: sha256(f"region-comparison:{r['record_id']}".encode()).hexdigest())
            group = [r for r in eligible if r["instance_id"] not in seen][:4]
            if len(group) != 4:
                raise ValueError(f"Insufficient independent bases for {suffix}, MILP={milp}")
            seen.update(r["instance_id"] for r in group)
            selected.extend(group)
    return selected


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--dataset-cache", type=Path)
    args = parser.parse_args()
    upstream = check_orsmt()
    cache = args.dataset_cache or args.destination / "equivaformulation_inputs.json"
    dataset = build_equivaformulation_dataset(cache)
    if (file_sha256(EQUIVA_ZIP) != EQUIVA_ZIP_SHA256 or dataset["funnel"]["zip_sha256"] != EQUIVA_ZIP_SHA256
            or len(dataset["records"]) != 2012):
        raise ValueError("Unexpected EquivaFormulation archive")
    records = sample(dataset["records"])
    config = study.settings(V8_ROOT)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate, r, mode, arm, config) for r in records for mode in MODES for arm in ARMS]
        for index, future in enumerate(as_completed(tasks), 1):
            rows.append(future.result())
            if index % 24 == 0 or index == len(tasks):
                print(f"{stamp()} shared region verifier: {index}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: (r["record_id"], r["mode"], r["arm"]))
    cells = {}
    for mode in MODES:
        cells[mode] = {}
        for arm in ARMS:
            accepted = [r for r in rows if r["mode"] == mode and r["arm"] == arm and r["verification"]["accepted"]]
            cells[mode][arm] = {"accepted": len(accepted), "by_suffix": dict(Counter(r["suffix"] for r in accepted))}
    output = args.destination / "decisions.json"
    write_json(output, rows)
    write_json(args.destination / "summary.json", {
        "completed_utc": stamp(), "cohort": "EquivaFormulation published positives", "sample_size": len(records),
        "sample_sha256": digest(records), "sample_ids": [r["record_id"] for r in records],
        "dataset_sha256": file_sha256(EQUIVA_ZIP), "dataset_cache_sha256": file_sha256(cache),
        "runner_sha256": file_sha256(Path(__file__)), "decisions_sha256": file_sha256(output), "orsmt": upstream,
        "proposal_budget_seconds": SEARCH_SECONDS, "max_proposals": MAX_PROPOSALS,
        "verification_budget_seconds": VERIFIER_SECONDS, "arms": cells,
    })
    print(cells, flush=True)


if __name__ == "__main__":
    main()
