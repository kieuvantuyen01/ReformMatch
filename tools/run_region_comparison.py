"""Compare the supplied-map region verifier variants in fresh bounded workers."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from src.experiment.fresh.collection import attach_gold
from src.experiment.fresh.recent_baselines import check_orsmt
from tools.fresh_v6_verifier import REGION_VARIANTS
from tools.reformmatch_structural import study
from tools.run_vm_phase2a import (
    ROOT, V7_GOLD_SHA256, V7_ROOT, V8_ROOT, file_sha256, run_bounded, stamp, write_json,
)

SECONDS = 30


def evaluate(arm, record, config):
    started = perf_counter()
    inputs = {"reference": record["reference_ir"], "candidate": record["candidate_ir"],
              "mapping": record["supplied_mapping"]}
    row = {"record_id": record["record_id"], "ancestor_id": record["ancestor_id"],
           "arm": arm, "outcome": "unknown"}
    if arm == "orsmt":
        reply = run_bounded("orsmt_supplied_region", inputs, SECONDS)
        evidence = reply.get("value") or {}
        row.update(outcome=evidence.get("outcome", "unknown"), reason=reply.get("error") or evidence.get("reason"),
                   evidence=evidence)
    else:
        reply = run_bounded("v6_region", dict(inputs, seconds=SECONDS, config=config, variant=arm), SECONDS)
        proof = reply.get("value") or {}
        row.update(reason=reply.get("error") or "unresolved", proof=proof)
        outcome = proof.get("profile", {}).get("feasible_projected", "unknown")
        if outcome in {"true", "false"}:
            row["verifier_seconds"] = perf_counter() - started
            checked = run_bounded("region_audit", {"record": record, "proof": proof}, 65)
            audit = checked.get("value") or {}
            row.update(replay=audit.get("replay"), oracle_agreement=audit.get("agreement"),
                       reason=checked.get("error") or "oracle_unresolved")
            if audit.get("replay") is False or audit.get("agreement") is False:
                raise ValueError(f"Region proof failed audit: {arm} {record['record_id']} {audit}")
            if audit.get("replay") is True and audit.get("agreement") is True:
                row.update(outcome=outcome, reason="checked_region")
    row["wall_seconds"] = perf_counter() - started
    row.setdefault("verifier_seconds", row["wall_seconds"])
    return row


def bench4opt():
    raw, gold = (V7_ROOT / name for name in ("natural.json", "natural_gold.json"))
    if file_sha256(gold) != V7_GOLD_SHA256:
        raise ValueError("Bench4Opt labels differ from the Phase 2A archive")
    records = attach_gold(json.loads(raw.read_text())["records"], V7_ROOT, required=True)
    labels = {r["record_id"]: r["gold"]["profile"]["feasible_projected"] for r in records}
    return records, labels, (raw, gold)


def controlled():
    path = V8_ROOT / "test/controlled.json"
    records = json.loads(path.read_text())["records"]
    labels = {r["record_id"]: r["gold"]["oracle"]["profile"]["feasible_projected"] for r in records}
    return records, labels, (path,)


def summarize(rows, labels, arms):
    outcomes = {}
    for arm in arms:
        selected = [r for r in rows if r["arm"] == arm]
        observed = {r["record_id"]: r["outcome"] for r in selected}
        if observed.keys() != labels.keys() or len(selected) != len(labels):
            raise ValueError(f"Incomplete or duplicate rows for {arm}")
        counts = Counter((expected, observed[key]) for key, expected in labels.items())
        original = {r["record_id"]: r["outcome"] for r in rows if r["arm"] == "original"}
        outcomes[arm] = {
            "faults_refuted": counts["false", "false"], "valid_confirmed": counts["true", "true"],
            "wrong": counts["true", "false"] + counts["false", "true"],
            "unknown": counts["true", "unknown"] + counts["false", "unknown"],
            "gained_vs_original": [key for key in observed if original[key] == "unknown" and observed[key] == labels[key]],
            "lost_vs_original": [key for key in observed if original[key] == labels[key] and observed[key] != labels[key]],
            "median_worker_wall_seconds": median(r["verifier_seconds"] for r in selected),
            "median_including_audit_seconds": median(r["wall_seconds"] for r in selected),
            "proof_kinds": dict(Counter(r.get("proof", {}).get("kind", "none") for r in selected if r["outcome"] != "unknown")),
        }
    return outcomes


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("bench4opt", "controlled"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--selection", action="store_true",
                        help="Compare the candidate with the original worker before the rerun freeze")
    args = parser.parse_args()
    started = stamp()
    records, labels, paths = bench4opt() if args.cohort == "bench4opt" else controlled()
    if set(labels.values()) != {"true", "false"} or len(labels) != len(records):
        raise ValueError("Expected two exact region labels and unique record IDs")
    upstream = check_orsmt() if args.cohort == "bench4opt" else None
    arms = [*REGION_VARIANTS, "orsmt"] if upstream else list(REGION_VARIANTS)
    if args.selection:
        arms = ["original", "exact_rational"] + (["orsmt"] if upstream else [])
    config = study.settings(V8_ROOT)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate, arm, {k: r[k] for k in (
            "record_id", "ancestor_id", "reference_ir", "candidate_ir", "supplied_mapping")}, config)
                 for r in records for arm in arms]
        for index, future in enumerate(as_completed(tasks), 1):
            rows.append(future.result())
            if index % 24 == 0 or index == len(tasks):
                print(f"{stamp()} {args.cohort}: {index}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: (r["record_id"], r["arm"]))
    summary = summarize(rows, labels, arms)
    result_path = args.destination / "decisions.json"
    write_json(result_path, rows)
    sources = [Path(__file__), ROOT / "tools/run_vm_phase2a.py", ROOT / "tools/fresh_v6_verifier.py",
               ROOT / "src/experiment/fresh/exact.py", V8_ROOT / ("input_freeze.json" if args.selection else "freeze.json"), *paths]
    write_json(args.destination / "summary.json", {
        "cohort": args.cohort, "started_utc": started, "completed_utc": stamp(), "host": platform.node(),
        "platform": platform.platform(), "python": platform.python_version(), "workers": args.workers,
        "packages": {p: version(p) for p in ("highspy", "z3-solver", "pyscipopt")},
        "verifier_budget_seconds": SECONDS, "oracle_budget_seconds": 65, "memory_mib": 4096,
        "input_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in sources},
        "decisions_sha256": file_sha256(result_path), "orsmt": upstream,
        "records": len(records), "base_problems": len({r["ancestor_id"] for r in records}),
        "label_counts": dict(Counter(labels.values())), "arms": summary,
    })
    for arm, counts in summary.items():
        print(arm, {k: counts[k] for k in ("faults_refuted", "valid_confirmed", "wrong", "unknown")}, flush=True)


if __name__ == "__main__":
    main()
