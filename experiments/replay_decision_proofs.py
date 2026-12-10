#!/usr/bin/env python3
"""Replay every exact decision in a run, in a separate offline process."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.replay import replay_decision
from src.experiment.adapters.common import load_pairs


def main():
    # Enforce the replay boundary, rather than only reporting zero calls.
    from src.utils.solver_wrapper import QueryBudget, UnifiedSolver
    def forbidden(*args, **kwargs):
        raise AssertionError("Independent replay must not call any solver")
    QueryBudget.solve = forbidden
    UnifiedSolver.solve = forbidden
    UnifiedSolver.solve_pulp_model = forbidden
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Separate replay report; defaults to RUN/replay.json")
    parser.add_argument("--partition-count", type=int, default=1, help="Replay partitions; these do not change inference")
    parser.add_argument("--partition-index", type=int, default=0)
    args = parser.parse_args()
    if args.partition_count < 1 or not 0 <= args.partition_index < args.partition_count:
        parser.error("Invalid replay partition")
    pairs = {p.pair_id: p for p in load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)}
    manifest = json.loads((args.run / "manifest.json").read_text())
    from hashlib import sha256
    if sha256(args.pairs.read_bytes()).hexdigest() != manifest["lock"]["pairs_sha256"]:
        raise SystemExit("Dataset SHA-256 does not match run")
    from experiments.verified_proof_cache import file_digest
    from experiments.run_verified_development import source_digest
    from experiments.evaluate_hybrid_mapping import _git_state
    reports = {}
    for method in manifest["lock"]["variants"]:
        decision_path=args.run / f"{method}.decisions.jsonl"
        proof_path=args.run / f"{method}.proofs.jsonl"
        hashes={"decisions_sha256":file_digest(decision_path),"proofs_sha256":file_digest(proof_path)}
        decisions = [json.loads(s) for s in (args.run / f"{method}.decisions.jsonl").read_text().splitlines()]
        ids=[d["pair_id"] for d in decisions]
        if len(set(ids))!=len(ids) or not set(ids)<=set(pairs):
            raise SystemExit("Duplicate or unknown journal record IDs")
        exact = {d["pair_id"]: d for i, d in enumerate(decisions)
                 if i % args.partition_count == args.partition_index
                 and d["diagnostics"]["verdict"] in {"certified", "disproved"}}
        checked = {}
        failures = []
        with (args.run / f"{method}.proofs.jsonl").open() as stream:
            for line in stream:
                proof = json.loads(line)
                pair_id = proof.get("pair_id")
                decision = exact.get(pair_id)
                # Orphan proof from a crash before journal flush is not a decision.
                if decision is None:
                    continue
                if decision["diagnostics"].get("proof_sha256") != proof.get("proof_sha256"):
                    continue
                if pair_id in checked:
                    failures.append({"pair_id": pair_id, "reason": "duplicate_proof"})
                    continue
                if (proof.get("decision_scope") == "declared_mapping_grammar"
                        and proof.get("mapping_config") != manifest["lock"]["config"]):
                    passed, reason = False, "mapping_config_mismatch"
                else:
                    passed, reason = replay_decision(pairs[pair_id], proof)
                if proof["verdict"] != decision["diagnostics"]["verdict"]:
                    passed, reason = False, "verdict_mismatch"
                checked[pair_id] = passed
                if not passed:
                    failures.append({"pair_id": pair_id, "reason": reason})
        missing = sorted(set(exact) - set(checked))
        if hashes != {"decisions_sha256":file_digest(decision_path),"proofs_sha256":file_digest(proof_path)}:
            failures.append({"reason":"journal_changed_during_replay"})
        reports[method] = {
            **hashes,
            "exact_decisions": len(exact), "checked": len(checked),
            "passed": sum(checked.values()), "failed": len(failures),
            "missing_proof_ids": missing, "failures": failures,
            "checked_pair_ids": sorted(checked),
            "replay_rate": sum(checked.values()) / len(exact) if exact else None,
            "all_passed": bool(exact) and not failures and not missing,
            "solver_calls": 0, "llm_calls": 0,
        }
    report = {"schema_version": "equiceval-independent-replay-v1", "methods": reports,
              "all_passed": bool(reports) and all(r["all_passed"] for r in reports.values()),
              "pairs_sha256":file_digest(args.pairs), "checker_git":_git_state(),
              "checker_all_source_sha256":source_digest(),
              "checker_process_id": __import__('os').getpid(),
              "replay_partition": {"count": args.partition_count, "index": args.partition_index},
              "checker_source_sha256": sha256((ROOT / "src/equiceval/replay.py").read_bytes()).hexdigest()}
    (args.output or args.run / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
