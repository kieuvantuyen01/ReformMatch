"""Compare GPT-OSS mapping proposals on the fixed EquivaFormulation sample."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from src.equiceval.replay import digest
from src.experiment.fresh import external
from src.experiment.fresh.collection import validate_pricing
from src.experiment.fresh.deadlines import PhaseTimeout
from tools.reformmatch_next import integrated
from tools.run_reformmatch_comparisons import V8_ROOT, file_sha256, read, study, write_json

SECONDS = 10
PROPOSERS = ("sover", "equivamap")


def sample_cases(inputs, selection):
    ids = set(selection["sample_ids"])
    cases = [r for r in inputs if r["record_id"] in ids]
    expected = {(name, key) for key in ids for name in ("original_names", "renamed")}
    if len(ids) != 48 or len(cases) != 96 or {(r["condition"], r["record_id"]) for r in cases} != expected:
        raise ValueError("The frozen EquivaFormulation sample is incomplete")
    for suffix in "defghi":
        for milp in (False, True):
            selected = [r for r in cases if r["condition"] == "original_names" and r["suffix"] == suffix
                        and r["is_milp"] == milp and r["label"] == "true"]
            if len(selected) != 4:
                raise ValueError(f"Unexpected sample stratum: {suffix}, {milp}")
    if len({r["ancestor_id"] for r in cases}) != 48:
        raise ValueError("The sample repeats a reference model")
    return sorted(cases, key=lambda r: (r["record_id"], r["condition"]))


def evaluate(args):
    case, proposer, config, destination, frozen = args
    key = digest([case["record_id"], case["condition"], proposer])
    checkpoint = destination / "cases" / f"{key}.json"
    if checkpoint.exists():
        row = read(checkpoint)
        if row["freeze_sha256"] != frozen:
            raise ValueError(f"Checkpoint belongs to a different experiment: {checkpoint}")
        return row

    requests, proposals = [], []
    checker = integrated.Verifier()
    shared = external._shared

    class TimedCalls(external.Calls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.identity["evaluation"] = [frozen, key]

        def complete(self, *args, **kwargs):
            started = perf_counter()
            event = {"status": "completed"}
            try:
                return super().complete(*args, **kwargs)
            except PhaseTimeout:
                event["status"] = "deadline"
                raise
            except Exception as exc:
                event["status"] = "error"
                event["error_type"] = type(exc).__name__
                if "budget cap reached" in str(exc):
                    event["error_type"] = "BudgetCap"
                error = getattr(exc, "response", {}).get("Error", {}).get("Code")
                if error:
                    event["provider_code"] = error
                raise
            finally:
                event["adapter_seconds"] = perf_counter() - started
                requests.append(event)

    def capture(record, raw, calls, decision, settings):
        mapping = external.normalize_external_mapping(raw, record)
        if calls.elapsed < SECONDS:
            proposals.append({"mapping": mapping, "arrival_seconds": calls.elapsed})
        return shared(record, raw, calls, decision, settings)

    # Each naming condition has a different cache namespace. Repeated prompts
    # within a run retain their recorded arrival times and request accounting.
    baseline_record = {**case, "record_id": case["record_id"] + ":" + case["condition"]}
    with (patch.object(external, "Calls", TimedCalls), patch.object(external, "_shared", capture),
          patch.object(external, "verify", checker.verify), patch.object(external, "replay_proof", integrated.replay)):
        decision = external.evaluate(baseline_record, f"{proposer}_proposals_p1", study=destination,
                                     settings=config, seconds=SECONDS)
    row = {**decision, "record_id": case["record_id"], "condition": case["condition"], "proposer": proposer,
           "freeze_sha256": frozen, "input_sha256": digest([case["reference_ir"], case["candidate_ir"], None]),
           "adapter_events": requests, "normalized_proposals": proposals}
    write_json(checkpoint, row)
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--pricing", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, help="Diagnostic fixture only")
    args = parser.parse_args()
    cases = sample_cases(read(args.inputs), read(args.selection))[:args.limit]
    config = study.settings(V8_ROOT)
    config["resources"]["llm_comparison_seconds"] = SECONDS
    # These allocations are validated by the shared protocol but only used by Hybrid.
    config["hybrid"].update(core_seconds=3, llm_max_seconds=4, verification_reserved_seconds=3)
    args.destination.mkdir(parents=True, exist_ok=True)
    pricing = args.destination / "pricing.json"
    if pricing.exists() and file_sha256(pricing) != file_sha256(args.pricing):
        raise ValueError("Pricing changed after freezing the sample")
    if not pricing.exists():
        pricing.write_bytes(args.pricing.read_bytes())
    validate_pricing(args.destination, config)
    freeze = dict(seconds=SECONDS, config=config, selection_sha256=file_sha256(args.selection),
                  inputs_sha256=digest(cases), limit=args.limit, proposers=PROPOSERS,
                  pricing_sha256=file_sha256(pricing), runner_sha256=file_sha256(Path(__file__)),
                  external_sha256=file_sha256(Path(external.__file__)),
                  verifier_sha256=file_sha256(Path(integrated.__file__)))
    receipt = args.destination / "freeze.json"
    frozen = digest(freeze)
    if receipt.exists() and frozen != digest(read(receipt)):
        raise ValueError("Refusing changed inputs or software in a started experiment")
    write_json(receipt, freeze)
    write_json(args.destination / "inputs.json", cases)
    tasks = [(r, name, config, args.destination, frozen) for r in cases for name in PROPOSERS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(evaluate, tasks):
            if len(rows) == 0 and any(event.get("provider_code") in {
                    "ExpiredTokenException", "UnrecognizedClientException", "AccessDeniedException"
            } for event in row["adapter_events"]):
                raise RuntimeError("Bedrock rejected the evaluation credential")
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"EquivaFormulation LLM evaluation: {len(rows)}/{len(tasks)}", flush=True)
    path = args.destination / "decisions.json"
    write_json(path, rows)
    ledger = args.destination / "budget.json"
    entries = list(read(ledger)["requests"].values()) if ledger.exists() else []
    settled = sum((Decimal(r["actual_usd"]) for r in entries if r["status"] == "settled"), Decimal(0))
    reserved = sum((Decimal(r["reserved_usd"]) for r in entries if r["status"] != "settled"), Decimal(0))
    write_json(args.destination / "summary.json", dict(decisions_sha256=file_sha256(path), freeze_sha256=frozen,
               evaluations=len(rows), requests=len(entries), charged_usd=str(settled), unsettled_usd_upper=str(reserved)))


if __name__ == "__main__":
    main()
