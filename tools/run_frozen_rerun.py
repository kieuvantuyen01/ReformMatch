"""Freeze and run the post-development replication on an isolated VM checkout."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import platform
from unittest.mock import patch

from src.experiment.fresh import verification
from src.experiment.fresh.supplement import execution_environment
from tools import fresh_v5_confirmation as v5
from tools.reformmatch_structural import study as structural
from tools.reformmatch_next import campaign, run
from src.llm import bedrock_limit
from tools.run_vm_phase2a import ROOT, V7_ROOT, V8_ROOT, EQUIVA_ZIP, EQUIVA_ZIP_SHA256, stamp

OUT = ROOT / "output"
FULL = OUT / "rerun_freeze.json"
LEDGER = OUT / "bedrock_attempts.sqlite"
DEV_ARMS = (structural.NAME, run.VERIFIER_ONLY)


def read(path):
    return json.loads(path.read_text())


def source_files():
    files = [p for directory in ("src", "tools", "experiments", "configs", "schemas", "prompts")
             for p in (ROOT / directory).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")
             and p.suffix not in (".pyc", ".log")]
    return {str(p.relative_to(ROOT)): v5.sha(p) for p in sorted(files)}


def selection_gate():
    receipts = {}
    for cohort, counts in (("bench4opt", (23, 25, 0, 0)), ("controlled", (120, 112, 0, 8))):
        directory = OUT / "selection" / cohort
        result = read(directory / "summary.json")
        decisions = directory / "decisions.json"
        if (result["decisions_sha256"] != v5.sha(decisions)
                or any(v5.sha(ROOT / k) != h for k, h in result["input_sha256"].items())):
            raise ValueError("Selection evidence or evaluated source changed")
        arms = ["exact_rational", "orsmt"] if cohort == "bench4opt" else ["exact_rational"]
        for arm in arms:
            row = result["arms"][arm]
            if tuple(row[k] for k in ("faults_refuted", "valid_confirmed", "wrong", "unknown")) != counts:
                raise ValueError(f"{cohort} selection gate failed for {arm}")
        if result["arms"]["exact_rational"]["lost_vs_original"]:
            raise ValueError("Regression on a previously decided pair")
        receipts[cohort] = v5.sha(directory / "summary.json")
    return receipts


def freeze():
    if FULL.exists():
        return verify()
    receipts = selection_gate()
    inputs = {}
    for root, names in ((V8_ROOT, ("test/controlled.json", "development/controlled.json", "pricing.json")),
                        (V7_ROOT, ("natural.json", "natural_gold.json", "natural_tasks.json", "pricing.json"))):
        old = read(root / "input_freeze.json")
        for path in names:
            actual = v5.sha(root / path)
            if path in old["files"] and old["files"][path] != actual:
                raise ValueError(f"Archived input changed: {path}")
            inputs[str((root / path).relative_to(ROOT))] = actual
        inputs[str((root / "input_freeze.json").relative_to(ROOT))] = v5.sha(root / "input_freeze.json")
    campaign.test_records(V7_ROOT, "natural")
    for filename in (*read(V7_ROOT / "natural_gold.json")["sources"], *read(V7_ROOT / "natural.json")["raw_files"]):
        inputs[str((V7_ROOT / filename).relative_to(ROOT))] = v5.sha(V7_ROOT / filename)
    if v5.sha(EQUIVA_ZIP) != EQUIVA_ZIP_SHA256:
        raise ValueError("EquivaFormulation ZIP changed")
    rates_path = OUT / "pricing_evidence.json"
    rates = read(rates_path)
    for model, (a, b) in bedrock_limit.RATES.items():
        if rates["nanodollars_per_token"].get(model) != [a, b]:
            raise ValueError("Reservation rates differ from the AWS Price List")
    inputs[str(rates_path.relative_to(ROOT))] = v5.sha(rates_path)
    pins = v5.verify_baselines()
    if pins != read(V8_ROOT / "input_freeze.json")["baseline_versions"]:
        raise ValueError("Upstream baseline pin or prompt hash changed")
    v5.verify_runtime(campaign.v6.PREVIOUS)
    for root in (V7_ROOT, V8_ROOT):
        for name in ("budget.json", "external_response_cache_v2", "mapping_cache_v2", "confirmation"):
            if (root / name).exists():
                raise ValueError(f"Fresh run requires an empty result namespace: {root / name}")
    manifest = {"version": "posthoc-region-replication", "frozen_utc": stamp(), "host": platform.node(),
                "runtime": execution_environment(), "selection": receipts, "sources": source_files(),
                "inputs": inputs, "baselines": pins, "equivaformulation_zip_sha256": EQUIVA_ZIP_SHA256,
                "bedrock_limit_usd": 50, "bedrock_region": "us-east-1"}
    campaign.v6.create_or_check(FULL, manifest)
    for root, config in ((V8_ROOT, structural.settings(V8_ROOT)), (V7_ROOT, structural.previous_settings(V7_ROOT))):
        files = {str((ROOT / k).relative_to(root)): h for k, h in inputs.items() if (ROOT / k).is_relative_to(root)}
        campaign.v6.create_or_check(root / "freeze.json", {"version": manifest["version"],
            "rerun_manifest_sha256": v5.sha(FULL), "protocol": config, "files": files, "baseline_versions": pins})
    return manifest


def verify():
    manifest = read(FULL)
    if (source_files() != manifest["sources"] or execution_environment() != manifest["runtime"]
            or v5.verify_baselines() != manifest["baselines"]
            or any(v5.sha(ROOT / p) != h for p, h in manifest["inputs"].items())):
        raise ValueError("Rerun code, runtime, baseline or frozen input changed")
    for root in (V7_ROOT, V8_ROOT):
        if read(root / "freeze.json")["rerun_manifest_sha256"] != v5.sha(FULL):
            raise ValueError("Cohort freeze receipt differs")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "measure", "merge"))
    parser.add_argument("cohort", choices=("controlled", "natural", "development", "prefix"), nargs="?")
    parser.add_argument("--shard", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    v5.bind_protocol()
    if args.command == "freeze":
        freeze()
        print(v5.sha(FULL))
        return
    verify()
    if Path(os.environ.get("REFORMMATCH_BEDROCK_LEDGER", "")).resolve() != LEDGER:
        raise ValueError("Fresh comparisons must share the run-wide Bedrock ledger")
    if args.cohort is None:
        parser.error("cohort required")
    root = V7_ROOT if args.cohort == "natural" else V8_ROOT
    cohort = "development" if args.cohort == "prefix" else args.cohort
    with ExitStack() as stack:
        if cohort != "natural":
            stack.enter_context(structural.registered_runner())
        if args.cohort == "prefix":
            root = V8_ROOT / "structure_ablation"
            stack.enter_context(patch.multiple(run, SUPPLIED=(), LOCAL_DISCOVERY=DEV_ARMS,
                                               DISCOVERY=DEV_ARMS, V6=run.VERIFIER_ONLY))
            (root / "development").mkdir(parents=True, exist_ok=True)
            data = root / "development/controlled.json"
            if not data.exists():
                try:
                    data.symlink_to(V8_ROOT / "development/controlled.json")
                except FileExistsError:
                    pass
        stack.enter_context(patch.object(campaign, "source", lambda: {"rerun_manifest_sha256": v5.sha(FULL)}))
        stack.enter_context(patch.object(campaign, "ensure_vm", lambda root: verify()))
        if args.command == "measure":
            print(campaign.measure(root, cohort, args.shard, 3))
            return
        if args.cohort == "prefix":
            rows = []
            for shard in range(3):
                part = root / "development/runs" / f"part-{shard}"
                data = sorted((read(p) for p in (part / "decisions").glob("*.json")),
                              key=lambda r: (r["record_id"], r["method"], r["task"]))
                receipt = read(part / "complete.json")
                if v5.digest(data) != receipt["results_sha256"] or v5.sha(part / "manifest.json") != receipt["manifest_sha256"]:
                    raise ValueError("A development ablation shard changed")
                rows.extend(data)
            report = run.analyze(campaign.development_records(root), rows, offline=True)
            campaign.v6.create_or_check(root / "decisions.json", rows)
            campaign.v6.create_or_check(root / "summary.json", dict(report, results_sha256=v5.digest(rows)))
            return
        report = campaign.merge(root, cohort)
        if cohort == "development":
            return
        cases = {r["record_id"]: r for r in campaign.test_records(root, cohort)}
        rows = read(root / "confirmation" / cohort / "decisions.json")
        checked = [(cases[r["record_id"]], r) for r in rows if r["evidence_type"] == "exact"
                   and r["verdict"] in ("certified", "disproved")]
        with patch.object(verification, "replay_proof", run.verifier.replay):
            replay = v5.replay_all(checked)
        cost = run.cost_totals(root, read(root / "freeze.json")["protocol"]["budget_usd"])
        campaign.v6.create_or_check(root / "confirmation/summary.json", {
            cohort: report, "cost": cost, "replay": replay, "freeze_sha256": v5.sha(root / "freeze.json")})
        print(json.dumps({"cohort": cohort, "decisions": len(rows), "replay": replay, "cost": cost}, default=str))


if __name__ == "__main__":
    main()
