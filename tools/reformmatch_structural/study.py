"""Prepare, certify and analyze the approved structure-based confirmation."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from decimal import Decimal
import json
import os
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import z3

from src.experiment.fresh import collection, independent, verification, workflow
from tools import reformmatch_structure
from tools.reformmatch_next import campaign, run, study
from . import data

ROOT = study.ROOT
DEFAULT = ROOT / "output/fresh_equiceval_v8"
V7 = study.DEFAULT_STUDY
NAME = "reformmatch_structural"
V7_NAME = run.FULL
METHODS = (run.OLD, V7_NAME, NAME)
LOCKED = ("development/controlled.json", "development/summary.json", "test/controlled.json", "pricing.json")
BUDGET = {"total": 10, "pilot": 1, "main": 8, "reserve": 1}
DESIGN = {**run.DESIGN, "primary": "controlled_structure_mapping_discovery", "methods": list(METHODS + run.EXTERNALS)}
previous_settings, previous_source, previous_operations, previous_worker = (
    study.settings, campaign.source, run.operations, run.worker,
)


def settings(root):
    return {**previous_settings(root), "budget_usd": BUDGET.copy()}


def source():
    files = {*Path(__file__).parent.glob("*.py"), ROOT / "tools/reformmatch_structure.py"}
    return {"v7": previous_source(), "features": {p.name: study.v5.sha(p) for p in sorted(files)}}


def prepare(root, split, workers):
    target = root / split / "controlled.json"
    if target.is_file():
        return study.v5.read(target)["summary"]
    cohort, rejected = data.make(split, workers)
    study.v5.write(target.with_name("oracle_rejections.json"), rejected)
    required = data.SIZE[split] * 6
    info = cohort["summary"]
    if rejected or info["pairs"] != required * 2 or info["bases"] != required or set(info["families"].values()) != {data.SIZE[split]}:
        raise ValueError(f"Oracle or study size check failed: {len(rejected)} rejected rows")
    used = set()
    for path in (V7 / "development/controlled.json", V7 / "test/controlled.json",
                 campaign.v6.PREVIOUS / "test.json", campaign.v6.PREVIOUS / "development.json",
                 root / "development/controlled.json"):
        if path == target or not path.exists():
            continue
        for row in study.v5.read(path)["records"]:
            if row["cohort"] == "controlled":
                used.add(row.get("source_base_id") or independent.model_identity(row["reference_ir"]))
    current = {row["source_base_id"] for row in cohort["records"]}
    if used & current:
        raise ValueError("References overlap an earlier cohort")
    campaign.v6.create_or_check(target, cohort)
    return info


def read_frozen(root):
    freeze = study.v5.read(root / "freeze.json")
    if ((root / "confirmation/invalidated.json").exists() or freeze.get("version") != NAME
            or freeze["source"] != source() or freeze["protocol"] != settings(root) or freeze["design"] != DESIGN
            or set(freeze["files"]) != set(LOCKED)):
        raise ValueError("Frozen source or design changed")
    if any(study.v5.sha(root / path) != digest for path, digest in freeze["files"].items()):
        raise ValueError("Frozen data changed")
    return freeze


def ensure_vm(root):
    freeze = read_frozen(root)
    study.v5.verify_runtime(campaign.v6.PREVIOUS)
    if study.v5.verify_baselines() != freeze["baseline_versions"]:
        raise ValueError("A baseline changed since freeze")
    return freeze


def freeze(root):
    if (root / "freeze.json").exists():
        return ensure_vm(root)
    development = study.v5.read(root / "development/summary.json")
    if not development["passed"] or development["source"] != source():
        raise ValueError("Development verification is incomplete")
    controlled = study.v5.read(root / "test/controlled.json")
    if controlled["summary"]["bases"] != 120 or len(controlled["records"]) != 240:
        raise ValueError("The new held-out study must contain 120 pairs of paired variants")
    v7_frozen = study.v5.read(V7 / "freeze.json")
    v7_spent = study.v5.read(V7 / "confirmation/summary.json")["cost"]
    total = Decimal(v7_frozen["previous_cost_upper_usd"]) + Decimal(v7_spent["cost_upper_usd"])
    if not v7_spent["reconciled"] or total + BUDGET["total"] > 100:
        raise ValueError("Previous spending has not been reconciled")
    if not (root / "pricing.json").is_file():
        copyfile(V7 / "pricing.json", root / "pricing.json")
    config = settings(root)
    collection.validate_pricing(root, config)
    study.v5.verify_runtime(campaign.v6.PREVIOUS)
    baselines = study.v5.verify_baselines()
    payload = {"version": NAME, "scope": "controlled", "source": source(), "design": DESIGN, "protocol": config,
               "baseline_versions": baselines, "files": {name: study.v5.sha(root / name) for name in LOCKED},
               "cumulative_prior_cost_upper_usd": str(total)}
    campaign.v6.create_or_check(root / "freeze.json", payload)
    return payload


def operations(row, method, task, seconds, config, root, streams):
    if method in {NAME, V7_NAME}:
        operation = "structural_core" if method == NAME else "v7_core"
        args = {"record": row, "task": task, "budget_seconds": seconds, "config": config, "study": root}
        if method == V7_NAME:
            args["indexed"] = True
        return operation, args
    return previous_operations(row, method, task, seconds, config, root, streams)


def worker(conn, operation, args):
    if operation != "structural_core":
        previous_worker(conn, operation, args)
        return
    if os.name == "posix":
        os.setsid()
    try:
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)
        conn.send("ready")
        conn.send({"value": reformmatch_structure.evaluate(**args)})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def bounded(operation, args, seconds, memory_mb=4096):
    with patch.object(workflow, "child", worker):
        response = workflow.bounded(operation, args, seconds, memory_mb)
    error = response.get("error")
    if error and error not in {"worker_wall_clock_limit", "worker_cpu_limit", "worker_memory_limit"}:
        raise RuntimeError(f"{operation}: {error}")
    return response


@contextmanager
def registered_runner():
    with ExitStack() as stack:
        overrides = [
            (campaign, "source", source), (campaign, "ensure_vm", ensure_vm), (study, "settings", settings),
            (run, "FULL", NAME), (run, "V6", V7_NAME), (run, "SUPPLIED", (run.previous.CONTROL, *METHODS)),
            (run, "LOCAL_DISCOVERY", METHODS), (run, "DISCOVERY", METHODS + run.EXTERNALS),
            (run, "DESIGN", DESIGN), (run, "bounded", bounded), (run, "operations", operations),
        ]
        for module, symbol, replacement in overrides:
            stack.enter_context(patch.object(module, symbol, replacement))
        yield


def measure(root, cohort, shard):
    with registered_runner():
        return campaign.measure(root, cohort, shard, 3)


def merge(root, cohort):
    with registered_runner():
        return campaign.merge(root, cohort)


def finalize(root):
    payload = read_frozen(root)
    result = merge(root, "controlled")
    assert result["decisions"] == 1560
    cost = run.cost_totals(root, BUDGET)
    records = {r["record_id"]: r for r in campaign.test_records(root, "controlled")}
    decisions = study.v5.read(root / "confirmation/controlled/decisions.json")
    exact = [(records[r["record_id"]], r) for r in decisions if r["evidence_type"] == "exact"
             and r["verdict"] in ("certified", "disproved")]
    with patch.object(verification, "replay_proof", run.verifier.replay):
        replay = study.v5.replay_all(exact)
    infrastructure = []
    for path in (root / "confirmation/controlled").glob("part-*/proposals/*.json"):
        if path.name.endswith((".dispatch.json", ".partial.json")):
            continue
        row = study.v5.read(path)
        reason = row.get("error") or row.get("telemetry", {}).get("reason") or ""
        if any(token in reason for token in ("Authentication failed", "AccessDenied", "LLM budget cap reached", "ExpiredToken")):
            infrastructure.append({"record_id": row["record_id"], "proposer": row["proposer"], "reason": reason})
    report = {"controlled": result, "cost": cost, "replay": replay, "infrastructure": infrastructure,
              "criterion_met": result["criterion_met"] and not infrastructure,
              "freeze_sha256":study.v5.sha(root / "freeze.json"),
              "total_research_bedrock_upper_usd": str(Decimal(payload["cumulative_prior_cost_upper_usd"])
                                                     + Decimal(cost["cost_upper_usd"]))}
    campaign.v6.create_or_check(root / "confirmation/summary.json", report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "status", "measure", "merge", "freeze", "finalize"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--cohort", choices=("development", "controlled"), default="development")
    parser.add_argument("--shard", choices=range(3), type=int, default=0)
    parser.add_argument("--workers", choices=range(1, 9), type=int, default=6)
    args = parser.parse_args()
    root = args.study.resolve()
    if any(root == other or root.is_relative_to(other) or other.is_relative_to(root)
           for other in (V7, campaign.v6.PREVIOUS, study.PREVIOUS, campaign.v6.STUDY)):
        parser.error("Use a separate new study")
    study.v5.bind_protocol()
    root.mkdir(parents=True, exist_ok=True)
    operations = {
        "prepare": lambda: prepare(root, "development" if args.cohort == "development" else "test", args.workers),
        "status": lambda: campaign.status(root),
        "measure": lambda: measure(root, args.cohort, args.shard),
        "merge": lambda: merge(root, args.cohort),
        "freeze": lambda: freeze(root),
        "finalize": lambda: finalize(root),
    }
    try:
        if args.command in {"measure", "status"}:
            result = operations[args.command]()
        else:
            with study.v5.coordinator_lock(root):
                result = operations[args.command]()
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
