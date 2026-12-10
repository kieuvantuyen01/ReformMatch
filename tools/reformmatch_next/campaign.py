"""Run and verify the approved ReformMatch v7 protocol."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

from src.experiment.fresh import collection
from tools import fresh_v6 as v6, fresh_v6_data as v6_data, fresh_v6_reference_review as review
from . import run, study, verifier

v5 = v6.v5
METHOD = "reformmatch-v7"
LOCKED = (
    "development/controlled.json", "development/summary.json", "test/controlled.json",
    "reference_packets.json", "reference_reviewer1.json", "reference_reviewer2.json",
    "reference_adjudication.json", "reference_intake.json", "reviewer_roster.json", "natural_tasks.json", "pricing.json",
)


def source():
    return {"inherited": v6.frozen_source(),
            "next": {p.name: v5.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}


def status(root):
    outputs = {}
    for panel, group in (("development", root / "development/runs"),
                         ("controlled", root / "confirmation/controlled"),
                         ("natural", root / "confirmation/natural")):
        shards = sorted(group.glob("part-*"))
        outputs[panel] = {"checkpoints": sum(len(list((p / "decisions").glob("*.json"))) for p in shards),
                          "finished_shards": sum((p / "complete.json").exists() for p in shards)}
    return {"cohorts": outputs, "frozen": (root / "freeze.json").is_file(),
            "labels_ready": (root / "natural_gold.json").is_file(), "complete": (root / "confirmation/summary.json").is_file(),
            "invalidated": (root / "confirmation/invalidated.json").is_file()}


def development_records(root):
    return v5.read(root / "development/controlled.json")["records"]


def test_records(root, cohort):
    if cohort == "controlled":
        return v5.read(root / "test/controlled.json")["records"]
    body = v5.read(root / "natural.json")
    if any(v5.sha(root / name) != expected for name, expected in body["raw_files"].items()):
        raise ValueError("Candidate raw inputs changed")
    records = collection.attach_gold(body["records"], root, required=True)
    ids = [r["record_id"] for r in v5.read(root / "natural_tasks.json")["records"]]
    if len(ids) != 48 or len(set(ids)) != 48 or ids != [r["record_id"] for r in records]:
        raise ValueError("Natural candidates differ from the 48 locked tasks")
    return records


def measure(root, cohort, shard, shards):
    offline = cohort == "development"
    if not offline:
        ensure_vm(root)
        if shards != 3:
            raise ValueError("This confirmation uses exactly three shards")
    config = study.settings(root)
    directory = root / "development/runs" if offline else root / "confirmation" / cohort
    records = development_records(root) if offline else test_records(root, cohort)
    picked = run.records_in_shard(records, shard, shards)
    out = directory / f"part-{shard}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"source": source(), "cohort": cohort, "shards": shards, "shard": shard,
                "records": v5.digest(picked), "offline": offline}
    v6.create_or_check(out / "manifest.json", manifest)
    with v5.coordinator_lock(out):
        entries = run.run(picked, out, root, config, offline=offline)
        run.validate_rows(picked, entries, offline=offline)
        entries.sort(key=lambda row: (row["record_id"], row["method"], row["task"]))
        result = {"decisions": len(entries), "results_sha256": v5.digest(entries), "manifest_sha256": v5.sha(out / "manifest.json")}
        v6.create_or_check(out / "complete.json", result)
    return result


def merge(root, cohort):
    offline = cohort == "development"
    records = development_records(root) if offline else test_records(root, cohort)
    directory = root / "development/runs" if offline else root / "confirmation" / cohort
    parts = sorted(directory.glob("part-*"))
    if not parts:
        raise ValueError("No completed evaluations")
    entries = []
    for part in parts:
        signed = v5.read(part / "complete.json")
        manifest = v5.read(part / "manifest.json")
        summary = sorted((v5.read(path) for path in (part / "decisions").glob("*.json")),
                         key=lambda row: (row["record_id"], row["method"], row["task"]))
        expected = run.records_in_shard(records, manifest["shard"], manifest["shards"])
        if (manifest["source"] != source() or manifest["records"] != v5.digest(expected)
                or v5.sha(part / "manifest.json") != signed["manifest_sha256"]
                or len(summary) != signed["decisions"] or v5.digest(summary) != signed["results_sha256"]):
            raise ValueError("Shard manifest, input or record count changed")
        run.validate_rows(expected, summary, offline=offline)
        entries.extend(summary)
    entries.sort(key=lambda row: (row["record_id"], row["method"], row["task"]))
    report = run.analyze(records, entries, offline=offline)
    if offline:
        coverage = report["coverage"]
        report["passed"] = (coverage[run.FULL]["certified"] >= coverage[run.V6]["certified"]
                            and report["supplied"][run.FULL]["tn"] >= report["supplied"][run.V6]["tn"]
                            and report["positive_bases"] == 24)
    report["source"] = source()
    report["results_sha256"] = v5.digest(entries)
    destination = root / "development" if offline else directory
    v6.create_or_check(destination / "decisions.json", entries)
    v6.create_or_check(destination / "summary.json", report)
    return report


def validate_references(root):
    intake = v5.read(root / "reference_intake.json")
    if any(v5.sha(root / path) != expected for path, expected in intake["sources"].items()):
        raise ValueError("The signed reference scores changed")
    if len(v5.read(root / "reference_packets.json")) != 24 or intake["outputs"] != 48:
        raise ValueError("Missing references or outputs")
    study.select_references(root)
    return intake


def freeze(root):
    path = root / "freeze.json"
    if path.exists():
        return read_frozen(root)
    validate_references(root)
    dev = v5.read(root / "development/summary.json")
    if dev["source"] != source() or not dev["passed"]:
        raise ValueError("The current implementation has not passed the development panel")
    test = v5.read(root / "test/controlled.json")
    if test["summary"]["bases"] != 120 or test["summary"]["total"] != 240:
        raise ValueError("The registered test size is 120 × two variants")
    old_ids = {row["ancestor_id"] for row in development_records(root)}
    if old_ids & {r["ancestor_id"] for r in test["records"]}:
        raise ValueError("Controlled development and test ancestor overlap")
    v5.verify_runtime(v6.PREVIOUS)
    baselines = v5.verify_baselines()
    config = study.settings(root)
    if not (root / "pricing.json").exists():
        copyfile(study.PREVIOUS / "pricing.json", root / "pricing.json")
    collection.validate_pricing(root, config)
    v6_summary = v5.read(study.PREVIOUS / "confirmation/summary.json")
    from decimal import Decimal
    spent = Decimal(v5.read(study.PREVIOUS / "freeze.json")["v5_budget_upper_usd"]) + Decimal(v6_summary["cost"]["cost_upper_usd"])
    if not v6_summary["cost"]["reconciled"] or spent + study.BUDGET["total"] > 100:
        raise ValueError("Reconcile the earlier costs before locking a new study")
    manifest = {"version": METHOD, "scope": "all", "source": source(), "protocol": config,
                "design": run.DESIGN, "baseline_versions": baselines,
                "files": {name: v5.sha(root / name) for name in LOCKED}, "previous_cost_upper_usd": str(spent)}
    v6.create_or_check(path, manifest)
    return manifest


def read_frozen(root):
    locked = v5.read(root / "freeze.json")
    if ((root / "confirmation/invalidated.json").exists() or locked["version"] != METHOD
            or locked["source"] != source() or locked["protocol"] != study.settings(root) or locked["design"] != run.DESIGN):
        raise ValueError("The registered study changed or was suspended")
    if set(locked["files"]) != set(LOCKED) or any(v5.sha(root / name) != value for name, value in locked["files"].items()):
        raise ValueError("Frozen inputs changed")
    return locked


def ensure_vm(root):
    locked = read_frozen(root)
    v5.verify_runtime(v6.PREVIOUS)
    if v5.verify_baselines() != locked["baseline_versions"]:
        raise ValueError("A baseline changed since registration")
    return locked


def collect(root):
    frozen = ensure_vm(root)
    factory = collection.budgeted_client
    with ExitStack() as stack:
        stack.enter_context(patch.object(collection, "require_freeze", read_frozen))
        stack.enter_context(patch.object(collection, "check_reference_reviews", validate_references))
        stack.enter_context(patch.object(collection, "budgeted_client",
            lambda path, phase, **kwargs: factory(path, phase, settings=frozen["protocol"], **kwargs)))
        report = collection.collect_natural(root)
    entries = []
    tasks = v5.read(root / "natural_tasks.json")["records"]
    for row in tasks:
        raw = v5.read(root / "natural_raw" / (row["record_id"].replace(":", "_") + ".json"))
        entries.append(dict(row, candidate_ir=raw["candidate_ir"], collection_status=raw["status"]))
    raws = {str(p.relative_to(root)): v5.sha(p) for p in sorted((root / "natural_raw").glob("*.json"))}
    v6.create_or_check(root / "natural.json", {"records": entries, "raw_files": raws})
    return {"outputs": len(entries), "outcomes": dict(Counter(r["collection_status"] for r in entries)),
            "annotation": report}


def labels(root):
    read_frozen(root)
    if (root / "confirmation/natural").exists():
        raise ValueError("Natural cohort labels were sealed at dispatch")
    review.check_agent_labels(root)
    config = dict(collection.protocol(), version="reformmatch-v7-agent-labels")
    with patch.object(collection, "protocol", return_value=config):
        return collection.validate_annotations(root)


def finalize(root):
    read_frozen(root)
    reports = {cohort: merge(root, cohort) for cohort in ("controlled", "natural")}
    cost = run.cost_totals(root, study.BUDGET)
    from src.experiment.fresh import verification
    exact = []
    for cohort in reports:
        lookup = {r["record_id"]: r for r in test_records(root, cohort)}
        decisions = v5.read(root / "confirmation" / cohort / "decisions.json")
        exact.extend((lookup[row["record_id"]], row) for row in decisions if row["evidence_type"] == "exact"
                     and row["verdict"] in {"certified", "disproved"})
    with patch.object(verification, "replay_proof", verifier.replay):
        replay = v5.replay_all(exact)
    report = {"results": reports, "cost": cost, "replay": replay,
              "criterion_met": reports["controlled"]["criterion_met"], "freeze_sha256": v5.sha(root / "freeze.json")}
    v6.create_or_check(root / "confirmation/summary.json", report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "measure", "merge", "freeze", "collect", "labels", "finalize"))
    parser.add_argument("--study", type=Path, default=study.DEFAULT_STUDY)
    parser.add_argument("--cohort", choices=("controlled", "development", "natural"), default="development")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Shard index must be less than shard count")
    root = args.study.resolve()
    historical = (v6.PREVIOUS, study.PREVIOUS, v6.STUDY)
    if any(root == p or root.is_relative_to(p) or p.is_relative_to(root) for p in historical):
        parser.error("Use a new study outside the previous freezes")
    v5.bind_protocol()
    functions = {"status": lambda: status(root), "measure": lambda: measure(root, args.cohort, args.shard, args.shards),
                 "merge": lambda: merge(root, args.cohort), "freeze": lambda: freeze(root),
                 "collect": lambda: collect(root), "labels": lambda: labels(root), "finalize": lambda: finalize(root)}
    try:
        if args.command in {"status", "measure"}:
            report = functions[args.command]()
        else:
            with v5.coordinator_lock(root):
                report = functions[args.command]()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    print(v5.json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
