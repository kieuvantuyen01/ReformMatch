#!/usr/bin/env python3
"""Prepare, check and run the separate ReformMatch ICISN revision."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import os
import sys
import tarfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

from tools import fresh_v5_confirmation as v5, fresh_v6_data as data, fresh_v6_run as runner
from tools import fresh_v6_reference_review as review
from src.experiment.fresh import collection, workflow
from src.experiment.fresh.analysis import classification, label_for, paired_bootstrap
from src.experiment.fresh.costs import close_bounds

PREVIOUS = ROOT / "output/fresh_equiceval_v5_references_r2"
PREVIOUS_RUN = ROOT / "output/fresh_equiceval_v5_confirmation_r2"
STUDY = ROOT / "output/fresh_equiceval_v6"
FREEZE_FILES = ("selection.json", "reference_packets.json", "natural_tasks.json", "reference_reviewer1.json",
                "reference_reviewer2.json", "reference_adjudication.json", "reviewer_roster.json", "pricing.json")
V5_BUNDLE_SHA256 = "41db57fdd8d2ad171ca064b6ce118f97386b1de9d21d6749f37177b48c10d9d0"


def frozen_source():
    if workflow.source_hash() != v5.SOURCE:
        raise ValueError("The inherited v5 evaluator differs from the archived version")
    return {"v5": v5.SOURCE, "v6": runner.source_files()}


def read_frozen(study):
    manifest = v5.read(study / "freeze.json")
    if manifest["source"] != frozen_source() or manifest["protocol"] != runner.settings(study):
        raise ValueError("Frozen method or protocol changed")
    if any(v5.sha(study / name) != value for name, value in manifest["files"].items()):
        raise ValueError("Frozen references, reviews or pricing changed")
    if (study / "confirmation/invalidated.json").exists():
        raise ValueError("Evidence contradiction suspended this study")
    return manifest


def freeze(study, previous):
    if (study / "freeze.json").exists():
        return read_frozen(study)
    data.validate_references(study)
    dev = v5.read(study / "diagnostic/summary.json")
    if dev["source"] != frozen_source() or not dev["passed"]:
        raise ValueError("Current version needs a validated diagnostic run")
    v5.verify_runtime(previous)
    baseline_versions = v5.verify_baselines()
    config = runner.settings(study)
    collection.validate_pricing(study, config)
    published = v5.read(PREVIOUS_RUN / "completion_report.json")
    budget = published["preflight"]["checks"]["budget"]["details"]
    if not budget["reconciled"] or float(budget["cost_upper_usd"]) + config["budget_usd"]["total"] > 100:
        raise ValueError("Reconciled v5 and v6 bounds must fit the shared USD 100 cap")
    manifest = {"version": "reformmatch-v6", "scope": "all", "source": frozen_source(), "protocol": config,
                "files": {n: v5.sha(study / n) for n in (*FREEZE_FILES, "reference_replacements.json",
                                                        "reference_review_intake.json") if (study / n).exists()},
                "baseline_versions": baseline_versions,
                "v5_budget_upper_usd": budget["cost_upper_usd"], "development_sha256": v5.sha(study / "diagnostic/summary.json"),
                "design": {"primary": "nonempty_positive_discovery_v6_vs_v5", "minimum_effect": 0.05,
                           "confidence": 0.95, "repeats": 10000, "minimum_positive_bases": 2,
                           "external_controls": ["sover_shared_v6", "equivamap_shared_v6"],
                           "external_adjustment": "Bonferroni", "confirmation_attempts": 1}}
    v5.write(study / "freeze.json", manifest)
    return manifest


def collect(study):
    read_frozen(study)
    budgeted = collection.budgeted_client
    with ExitStack() as stack:
        stack.enter_context(patch.object(collection, "require_freeze", read_frozen))
        stack.enter_context(patch.object(collection, "budgeted_client",
            lambda path, phase, **kwargs: budgeted(path, phase, settings=runner.settings(path), **kwargs)))
        if v5.read(study / "selection.json").get("review_mode") == data.AGENT_MODE:
            stack.enter_context(patch.object(collection, "check_reference_reviews", data.validate_references))
        info = collection.collect_natural(study)
    tasks = v5.read(study / "natural_tasks.json")["records"]
    records = []
    for task in tasks:
        raw = v5.read(study / "natural_raw" / (task["record_id"].replace(":", "_") + ".json"))
        records.append(dict(task, candidate_ir=raw["candidate_ir"], collection_status=raw["status"]))
    hashes = {str(p.relative_to(study)): v5.sha(p) for p in sorted((study / "natural_raw").glob("*.json"))}
    result = {"records": records, "raw_files": hashes}
    path = study / "natural.json"
    if path.exists() and v5.read(path) != result:
        raise ValueError("Natural outputs have already been collected")
    v5.write(path, result)
    return info


def validate_labels(study):
    if v5.read(study / "selection.json").get("review_mode") != data.AGENT_MODE:
        return collection.validate_annotations(study)
    review.check_agent_labels(study)
    # The inherited validator allows a human override of an inconclusive oracle for v5.
    protocol = dict(collection.protocol(), version="reformmatch-v6-agent-labels")
    with patch.object(collection, "protocol", return_value=protocol):
        result = collection.validate_annotations(study)
    return {**result, "review_mode": data.AGENT_MODE}


def diagnosis(study, previous, archive):
    output = study / "diagnostic"
    if v5.sha(archive) != V5_BUNDLE_SHA256:
        raise ValueError("Frozen v5 evidence archive differs")
    with tarfile.open(archive) as stream:
        path = "output/fresh_equiceval_v5_references_r2/natural.json"
        import json
        records = collection.attach_gold(json.load(stream.extractfile(path))["records"], previous, required=True)
    mode = {"source": frozen_source(), "inputs": v5.digest(records), "archive_sha256": V5_BUNDLE_SHA256}
    create_or_check(output / "manifest.json", mode)
    if (output / "invalidated.json").exists():
        raise ValueError("An evidence contradiction suspended this diagnostic version")
    measured = runner.run_rows(records, output, study, diagnostic=True)["decisions"]
    metrics = score_supplied(records, measured)
    full = metrics[runner.FULL]
    old = metrics[runner.OLD]
    passed = full["tp"] > old["tp"] and full["fp"] == full["fn_decided"] == 0 and full["tn"] >= old["tn"]
    report = {**mode, "role": "diagnostic_only", "passed": passed, "metrics": metrics}
    v5.write(output / "summary.json", report)
    return report


def score_supplied(records, decisions):
    expected = {(r["record_id"], m) for r in records for m in (*runner.ARMS, runner.CONTROL)}
    lookup = {(d["record_id"], d["method"]): d for d in decisions if d["task"] == "supplied"}
    if set(lookup) != expected or len(lookup) != sum(d["task"] == "supplied" for d in decisions):
        raise ValueError("Supplied-map results are missing, foreign or duplicated")
    labels = [label_for(r, "supplied") for r in records]
    return {m: classification(labels, [lookup[r["record_id"], m]["verdict"] for r in records])
            for m in (*runner.ARMS, runner.CONTROL)}


def create_or_check(path, payload):
    if path.exists():
        if v5.read(path) != payload:
            raise ValueError("Existing immutable manifest differs: " + str(path))
    else:
        v5.write(path, payload)


def analyze(records, raw, design):
    decisions = raw["decisions"]
    supplied = score_supplied(records, decisions)
    expected = (*runner.ARMS, runner.HYBRID, *runner.SOLVERS,
                *(f"{name}_shared_{arm}" for name in runner.COMPARATORS for arm in ("v5", "v6")))
    discoveries = [d for d in decisions if d["task"] == "discovery"]
    keys = {(d["record_id"], d["method"]) for d in discoveries}
    if keys != {(r["record_id"], m) for r in records for m in expected} or len(keys) != len(discoveries):
        raise ValueError("Incomplete or duplicate discovery results")
    empty_checks = {r["record_id"]: r for r in raw["emptiness"]}
    nonempty = [r for r in records if label_for(r, "discovery") is True and
                all(empty_checks.get(r["record_id"], {}).get("independent", {}).get("value", {}).get(side) is True
                    for side in ("reference_nonempty", "candidate_nonempty"))]
    labelled_bases = len({r["ancestor_id"] for r in nonempty})
    contrasts = {}
    if labelled_bases >= design["minimum_positive_bases"]:
        controls = [runner.OLD, *design["external_controls"]]
        for control in controls:
            confidence = design["confidence"] if control == runner.OLD else 1 - (1 - design["confidence"]) / len(design["external_controls"])
            contrasts[control] = paired_bootstrap(nonempty, discoveries, full=runner.FULL, control=control, cohorts=("natural",),
                                                  repeats=design["repeats"], seed=data.SEED, confidence=confidence,
                                                  minimum_effect=design["minimum_effect"])
    def coverage(method, cases):
        from collections import defaultdict
        from statistics import mean
        ids = {r["record_id"]: r["ancestor_id"] for r in cases}
        group = defaultdict(list)
        for d in discoveries:
            if d["method"] == method and d["record_id"] in ids:
                group[ids[d["record_id"]]].append(d["verdict"] == "certified")
        return {"certified": sum(map(sum, group.values())), "pairs": len(ids), "bases": len(group),
                "coverage": mean(mean(v) for v in group.values()) if group else None}
    region_by_id = {r["record_id"]: r for r in raw["regions"]}
    labels = [{"true": True, "false": False}.get(r["gold"]["profile"]["feasible_projected"]) for r in records]
    solver_verdict = {"true": "certified", "false": "disproved"}
    region = {
        "orsmt": classification(labels, [solver_verdict.get(region_by_id.get(r["record_id"], {}).get("orsmt", {}).get("value", {}).get("outcome"), "unknown")
                                         for r in records]),
        "reformmatch_v6": classification(labels, [solver_verdict.get(region_by_id.get(r["record_id"], {}).get("reformmatch", {}).get("outcome"), "unknown")
                                                 for r in records]),
    }
    if any(m["fp"] or m["fn_decided"] for m in supplied.values()):
        raise ValueError("Exact supplied decisions contradict the independent labels")
    exact = [d for d in decisions if d["evidence_type"] == "exact" and d["verdict"] in {"certified", "disproved"}]
    from collections import Counter
    from statistics import median
    latency = {}
    for m in expected:
        timestamps = [d["first_certificate_seconds"] for d in discoveries if d["method"] == m and d["verdict"] == "certified"
                      and d["first_certificate_seconds"] is not None]
        latency[m] = {"certificates": len(timestamps), "median_seconds": median(timestamps) if timestamps else None}
    reference_sizes = {name: [r for r in nonempty if lo <= len(r["reference_ir"]["variables"]) <= hi]
                       for name, lo, hi in (("5–16", 5, 16), ("17–64", 17, 64), ("65–128", 65, 128))}
    scored = [m for m in expected if m not in runner.SOLVERS]
    return {"records": len(records), "positive_nonempty_pairs": len(nonempty), "positive_nonempty_bases": labelled_bases,
            "discovery": {m: coverage(m, nonempty) for m in scored}, "contrasts": contrasts,
            "discovery_by_reference_size": {size: {m: coverage(m, cases) for m in scored}
                                            for size, cases in reference_sizes.items()},
            "clear_improvement": contrasts.get(runner.OLD, {}).get("clear_improvement") is True,
            "supplied": supplied, "projected_feasibility": region, "exact_decisions": len(exact),
            "time_to_first_certificate": latency, "native_outcomes": {
                m: dict(Counter(d["verdict"] for d in discoveries if d["method"] == m)) for m in runner.SOLVERS},
            "emptiness": dict(Counter(x["emptiness"]["verdict"] if x["emptiness"] else "unknown" for x in raw["emptiness"])),
            "generation_outcomes": dict(Counter(r.get("collection_status") for r in records)),
            "undecided_reasons": {m: dict(Counter(d["reason"] for d in discoveries if d["method"] == m and d["verdict"] == "unknown"))
                                  for m in expected}}


def evaluate(study, previous):
    frozen = read_frozen(study)
    v5.verify_runtime(previous)
    if v5.verify_baselines() != frozen["baseline_versions"]:
        raise ValueError("Pinned baselines differ from freeze")
    path = study / "natural.json"
    body = v5.read(path)
    if any(v5.sha(study / rel) != digest for rel, digest in body["raw_files"].items()):
        raise ValueError("Raw collected outputs changed")
    records = collection.attach_gold(body["records"], study, required=True)
    ids = [r["record_id"] for r in records]
    tasks = v5.read(study / "natural_tasks.json")["records"]
    if len(ids) != 48 or len(set(ids)) != 48 or ids != [r["record_id"] for r in tasks]:
        raise ValueError("Natural cohort differs from the locked 48 tasks")
    output = study / "confirmation"
    create_or_check(output / "manifest.json", {"freeze": v5.sha(study / "freeze.json"), "natural": v5.sha(path),
                                               "gold": v5.sha(study / "natural_gold.json"), "ids": ids})
    summary_path = output / "summary.json"
    if summary_path.exists():
        cached = v5.read(summary_path)
        if cached["results_sha256"] != v5.sha(output / "decisions.json"):
            raise ValueError("Completed decisions changed")
        return cached
    raw = runner.run_rows(records, output, study)
    v5.write(output / "decisions.json", raw)
    try:
        summary = analyze(records, raw, frozen["design"])
    except ValueError as exc:
        v5.write(output / "invalidated.json", {"reason": str(exc)})
        raise
    close_bounds(study)
    bounds = collection.budget_status(study)
    if not bounds["reconciled"] or float(bounds.get("cost_upper_usd", 0)) > 20:
        raise ValueError("LLM charges or unsettled reservations exceed the v6 cap")
    summary.update(cost=bounds, results_sha256=v5.sha(output / "decisions.json"))
    v5.write(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--source", type=Path, default=ROOT / "external/Bench4Opt")
    parser.add_argument("--archive", type=Path, default=PREVIOUS_RUN.with_name(PREVIOUS_RUN.name + "_bundle.tar.gz"))
    parser.add_argument("--reference", help="Ancestor ID when replacing a rejected reference")
    parser.add_argument("--review-stage", type=Path, help="Staged one-round review directory")
    parser.add_argument("--returns", type=Path, help="Completed follow-up sheets and supervisor decisions")
    parser.add_argument("--agent-reviews", action="store_true", help="Read agent returns and reuse archived human votes")
    parser.add_argument("--revised-study", type=Path, help="New output directory for the assembled study")
    parser.add_argument("--large-max", type=int, choices=(64, 128), help="Upper variable limit, explicit when assembling")
    review_commands = {"screen-review", "review-status", "assemble-review"}
    parser.add_argument("command", choices=("prepare", "replace-reference", "diagnose", "freeze", "collect", "labels", "evaluate", "status",
                                            *sorted(review_commands)))
    args = parser.parse_args()
    study, previous = args.study.resolve(), args.previous.resolve()
    v5.bind_protocol()
    if study == previous or study.is_relative_to(previous) or study == ROOT or previous.is_relative_to(study):
        parser.exit(2, "V6 requires a directory separate from frozen v5")
    try:
        with ExitStack() as stack:
            if args.command not in {"prepare", "status", "review-status"}:
                stack.enter_context(v5.coordinator_lock(study))
            if args.command in review_commands:
                stage = (args.review_stage or study / "reference_update_20261130").resolve()
                folder = "agent_returns" if args.agent_reviews else "returned"
                returns = (args.returns or stage / review.PACKET_DIR / folder).resolve()
                if args.command == "screen-review":
                    result = review.screen(study, stage, previous, args.source.resolve())
                else:
                    target = None
                    if args.command == "assemble-review":
                        if args.large_max is None or args.revised_study is None:
                            raise ValueError("Assembling requires --large-max and --revised-study")
                        target = args.revised_study.resolve()
                        if any(target == p or target.is_relative_to(p) or p.is_relative_to(target) for p in (study, previous)):
                            raise ValueError("Assemble in a new directory separate from the original studies")
                    result = review.intake(study, stage, previous, args.source.resolve(), returns, args.large_max or 128,
                                           target, agent_reviews=args.agent_reviews)
            elif args.command == "prepare":
                result = data.prepare(previous, args.source.resolve(), study)
            elif args.command == "replace-reference":
                result = data.replace_reference(study, args.reference)
            elif args.command == "diagnose":
                result = diagnosis(study, previous, args.archive.resolve())
            elif args.command == "freeze":
                result = freeze(study, previous)
            elif args.command == "collect":
                result = collect(study)
            elif args.command == "labels":
                read_frozen(study)
                if (study / "confirmation/manifest.json").exists():
                    raise ValueError("Annotation files are locked after evaluation begins")
                result = validate_labels(study)
            elif args.command == "evaluate":
                result = evaluate(study, previous)
            else:
                result = {key: (study / rel).is_file() for key, rel in {
                    "reference_packet": "reference_packets.json", "diagnostic": "diagnostic/summary.json",
                    "frozen": "freeze.json", "collected": "natural.json", "labelled": "natural_gold.json",
                    "complete": "confirmation/summary.json", "suspended": "confirmation/invalidated.json",
                }.items()}
                try:
                    data.validate_references(study)
                    result["reference_review_complete"] = True
                except (ValueError, KeyError, FileNotFoundError):
                    result["reference_review_complete"] = False
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
