#!/usr/bin/env python3
"""Fresh-study CLI. Preparation/pilot never calls an LLM; test needs a freeze."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=os.environ.get("EQUICEVAL_PROTOCOL"),
                        help="Explicit immutable study protocol; default historical v2")
    parser.add_argument("--study", type=Path, default=ROOT/"output/fresh_equiceval_v2")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("fetch-recent-baseline", help="Fetch the pinned ORSMT release; no LLM calls")
    p = commands.add_parser("fetch-independent", help="Download the pinned public Bench4Opt data; no LLM calls")
    p.add_argument("--destination", type=Path, default=ROOT/"external/Bench4Opt")
    p = commands.add_parser("fairness-audit", help="Read-only v3 analysis, written outside its frozen artifact")
    p.add_argument("--artifact", type=Path, default=ROOT/"data/results/fresh_v3_20261114")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("validate-supplement-development")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    commands.add_parser("audit-data")
    commands.add_parser("pilot")
    commands.add_parser("method-fixtures")
    commands.add_parser("ra-threshold")
    p = commands.add_parser("validate-development")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    commands.add_parser("status")
    commands.add_parser("close-cost-bounds")
    commands.add_parser("collect")
    commands.add_parser("annotations")
    commands.add_parser("validate-annotations")
    commands.add_parser("export-collected")
    p = commands.add_parser("internal-baselines")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("development", "test"), default="development")
    p = commands.add_parser("sover")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    p = commands.add_parser("freeze")
    p.add_argument("--baseline-fixture", type=Path, required=True)
    p.add_argument("--scope", choices=("all", "controlled"), default="all")
    p = commands.add_parser("pricing")
    p.add_argument("--input-rate", type=float, required=True)
    p.add_argument("--output-rate", type=float, required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--checked-date", required=True)
    p = commands.add_parser("run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=("development_identity", "development_comparison", "development", "test", "boundary", "natural", "comparison", "controlled_comparison", "sensitivity", "diagnostic"), default="development")
    p.add_argument("--task", choices=("supplied", "discovery"), default="discovery")
    p.add_argument("--methods", help="Comma-separated IDs; default all seven")
    p.add_argument("--seconds", type=int, choices=(5, 30, 120), default=30)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p = commands.add_parser("analyze")
    p.add_argument("--run", type=Path, required=True)
    p = commands.add_parser("merge-shards")
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("baseline-fixtures")
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser("equivamap")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    from src.experiment.fresh import config, workflow as w
    if args.protocol:
        config.PROTOCOL = w.PROTOCOL = args.protocol.resolve()
        from src.experiment.fresh import collection
        collection.PROTOCOL = config.PROTOCOL
    try:
        if args.command == "fetch-recent-baseline":
            from src.experiment.fresh.recent_baselines import fetch_orsmt
            result = fetch_orsmt()
        elif args.command == "fetch-independent":
            from src.experiment.fresh.independent import fetch
            result = fetch(args.destination)
            result = {k: v for k, v in result.items() if k != "files"}
        elif args.command == "fairness-audit":
            from src.experiment.fresh.fairness import audit_v3
            result = audit_v3(args.artifact, args.out)
            result = {"out": str(args.out), "role": result["role"], "subsets": result["subsets"]}
        elif args.command == "validate-supplement-development":
            from src.experiment.fresh.campaign import validate_development as v5_validate
            from src.experiment.fresh.supplement import validate_development
            if w.protocol()["version"] == "equiceval-fresh-study-v5":
                validate_development = v5_validate
            result = validate_development(args.study, args.runs)
        elif args.command == "prepare":
            result = w.prepare(args.study)
        elif args.command == "audit-data":
            result = w.audit_prepared_data(args.study)
        elif args.command == "pilot":
            result = w.run_pilot(args.study)
        elif args.command == "method-fixtures":
            result = w.validate_method_fixtures(args.study)
        elif args.command == "ra-threshold":
            from src.experiment.fresh.baselines import select_ra_threshold
            result = select_ra_threshold(args.study)
        elif args.command == "validate-development":
            result = w.validate_development_runs(args.study, args.runs)
        elif args.command == "freeze":
            result = w.freeze(args.study, args.baseline_fixture, scope=args.scope)
        elif args.command == "run":
            result = w.run(args.study, args.out, args.split, args.task,
                           args.methods.split(",") if args.methods else None,
                           args.seconds, args.limit, args.shard_count, args.shard_index)
            result = {"decisions": len(result), "out": str(args.out)}
        elif args.command == "analyze":
            result = w.analyze(args.study, args.run)
        elif args.command == "merge-shards":
            result = w.merge_shards(args.study, args.runs, args.out)
        elif args.command == "close-cost-bounds":
            from src.experiment.fresh.costs import close_bounds
            result = close_bounds(args.study)
        elif args.command == "status":
            result = w.status(args.study)
        elif args.command == "pricing":
            from math import isfinite
            from src.experiment.fresh.collection import require_mutable_pricing
            require_mutable_pricing(args.study)
            if not all(isfinite(x) and x > 0 for x in (args.input_rate, args.output_rate)):
                raise ValueError("Rates must be finite and positive")
            result = {"model": w.read(w.PROTOCOL)["llm"]["model"], "input_usd_per_million": args.input_rate,
                      "output_usd_per_million": args.output_rate, "source": args.source, "checked_date": args.checked_date}
            w.write(args.study/"pricing.json", result)
        elif args.command in {"baseline-fixtures", "equivamap", "internal-baselines", "sover"}:
            from src.experiment.fresh.baselines import fixtures, run_equivamap, run_internal, run_sover
            result = (fixtures(args.out) if args.command == "baseline-fixtures" else
                      run_equivamap(args.study, args.out, args.pilot) if args.command == "equivamap" else
                      run_internal(args.study, args.out, args.split) if args.command == "internal-baselines" else
                      run_sover(args.study, args.out, args.pilot))
        else:
            from src.experiment.fresh.collection import collect_natural, annotation_packets, validate_annotations, export_collected
            result = {"collect": collect_natural, "annotations": annotation_packets,
                      "validate-annotations": validate_annotations, "export-collected": export_collected}[args.command](args.study)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
