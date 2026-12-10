#!/usr/bin/env python3
"""Probe whether a larger declared hypothesis cap completes the mapping search.

Experiment-only helper for branch ``exp/projection-v3``.  It runs the
deterministic Core (no LLM) on a subset of pairs and records, per pair:

* the verdict and synthesis reason;
* how many hypotheses the finite grammar generated;
* whether generation was truncated (``search_complete``);
* how many hypotheses were tested, disproved, pruned by a learned
  counterexample, or left ``unresolved`` (including solver timeouts).

The last number matters for soundness: ``mapping_synthesis`` only turns
refuted hypotheses into a ``disproved`` verdict when ``search_complete`` is
true, and a hypothesis that was never decided is *not* soundly pruned.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.evaluator import EquiCEvalEvaluator
from src.equiceval.mapping_config import MappingConfig
from src.experiment.adapters.common import load_pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument(
        "--mapping-config", type=Path,
        default=REPO_ROOT / "configs" / "mapping_graph_cegis_v2.json",
    )
    parser.add_argument("--max-hypotheses", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--family", action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Refusing to overwrite existing probe report: {args.output}")

    config = MappingConfig.load(args.mapping_config)
    pairs = load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    if args.family:
        wanted = set(args.family)
        pairs = [pair for pair in pairs if pair.family in wanted]
    if args.limit:
        pairs = pairs[: args.limit]

    kwargs = {
        "solver_time_limit": config.solver_timeout_seconds,
        "use_certificates": True,
        "stop_on_witness": False,
        "mapping_mode": "graph_cegis",
        **config.evaluator_kwargs(),
        "mapping_mode": "graph_cegis",
    }
    if args.max_hypotheses is not None:
        kwargs["mapping_max_hypotheses"] = args.max_hypotheses

    records = []
    for index, pair in enumerate(pairs, start=1):
        reference = ir_from_dict(pair.reference_ir)
        candidate = ir_from_dict(pair.candidate_ir)
        started = time.monotonic()
        result = EquiCEvalEvaluator(
            contract=pair.contract, **kwargs
        ).evaluate(
            reference, candidate,
            provided_substitutions=pair.provided_substitutions or None,
        )
        elapsed = time.monotonic() - started
        diagnostic = result.to_diagnostic_vector()
        synthesis = diagnostic.get("mapping_synthesis") or {}
        trace = synthesis.get("trace") or []
        statuses = Counter(str(item.get("status")) for item in trace)
        records.append({
            "pair_id": pair.pair_id,
            "family": pair.family,
            "label": pair.label,
            "verdict": diagnostic.get("verdict"),
            "reason": synthesis.get("reason"),
            "hypotheses_generated": synthesis.get("hypotheses_generated"),
            "search_complete": synthesis.get("search_complete"),
            "hypotheses_tested": synthesis.get("hypotheses_tested"),
            "tested_status_counts": dict(statuses),
            "undecided_hypotheses": (
                statuses.get("unresolved", 0) + statuses.get("invalid", 0)
            ),
            "budget": (diagnostic.get("budget") or {}),
            "elapsed_seconds": round(elapsed, 3),
        })
        print(
            f"[probe] {index}/{len(pairs)} {pair.pair_id} {diagnostic.get('verdict')} "
            f"generated={synthesis.get('hypotheses_generated')} "
            f"complete={synthesis.get('search_complete')} "
            f"tested={len(trace)} undecided={records[-1]['undecided_hypotheses']} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    summary = Counter(record["verdict"] for record in records)
    report = {
        "schema_version": "equiceval-mapping-search-probe-v1",
        "config": {
            "pairs": str(args.pairs),
            "mapping_config": str(args.mapping_config),
            "max_hypotheses": kwargs["mapping_max_hypotheses"],
            "solver_time_limit": kwargs["solver_time_limit"],
            "n_pairs": len(pairs),
        },
        "verdict_counts": dict(summary),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(dict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
