#!/usr/bin/env python3
"""Apply the historical development claim gate to frozen paired predictions.

Input JSON::

    {"records": [{
      "record_id": "...", "base_problem_id": "...",
      "gold_equivalent": true,
      "predictions": {"equiceval": {"verdict": "certified"},
                      "ra": {"verdict": "disproved"}}
    }]}

The script never tunes a threshold.  It only scores already frozen outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from scipy.stats import binomtest

from src.benchmark.analysis import multiple_comparison_correction, paired_difference_ci
from src.equiceval.metrics import decision_metrics, zero_error_upper_bound


def analyze(payload, method="equiceval", primary_baseline="ra", bootstraps=10000, seed=42):
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("input must contain a non-empty records list")
    labels = []
    clusters = []
    methods = set()
    for row in records:
        if type(row.get("gold_equivalent")) is not bool:
            raise ValueError("every record needs boolean gold_equivalent")
        if not row.get("base_problem_id"):
            raise ValueError("every record needs base_problem_id")
        if not isinstance(row.get("predictions"), dict):
            raise ValueError("every record needs predictions")
        labels.append(row["gold_equivalent"])
        clusters.append(str(row["base_problem_id"]))
        methods.update(row["predictions"])
    if method not in methods or primary_baseline not in methods:
        raise ValueError("target method and primary baseline must be present on every record")

    allowed = {"certified", "within_tolerance", "disproved", "unresolved", "unsupported", "within_scope"}
    verdicts = {}
    for name in sorted(methods):
        values = []
        for row in records:
            prediction = row["predictions"].get(name)
            if not isinstance(prediction, dict) or prediction.get("verdict") not in allowed:
                raise ValueError(f"missing or invalid verdict for method {name!r}")
            values.append(prediction["verdict"])
        verdicts[name] = values

    summaries = {name: decision_metrics(labels, values) for name, values in verdicts.items()}

    def correct_vector(name):
        values = verdicts[name]
        return [
            float((label and verdict == "certified") or
                  ((not label) and verdict == "disproved"))
            for label, verdict in zip(labels, values)
        ]

    comparisons = {}
    raw_pvalues = []
    names = []
    target_vector = correct_vector(method)
    for name in sorted(methods - {method}):
        other = correct_vector(name)
        ci = paired_difference_ci(
            target_vector, other, clusters,
            num_bootstraps=bootstraps, seed=seed,
        )
        discordant_target = sum(a > b for a, b in zip(target_vector, other))
        discordant_other = sum(b > a for a, b in zip(target_vector, other))
        discordant = discordant_target + discordant_other
        pvalue = (
            float(binomtest(discordant_target, discordant, 0.5).pvalue)
            if discordant else 1.0
        )
        comparisons[name] = {
            "paired_correct_decision_difference": ci,
            "mcnemar_exact_p_unadjusted": pvalue,
            "discordant_target_better": discordant_target,
            "discordant_baseline_better": discordant_other,
        }
        names.append(name)
        raw_pvalues.append(pvalue)
    adjusted = multiple_comparison_correction(raw_pvalues, method="holm")
    for name, value in zip(names, adjusted):
        comparisons[name]["mcnemar_exact_p_holm"] = value

    target = summaries[method]
    fpr_zero = target["false_alarm_rate"]["numerator"] == 0
    far_zero = target["false_acceptance_rate"]["numerator"] == 0
    primary_ci = comparisons[primary_baseline]["paired_correct_decision_difference"]
    coverage_superior = (
        primary_ci["ci_lower"] is not None and primary_ci["ci_lower"] > 0
    )
    independent_clusters = len(set(clusters))
    return {
        "protocol": "development-claim-gate-v1",
        "target_method": method,
        "primary_baseline": primary_baseline,
        "n_records": len(records),
        "n_independent_base_problems": independent_clusters,
        "zero_error_one_sided_95_upper_bound_by_base": zero_error_upper_bound(
            independent_clusters
        ),
        "methods": summaries,
        "paired_comparisons": comparisons,
        "claim_gate": {
            "observed_fpr_zero": fpr_zero,
            "observed_far_zero": far_zero,
            "primary_correct_coverage_ci_lower_above_zero": coverage_superior,
            "outperformance_claim_allowed": fpr_zero and far_zero and coverage_superior,
            "failure_policy": "report_bounded_tradeoff_without_retuning_holdout",
        },
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", default="equiceval")
    parser.add_argument("--primary-baseline", default="ra")
    parser.add_argument("--bootstraps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    report = analyze(
        payload, args.method, args.primary_baseline, args.bootstraps, args.seed
    )
    text = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
