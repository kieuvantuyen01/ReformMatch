"""Track C fairness comparison: EquiCEval vs Refai--Ahmed (and naive containment).

Reports the §10 primary metric set (FPR, Recall, FAR, decision/certificate
coverage exact/numerical, risk--coverage), per-family recall, cost and None-by-reason, with a paired
difference + clustered bootstrap CI on the base problem.  RA's binary rule is
thresholded: the threshold is tuned on the pilot pool and locked, then applied to
the held-out test pool; tuning is refused when ``--pool test`` is requested.

The threshold may also be tuned in-distribution on the evaluation pool itself
(``--tune`` for the in-sample optimum, ``--tune-cv K`` for a K-fold
cross-validated threshold over base problems).  In-distribution tuning uses the
evaluation labels, so it is reported as a robustness variant, never silently as
the protocol-compliant pilot lock; the applied lock's provenance is always
recorded and an obvious mismatch is refused.

Usage:
    # tune + lock on the pilot pool
    PYTHONPATH=. python -m src.experiment.track_c.compare \
        --pairs data/track_c_frozen_pilot.json --pool pilot --tune \
        --lock output/track_c_ra_lock.json --output output/track_c_pilot.json

    # apply the locked threshold to the held-out test pool
    PYTHONPATH=. python -m src.experiment.track_c.compare \
        --pairs data/track_c_frozen_test.json --pool test \
        --thresholds output/track_c_ra_lock.json --output output/track_c_test.json

    # in-distribution tuning (robustness variant): RA-only, K-fold CV
    PYTHONPATH=. python -m src.experiment.track_c.compare \
        --pairs output/track_c_test_human_labeled.json --pool all --ra-only \
        --tune-cv 5 --sensitivity --lock output/track_c_ra_lock_qwen_cv.json \
        --output output/track_c_test_threshold_cv.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.benchmark.analysis import (
    bonferroni_level,
    clustered_rate_ci,
    leave_one_family_out_metrics,
    paired_difference_ci,
)
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.mapping_config import DEFAULT_GRAPH_CEGIS_CONFIG, MappingConfig
from src.equiceval.metrics import mapping_synthesis_metrics

from src.experiment.adapters import (
    EquiCEvalAdapter,
    EquivaMapWLAdapter,
    NaiveContainmentAdapter,
    RAAdapter,
)
from src.experiment.adapters.common import (
    Decision,
    fairness_metrics,
    load_pairs,
    macro_recall,
    risk_coverage,
)


RA_RULES = ("primary", "cons-precision", "solver-only")

# Violation scores below this are floating-point noise on an exactly-equal pair
# (the metrics are ratios/RMSEs, so a perfect match reports ~1e-16 rather than
# exactly 0).  Snapping them to 0 keeps threshold tuning/decisions off the
# machine-epsilon scale, where an otherwise-equivalent pair would flip on a
# meaningless 1-ULP difference.
_NUMERICAL_FLOOR = 1e-9


def _fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, dict):
        value = value.get("value")
        if value is None:
            return "n/a"
    return f"{value:.3f}"


def _require_human_gold(raw, parser) -> None:
    """Refuse to score any labelled pair that lacks human gold provenance.

    ``finalize.py`` stamps ``gold_label_provenance`` (two independent reviewers +
    adjudication, blinded) on every human-labelled record.  Machine labels and
    bare ``label``/``is_semantically_equivalent`` fields are rejected so the
    Track C metrics can never be computed circularly.
    """
    records = raw.get("pairs") or raw.get("records") if isinstance(raw, dict) else raw
    records = records or []
    unprovenanced = []
    for record in records:
        label = record.get("is_semantically_equivalent", record.get("label"))
        if label is not None and not record.get("gold_label_provenance"):
            unprovenanced.append(record.get("record_id") or record.get("pair_id"))
    if unprovenanced:
        parser.error(
            "Track C gold labels must be human: "
            f"{len(unprovenanced)} labelled record(s) lack gold_label_provenance. "
            "Build labels via prepare -> create_output_review -> review_csv -> finalize. "
            f"First offenders: {unprovenanced[:5]}"
        )


def _git_state() -> dict:
    def run(args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {
        "commit": run(["rev-parse", "HEAD"]),
        "dirty": bool(run(["status", "--porcelain"])),
    }


def _solver_versions() -> dict:
    versions = {}
    for name in ("highspy", "pyscipopt", "pulp"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = None
    return versions


def _balanced_accuracy(labels, outcomes) -> float:
    eq = [i for i, label in enumerate(labels) if label is True]
    bad = [i for i, label in enumerate(labels) if label is False]
    fpr = sum(outcomes[i] == "faulty" for i in eq) / len(eq) if eq else 0.0
    recall = sum(outcomes[i] == "faulty" for i in bad) / len(bad) if bad else 0.0
    return 0.5 * (recall + (1.0 - fpr))


def _outcomes_for_scores(scores, tau):
    return ["faulty" if score > tau else "equivalent" for score in scores]


def tune_threshold(labels, scores):
    """Sweep tau and pick the one maximizing balanced accuracy on labelled pairs."""
    labelled = [i for i, label in enumerate(labels) if label is not None]
    if not labelled:
        return {"threshold": 0.0, "balanced_accuracy": None, "sweep": []}
    distinct = sorted({scores[i] for i in labelled})
    candidates = [distinct[0] - 1e-9, *distinct, distinct[-1] + 1e-9]
    sweep = []
    best_tau, best_ba = candidates[0], None
    for tau in candidates:
        outcomes = _outcomes_for_scores(scores, tau)
        ba = _balanced_accuracy(labels, outcomes)
        sweep.append({"threshold": tau, "balanced_accuracy": ba})
        if best_ba is None or ba > best_ba + 1e-12:
            best_tau, best_ba = tau, ba
    return {"threshold": best_tau, "balanced_accuracy": best_ba, "sweep": sweep}


def _cluster_key(pair) -> str:
    return pair.base_instance_id or pair.family or pair.pair_id


def _threshold_scores(measurements, rule) -> list:
    return [_snap(m.violation_score(rule)) if m is not None else 0.0 for m in measurements]


def _snap(value: float) -> float:
    return 0.0 if abs(value) < _NUMERICAL_FLOOR else value


def _rates(labels, outcomes) -> dict:
    eq = [i for i, label in enumerate(labels) if label is True]
    bad = [i for i, label in enumerate(labels) if label is False]

    def rate(numerator, denominator):
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": (numerator / denominator) if denominator else None,
        }

    return {
        "false_alarm_rate": rate(
            sum(outcomes[i] == "faulty" for i in eq), len(eq)
        ),
        "error_recall": rate(
            sum(outcomes[i] == "faulty" for i in bad), len(bad)
        ),
        "n_equivalent": len(eq),
        "n_faulty": len(bad),
    }


def _data_pool(pairs) -> str:
    splits = {pair.split for pair in pairs if pair.split}
    return splits.pop() if len(splits) == 1 else "all"


def _folds(pairs, k: int, seed: int) -> list:
    """Assign base-problem clusters to ``k`` folds deterministically.

    The independent unit is the base problem (tex §10.2); every output that
    shares a ``base_instance_id`` lands in the same fold, so no repeated
    measurement leaks across the train/held-out boundary.
    """
    clusters = sorted({_cluster_key(pair) for pair in pairs})
    random.Random(seed).shuffle(clusters)
    fold_of = {cluster: index % k for index, cluster in enumerate(clusters)}
    return [fold_of[_cluster_key(pair)] for pair in pairs]


def _cv_tune(pairs, measurements, rule: str, k: int, seed: int) -> dict:
    """K-fold cross-validated threshold: tune on K-1 folds, decide on the rest.

    Returns the per-fold thresholds, a consensus (median) threshold, and the
    held-out recall/FPR aggregated over every fold so the reported operating
    point never saw the labels it is scored on.
    """
    labels = [pair.label for pair in pairs]
    scores = _threshold_scores(measurements, rule)
    fold_ids = _folds(pairs, k, seed)
    fold_taus = []
    held_out = [None] * len(pairs)
    for fold in range(k):
        train = [
            i for i in range(len(pairs))
            if fold_ids[i] != fold and labels[i] is not None
        ]
        test = [i for i in range(len(pairs)) if fold_ids[i] == fold]
        tuned = tune_threshold([labels[i] for i in train], [scores[i] for i in train])
        tau = tuned["threshold"]
        fold_taus.append({
            "fold": fold,
            "threshold": tau,
            "balanced_accuracy": tuned["balanced_accuracy"],
            "n_train": len(train),
            "n_test": len(test),
        })
        for i in test:
            if labels[i] is not None:
                held_out[i] = "faulty" if scores[i] > tau else "equivalent"
    bas = [t["balanced_accuracy"] for t in fold_taus if t["balanced_accuracy"] is not None]
    return {
        "k": k,
        "folds": fold_taus,
        "consensus_threshold": statistics.median(t["threshold"] for t in fold_taus),
        "mean_balanced_accuracy": (statistics.mean(bas) if bas else None),
        "held_out": _rates(labels, held_out),
    }


def _sensitivity(pairs, measurements, rule: str, max_points: int = 101) -> dict:
    """Recall/FPR as tau sweeps the observed violation scores (descriptive only)."""
    labels = [pair.label for pair in pairs]
    scores = _threshold_scores(measurements, rule)
    distinct = sorted({scores[i] for i in range(len(pairs)) if labels[i] is not None})
    if not distinct:
        return {"points": [], "n_verified": 0}
    candidates = [distinct[0] - 1e-9, *distinct, distinct[-1] + 1e-9]
    step = max(1, len(candidates) // max_points)
    candidates = candidates[::step]
    points = []
    for tau in candidates:
        outcomes = ["faulty" if scores[i] > tau else "equivalent" for i in range(len(pairs))]
        rates = _rates(labels, outcomes)
        points.append({
            "threshold": tau,
            "fpr": rates["false_alarm_rate"]["value"],
            "recall": rates["error_recall"]["value"],
        })
    return {"points": points, "n_verified": sum(label is not None for label in labels)}


def _write_lock(path: Path, pool, pairs_path: Path, reference_source: str,
                locked_rules: dict, tuning: str) -> dict:
    calibration_hash = hashlib.sha256(pairs_path.read_bytes()).hexdigest()
    payload = {
        "schema_version": "equiceval-track-c-ra-threshold-lock-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        # ``pool`` and ``pairs_sha256`` remain as compatibility aliases for v1
        # readers.  The explicit names below prevent a calibration hash from
        # being mistaken for the hash of the later evaluation artifact.
        "pool": pool,
        "pairs_sha256": calibration_hash,
        "calibration_pool": pool,
        "calibration_pairs_path": str(pairs_path),
        "calibration_pairs_sha256": calibration_hash,
        "reference_source": reference_source,
        "tuning": tuning,
        "rules": locked_rules,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _check_lock_provenance(lock_payload, args, current_hash: str, parser) -> dict:
    """Validate calibration provenance without confusing it with evaluation.

    A pilot/development lock is expected to have a different data hash from a
    fresh holdout.  A hash mismatch is suspicious only when the caller claims
    to be reusing the *same* pool.
    """
    calibration_pool = lock_payload.get("calibration_pool", lock_payload.get("pool"))
    calibration_hash = lock_payload.get(
        "calibration_pairs_sha256", lock_payload.get("pairs_sha256")
    )
    meta = {
        "path": str(args.thresholds),
        "schema_version": lock_payload.get("schema_version"),
        "pool": calibration_pool,
        "pairs_sha256": calibration_hash,
        "calibration_pool": calibration_pool,
        "calibration_pairs_sha256": calibration_hash,
        "evaluation_pool": args.pool,
        "evaluation_pairs_sha256": current_hash,
        "reference_source": lock_payload.get("reference_source"),
        "tuning": lock_payload.get("tuning"),
        "issues": [],
    }
    lock_source = lock_payload.get("reference_source")
    if lock_source not in (None, args.reference_source):
        parser.error(
            f"Lock reference_source={lock_source!r} != "
            f"--reference-source={args.reference_source!r}; refusing to apply a "
            "threshold computed for a different correspondence"
        )
    if calibration_pool not in (None, args.pool):
        if not args.allow_cross_pool_lock:
            parser.error(
                f"Lock pool={calibration_pool!r} != --pool={args.pool!r}; "
                "pass --allow-cross-pool-lock to apply a cross-pool threshold "
                "explicitly"
            )
        meta["issues"].append("cross_pool_application_explicit")
    elif calibration_hash not in (None, current_hash):
        meta["issues"].append("same_pool_calibration_hash_mismatch")
    return meta


def _build_threshold_markdown(report) -> str:
    lines = [
        "# Track C — RA threshold tuning (in-distribution)",
        "",
        f"- Pairs: `{report['config']['pairs']}` (n={report['config']['n_pairs']})",
        f"- Pool: `{report['config']['pool']}`  Rule: `{report['config']['ra_rule']}`",
        f"- Tuning: {report['config'].get('tuning') or 'n/a'}",
    ]
    if report.get("threshold_cv"):
        cv = report["threshold_cv"][report["config"]["ra_rule"]]
        held = cv["held_out"]
        lines += [
            "",
            "## Cross-validated threshold (held-out)",
            "",
            f"- k = {cv['k']}; consensus tau = {cv['consensus_threshold']}",
            f"- mean balanced accuracy = {_fmt(cv['mean_balanced_accuracy'])}",
            f"- held-out FPR = {_fmt(held['false_alarm_rate'])} "
            f"({held['false_alarm_rate']['numerator']}/{held['false_alarm_rate']['denominator']})",
            f"- held-out Recall = {_fmt(held['error_recall'])} "
            f"({held['error_recall']['numerator']}/{held['error_recall']['denominator']})",
            "",
            "| Fold | tau | balanced acc | n_train | n_test |",
            "|---|---:|---:|---:|---:|",
        ]
        for fold in cv["folds"]:
            lines.append(
                f"| {fold['fold']} | {fold['threshold']} | "
                f"{_fmt(fold['balanced_accuracy'])} | {fold['n_train']} | {fold['n_test']} |"
            )
    if report.get("in_sample_thresholds"):
        lines += [
            "",
            "## In-sample threshold (optimistic reference)",
            "",
            "| Rule | tau | balanced acc |",
            "|---|---:|---:|",
        ]
        for rule, block in report["in_sample_thresholds"].items():
            lines.append(
                f"| {rule} | {block['threshold']} | {_fmt(block['balanced_accuracy'])} |"
            )
    if report.get("locked_thresholds_meta"):
        meta = report["locked_thresholds_meta"]
        lines += [
            "",
            "## Applied lock provenance",
            "",
            f"- path: `{meta['path']}`",
            f"- pool: `{meta['pool']}`  reference_source: `{meta['reference_source']}`  "
            f"tuning: `{meta['tuning']}`",
            f"- warnings: `{meta['issues']}`",
        ]
    lines.append("")
    return "\n".join(lines)


def _equiceval_scores(decisions):
    mapping = {
        "equivalent": 1.0,
        "tolerance": 0.9,
        "faulty": 0.0,
        "unresolved": 0.2,
        "unsupported": 0.1,
    }
    return [mapping[d.outcome] for d in decisions]


def _ra_measurements(adapter, pairs):
    measurements = []
    for pair in pairs:
        try:
            measurements.append(adapter.measure(pair))
        except (KeyError, TypeError, ValueError):
            measurements.append(None)
    return measurements


def _ra_decisions(pairs, measurements, rule, tau):
    decisions = []
    for pair, measurement in zip(pairs, measurements):
        if measurement is None:
            decisions.append(
                Decision(pair.pair_id, "ra", "unsupported", {"reason": "unsupported"})
            )
            continue
        score = _snap(measurement.violation_score(rule))
        decisions.append(
            Decision(
                pair_id=pair.pair_id,
                method="ra",
                outcome="faulty" if score > tau else "equivalent",
                diagnostics={
                    "violation_score": score,
                    "cons_precision": measurement.cons_precision,
                    "cons_recall": measurement.cons_recall,
                    "cons_rmse": measurement.cons_rmse,
                    "optimality_gap": measurement.optimality_gap,
                    "obj_rmse": measurement.obj_rmse,
                    "candidate_optimal_val": measurement.candidate_optimal_val,
                    "solver_status": measurement.solver_status,
                    "reference_source": measurement.reference_source,
                },
                cost={"elapsed_seconds": measurement.elapsed_seconds},
            )
        )
    return decisions


def _ra_scores(measurements, rule):
    return [
        -measurement.violation_score(rule) if measurement is not None else 1e9
        for measurement in measurements
    ]


def _supplementary(decisions):
    """Mapping coverage and witness presence (EquiCEval-specific; n/a otherwise)."""
    def mean(values):
        present = [v for v in values if v is not None]
        return sum(present) / len(present) if present else None

    map_cov = mean([(d.diagnostics or {}).get("MapCoverage") for d in decisions])
    match_cov = mean([(d.diagnostics or {}).get("MatchCoverage") for d in decisions])
    mapping_diagnostics = []
    for decision in decisions:
        diagnostic = decision.diagnostics or {}
        mapping_diagnostics.append({
            "mapping": diagnostic.get("mapping") or {},
            "mapping_synthesis": diagnostic.get("mapping_synthesis") or {},
        })
    faulty = [d for d in decisions if d.outcome == "faulty"]
    with_witness = 0
    for decision in faulty:
        evidence = [
            (decision.diagnostics or {}).get("right_evidence"),
            (decision.diagnostics or {}).get("left_evidence"),
        ]
        if any(
            isinstance(item, dict)
            and item.get("status") == "disproved"
            and item.get("violated_constraints")
            for item in evidence
        ):
            with_witness += 1
    return {
        "mapping_coverage": map_cov,
        "match_coverage": match_cov,
        "mapping_synthesis": mapping_synthesis_metrics(mapping_diagnostics),
        "faulty_with_witness": with_witness,
        "faulty_total": len(faulty),
        "witness_rate": (with_witness / len(faulty)) if faulty else None,
        "localization": "not applicable to Track C (no injected fault family)",
    }


def _clustered_intervals(pairs, decisions, seed):
    labels = [pair.label for pair in pairs]
    outcomes = [decision.outcome for decision in decisions]
    clusters = [pair.base_instance_id or pair.family or pair.pair_id for pair in pairs]

    def interval(event, eligible):
        return clustered_rate_ci(event, eligible, clusters, seed=seed)

    return {
        "false_alarm_rate": interval(
            [outcome == "faulty" for outcome in outcomes],
            [label is True for label in labels],
        ),
        "error_recall": interval(
            [outcome == "faulty" for outcome in outcomes],
            [label is False for label in labels],
        ),
        "false_acceptance_rate": interval(
            [outcome == "equivalent" for outcome in outcomes],
            [label is False for label in labels],
        ),
        "equivalent_confirmation_rate": interval(
            [outcome == "equivalent" for outcome in outcomes],
            [label is True for label in labels],
        ),
        "decision_coverage_exact": interval(
            [outcome in ("equivalent", "faulty") for outcome in outcomes],
            [label is not None for label in labels],
        ),
    }


def _method_block(
    pairs, decisions, scores, *, certificate_capable, evidence_semantics, seed
):
    labels = [pair.label for pair in pairs]
    families = [pair.family for pair in pairs]
    return {
        "evidence_semantics": evidence_semantics,
        "metrics": fairness_metrics(
            labels, decisions, certificate_capable=certificate_capable
        ),
        "clustered_intervals": _clustered_intervals(pairs, decisions, seed),
        "macro_recall": macro_recall(labels, decisions, families),
        "risk_coverage": risk_coverage(labels, scores),
        "supplementary": _supplementary(decisions),
        "cost": {
            "elapsed_seconds_total": sum(
                (d.cost or {}).get("elapsed_seconds", 0.0) for d in decisions
            ),
            "solver_calls_total": sum(
                (d.cost or {}).get("solver_calls", 0) for d in decisions
            ),
        },
        "decisions": [d.__dict__ for d in decisions],
    }


def _correctness(labels, decisions, *, numerical=False):
    accepted_true = {"equivalent", "tolerance"} if numerical else {"equivalent"}
    return [
        1.0
        if (
            (label is True and decision.outcome in accepted_true)
            or (label is False and decision.outcome == "faulty")
        )
        else 0.0
        for label, decision in zip(labels, decisions)
    ]


def _paired_analysis(pairs, decisions_a, decisions_b, seed):
    labels = [pair.label for pair in pairs]
    verified = [i for i, label in enumerate(labels) if label is not None]
    clusters_all = [
        pair.base_instance_id or pair.family or pair.pair_id for pair in pairs
    ]
    clusters = [clusters_all[i] for i in verified]
    families = sorted({pairs[i].family for i in verified})
    number_of_tests = len(families) or 1
    simultaneous_level = bonferroni_level(number_of_tests)

    def one_mode(numerical):
        values_a_all = _correctness(labels, decisions_a, numerical=numerical)
        values_b_all = _correctness(labels, decisions_b, numerical=numerical)
        values_a = [values_a_all[i] for i in verified]
        values_b = [values_b_all[i] for i in verified]
        by_family = {}
        for family in families:
            idx = [
                j for j, i in enumerate(verified) if pairs[i].family == family
            ]
            by_family[family] = paired_difference_ci(
                [values_a[j] for j in idx],
                [values_b[j] for j in idx],
                [clusters[j] for j in idx],
                ci_level=simultaneous_level,
                seed=seed,
            )
        return {
            "metric": (
                "paired_numerical_correctness (EquiCEval - RA)"
                if numerical
                else "paired_exact_correctness (EquiCEval - RA)"
            ),
            "overall": paired_difference_ci(
                values_a, values_b, clusters, seed=seed
            ),
            "by_family": by_family,
        }

    return {
        "exact": one_mode(False),
        "numerical": one_mode(True),
        "multiple_comparison": {
            "familywise_alpha": 0.05,
            "number_of_family_tests": number_of_tests,
            "per_comparison_alpha": 0.05 / number_of_tests,
            "simultaneous_ci_level": simultaneous_level,
        },
    }


def _pipeline_summary(raw_input, pairs, methods):
    """Separate generation yield from conditional semantic evaluation metrics."""
    outcomes = raw_input.get("outcomes") if isinstance(raw_input, dict) else None
    if not isinstance(outcomes, list):
        return None
    selected_bases = {pair.base_instance_id for pair in pairs if pair.base_instance_id}
    selected_models = {pair.model for pair in pairs if pair.model}
    selected_prompts = {pair.prompt for pair in pairs if pair.prompt}
    selected = [
        outcome for outcome in outcomes
        if (not selected_bases or outcome.get("base_instance_id") in selected_bases)
        and (not selected_models or outcome.get("model") in selected_models)
        and (not selected_prompts or outcome.get("prompt") in selected_prompts)
    ]
    expected = len(selected)
    ready = [outcome for outcome in selected if outcome.get("status") == "ready"]
    structurally_valid = sum(outcome.get("structurally_valid") is True for outcome in ready)
    structurally_invalid = sum(outcome.get("structurally_valid") is False for outcome in ready)
    structurally_valid_raw = sum(
        outcome.get("structurally_valid_raw") is True for outcome in ready
    )
    normalization_applied = sum(
        outcome.get("normalization_applied") is True for outcome in ready
    )
    per_method = {}
    for name, block in methods.items():
        metrics = block["metrics"]
        exact = metrics["decision_coverage_exact"]["numerator"]
        numerical = metrics["decision_coverage_numerical"]["numerator"]
        per_method[name] = {
            "end_to_end_decision_coverage_exact": {
                "numerator": exact,
                "denominator": expected,
                "value": exact / expected if expected else None,
            },
            "end_to_end_decision_coverage_numerical": {
                "numerator": numerical,
                "denominator": expected,
                "value": numerical / expected if expected else None,
            },
        }
        if metrics["coverage_exact"] is not None:
            cert_exact = metrics["coverage_exact"]["numerator"]
            cert_numerical = metrics["coverage_numerical"]["numerator"]
            per_method[name]["end_to_end_certificate_coverage_exact"] = {
                "numerator": cert_exact,
                "denominator": expected,
                "value": cert_exact / expected if expected else None,
            }
            per_method[name]["end_to_end_certificate_coverage_numerical"] = {
                "numerator": cert_numerical,
                "denominator": expected,
                "value": cert_numerical / expected if expected else None,
            }
    return {
        "scope": (
            "End-to-end denominator includes every planned generation. Conditional "
            "FPR/Recall use only canonicalized candidates with human gold labels."
        ),
        "expected_generations": expected,
        "status_counts": dict(Counter(outcome.get("status", "unknown") for outcome in selected)),
        "canonicalized_candidates": len(pairs),
        "ready_structurally_valid": structurally_valid,
        "ready_structurally_invalid": structurally_invalid,
        "ready_structurally_valid_raw": structurally_valid_raw,
        "ready_normalization_applied": normalization_applied,
        "methods": per_method,
    }


def _structurally_valid_pair_ids(raw_input):
    """pair_ids whose normalized candidate passed the structural schema tier."""
    outcomes = raw_input.get("outcomes") if isinstance(raw_input, dict) else None
    if not isinstance(outcomes, list):
        return None
    return {
        outcome.get("output_id")
        for outcome in outcomes
        if outcome.get("structurally_valid") is True
    }


def _group_indices(pairs, key_fn):
    """Group pair indices by a key, preserving pair order within each group."""
    groups: Dict[Any, List[int]] = {}
    for i, pair in enumerate(pairs):
        key = key_fn(pair)
        if key is None:
            continue
        groups.setdefault(key, []).append(i)
    return groups


def _method_subset_block(pairs, method_inputs, indices, seed):
    """Recompute every method block over a subset of pair indices."""
    subset = [pairs[i] for i in indices]
    return {
        name: _method_block(
            subset,
            [decisions[i] for i in indices],
            [scores[i] for i in indices],
            certificate_capable=certificate_capable,
            evidence_semantics=evidence_semantics,
            seed=seed,
        )
        for name, (decisions, scores, certificate_capable, evidence_semantics)
        in method_inputs.items()
    }


def _build_markdown(report):
    lines = [
        "# Track C — EquiCEval vs RA (fairness)",
        "",
        f"- Pairs: `{report['config']['pairs']}` (n={report['config']['n_pairs']})",
        f"- Pool: `{report['config']['pool']}`  Contract: `{report['config']['contract']}`",
        f"- EquiCEval mode `{report['config']['equiceval_mode']}` / `{report['config']['seconds']}s`",
        f"- RA rule `{report['config']['ra_rule']}` / locked tau "
        f"`{report['config']['ra_threshold']}`",
        "",
        "| Method | FPR | Recall | FAR | Decision exact | Decision num. | Certificate exact | Certificate num. | Unresolved | Unsupported |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, block in report["methods"].items():
        m = block["metrics"]
        lines.append(
            f"| {name} | {_fmt(m['false_alarm_rate'])} | {_fmt(m['error_recall'])} | "
            f"{_fmt(m['false_acceptance_rate'])} | {_fmt(m['decision_coverage_exact'])} | "
            f"{_fmt(m['decision_coverage_numerical'])} | {_fmt(m['coverage_exact'])} | "
            f"{_fmt(m['coverage_numerical'])} | {_fmt(m['unresolved_rate'])} | "
            f"{_fmt(m['unsupported_rate'])} |"
        )
    for name, block in report["methods"].items():
        reasons = block["metrics"].get("none_reasons") or {}
        lines += ["", f"## Abstention reasons: {name}", ""]
        if reasons:
            lines += ["| Reason | Count |", "|---|---:|"]
            lines.extend(
                f"| `{reason}` | {count} |"
                for reason, count in sorted(reasons.items())
            )
        else:
            lines.append("No abstention was recorded.")
    lines += [
        "",
        "## Cluster-bootstrap 95% intervals (base-problem clusters)",
        "",
        "| Method | FPR | Recall | Decision coverage exact | Clusters |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, block in report["methods"].items():
        intervals = block["clustered_intervals"]
        fpr = intervals["false_alarm_rate"]
        recall = intervals["error_recall"]
        decision = intervals["decision_coverage_exact"]
        lines.append(
            f"| {name} | {_fmt(fpr['observed'])} "
            f"[{_fmt(fpr['ci_lower'])}, {_fmt(fpr['ci_upper'])}] | "
            f"{_fmt(recall['observed'])} "
            f"[{_fmt(recall['ci_lower'])}, {_fmt(recall['ci_upper'])}] | "
            f"{_fmt(decision['observed'])} "
            f"[{_fmt(decision['ci_lower'])}, {_fmt(decision['ci_upper'])}] | "
            f"{decision['n_clusters']} |"
        )
    pipeline = report.get("pipeline")
    if pipeline is not None:
        lines += [
            "",
            "## End-to-end coverage (all planned generations)",
            "",
            f"- expected: {pipeline['expected_generations']}; canonicalized: "
            f"{pipeline['canonicalized_candidates']}; statuses: "
            f"`{pipeline['status_counts']}`",
            "",
            "| Method | Decision exact | Decision numerical | Certificate exact | Certificate numerical |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, values in pipeline["methods"].items():
            lines.append(
                f"| {name} | {_fmt(values['end_to_end_decision_coverage_exact'])} | "
                f"{_fmt(values['end_to_end_decision_coverage_numerical'])} | "
                f"{_fmt(values.get('end_to_end_certificate_coverage_exact'))} | "
                f"{_fmt(values.get('end_to_end_certificate_coverage_numerical'))} |"
            )
        lines += [
            "",
            f"- structurally valid (normalized): {pipeline['ready_structurally_valid']} "
            f"(raw tier: {pipeline['ready_structurally_valid_raw']}; "
            f"normalization applied: {pipeline['ready_normalization_applied']})",
        ]
    lines += [
        "",
        "## Per-family recall (macro = "
        f"{_fmt(report['methods']['equiceval']['macro_recall']['macro_recall'])} / "
        f"{_fmt(report['methods']['ra']['macro_recall']['macro_recall'])})",
        "",
        "| Family | EquiCEval recall | RA recall |",
        "|---|---:|---:|",
    ]
    eq_groups = report["methods"]["equiceval"]["macro_recall"]["per_group"]
    ra_groups = report["methods"]["ra"]["macro_recall"]["per_group"]
    for family in sorted(set(eq_groups) | set(ra_groups)):
        lines.append(
            f"| {family} | {_fmt(eq_groups.get(family, {}).get('recall'))} | "
            f"{_fmt(ra_groups.get(family, {}).get('recall'))} |"
        )
    if report.get("valid_only"):
        vo = report["valid_only"]
        lines += [
            "",
            f"## Structurally-valid subset (n={vo['structurally_valid_pairs']})",
            "",
            "| Method | FPR | Recall | FAR | Certificate exact | Unresolved |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, block in vo["methods"].items():
            m = block["metrics"]
            lines.append(
                f"| {name} | {_fmt(m['false_alarm_rate'])} | {_fmt(m['error_recall'])} | "
                f"{_fmt(m['false_acceptance_rate'])} | {_fmt(m['coverage_exact'])} | "
                f"{_fmt(m['unresolved_rate'])} |"
            )
    if report.get("by_model"):
        lines += [
            "",
            "## Per-model (FPR / Recall per method)",
            "",
            "| Model | n | " + " | ".join(
                f"{name} FPR / Recall" for name in next(iter(report["by_model"].values()))["methods"]
            ) + " |",
            "|---|---:|" + "|".join(
                "---:" for _ in next(iter(report["by_model"].values()))["methods"]
            ) + "|",
        ]
        for model, block in report["by_model"].items():
            cells = []
            for method in block["methods"].values():
                m = method["metrics"]
                cells.append(f"{_fmt(m['false_alarm_rate'])} / {_fmt(m['error_recall'])}")
            lines.append(f"| {model} | {block['n_pairs']} | " + " | ".join(cells) + " |")
    if report.get("locked_thresholds_meta"):
        meta = report["locked_thresholds_meta"]
        lines += [
            "",
            "## RA threshold provenance",
            "",
            f"- lock: `{meta['path']}` (pool=`{meta['pool']}`, "
            f"reference_source=`{meta['reference_source']}`, tuning=`{meta['tuning']}`)",
            f"- warnings: `{meta['issues']}`",
        ]
    if report.get("threshold_cv"):
        cv = report["threshold_cv"].get(report["config"]["ra_rule"])
        if cv:
            held = cv["held_out"]
            lines += [
                "",
                "## Cross-validated threshold (held-out)",
                "",
                f"- k={cv['k']}; consensus tau={cv['consensus_threshold']}; "
                f"mean balanced accuracy={_fmt(cv['mean_balanced_accuracy'])}",
                f"- held-out FPR={_fmt(held['false_alarm_rate'])} / "
                f"Recall={_fmt(held['error_recall'])}",
            ]
    paired = report["paired"]
    exact = paired["exact"]["overall"]
    numerical = paired["numerical"]["overall"]
    correction = paired["multiple_comparison"]
    lines += [
        "",
        "## Paired difference (EquiCEval − RA)",
        "",
        f"- exact correctness: {exact['observed']:.3f} "
        f"[{_fmt(exact['ci_lower'])}, {_fmt(exact['ci_upper'])}] "
        f"(records={exact['n']}, base-problem clusters={exact['n_clusters']})",
        f"- numerical correctness: {numerical['observed']:.3f} "
        f"[{_fmt(numerical['ci_lower'])}, {_fmt(numerical['ci_upper'])}] "
        f"(records={numerical['n']}, base-problem clusters={numerical['n_clusters']})",
        f"- Bonferroni simultaneous CI level over families: "
        f"{correction['simultaneous_ci_level']:.4f} "
        f"(per-comparison alpha={correction['per_comparison_alpha']:.4f})",
        "",
        "## Manifest",
        "",
        f"- dataset role: `{report['config'].get('dataset_role', 'development')}`; "
        f"pool: `{report['config']['pool']}`",
        f"- commit: `{report['manifest']['git']['commit']}` "
        f"(dirty={report['manifest']['git']['dirty']})",
        f"- contract: `{report['manifest']['contract']}`, timeout `{report['manifest']['timeout_seconds']}s`",
        f"- mapping config SHA-256: "
        f"`{report['config'].get('mapping_config_sha256') or 'n/a'}`",
        f"- solver: `{report['manifest']['solver_versions']}`",
        f"- hardware: `{report['manifest']['hardware']}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--contract", default=PRIMARY_EQUIVAFORMULATION_CONTRACT)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--mode", default="certificates",
                        choices=["direct_only", "certificates", "early_stop"])
    parser.add_argument(
        "--equiceval-mapping", default="legacy",
        choices=["legacy", "graph_cegis"],
        help="Variable mapping: historical rules or graph-guided relational CEGIS",
    )
    parser.add_argument(
        "--mapping-config", type=Path, default=DEFAULT_GRAPH_CEGIS_CONFIG,
        help="Versioned graph+CEGIS configuration JSON",
    )
    parser.add_argument(
        "--mapping-max-hypotheses", type=int, default=None,
        help="Optional override of max_hypotheses in the mapping config",
    )
    parser.add_argument("--ra-rule", default="primary", choices=list(RA_RULES))
    parser.add_argument("--reference-source", default="pair",
                        choices=["pair", "registry"])
    parser.add_argument("--variable-mapping", default="normalize",
                        choices=["normalize", "identity"],
                        help="RA variable-name correspondence (identity = ablation)")
    parser.add_argument("--pool", default="all", choices=["all", "pilot", "test"])
    parser.add_argument(
        "--dataset-role",
        default="development",
        choices=["development", "holdout"],
        help=(
            "Intended use of this run. Holdout requires --pool test and a clean "
            "Git worktree so a paper result cannot be produced from uncommitted code."
        ),
    )
    parser.add_argument("--tune", action="store_true",
                        help="Tune RA thresholds in-sample on this pool and lock them")
    parser.add_argument("--tune-cv", type=int, default=None, metavar="K",
                        help="Tune RA thresholds with K-fold CV over base problems "
                             "and lock the consensus threshold (in-distribution)")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Report the recall/FPR sensitivity curve over tau")
    parser.add_argument("--ra-only", action="store_true",
                        help="Score only the RA baseline (skip EquiCEval/naive/proxy); "
                             "use for threshold tuning runs")
    parser.add_argument("--lock", type=Path, default=None,
                        help="Write the tuned threshold lock to this path")
    parser.add_argument("--thresholds", type=Path, default=None,
                        help="Apply a previously locked threshold file")
    parser.add_argument("--allow-cross-pool-lock", action="store_true",
                        help="Permit applying a lock whose pool differs from --pool")
    parser.add_argument("--with-naive", action="store_true",
                        help="Also run the naive two-way containment baseline")
    parser.add_argument("--with-equivamap", action="store_true",
                        help="Also run the EquivaMap WL-structural proxy fallback")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    if args.report is not None and args.report.exists():
        parser.error("Report already exists; choose a new path")
    git_state = _git_state()
    if args.dataset_role == "holdout" and args.pool != "test":
        parser.error("--dataset-role holdout requires --pool test")
    if args.dataset_role == "holdout" and git_state["dirty"]:
        parser.error(
            "Refusing a holdout run from a dirty Git worktree; commit the frozen "
            "code and configuration first"
        )
    if args.tune and args.pool == "test":
        parser.error("Refusing to tune thresholds on the held-out test pool")
    if args.pool == "test" and args.thresholds is None:
        parser.error("Test pool requires a locked --thresholds file")
    if args.tune and args.tune_cv:
        parser.error("Use either --tune (in-sample) or --tune-cv, not both")
    if (args.tune or args.tune_cv) and args.lock is None:
        parser.error("--tune/--tune-cv require --lock to record the thresholds")
    if args.tune_cv is not None and args.tune_cv < 2:
        parser.error("--tune-cv K requires K >= 2")
    if args.lock is not None and args.lock.exists():
        parser.error("Lock already exists; choose a new path")

    pairs = load_pairs(args.pairs, args.contract)
    raw_input = json.loads(args.pairs.read_text(encoding="utf-8"))
    _require_human_gold(raw_input, parser)
    if args.pool != "all":
        pairs = [pair for pair in pairs if pair.split == args.pool]
    if not pairs:
        parser.error(f"No pairs for pool {args.pool!r}")

    labels = [pair.label for pair in pairs]
    ra_adapter = RAAdapter(reference_source=args.reference_source, seconds=args.seconds,
                           variable_mapping=args.variable_mapping)
    measurements = _ra_measurements(ra_adapter, pairs)

    locked_rules = {}
    locked_meta = None
    current_hash = hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    if args.thresholds is not None:
        lock_payload = json.loads(args.thresholds.read_text(encoding="utf-8"))
        locked_rules = lock_payload.get("rules") or {}
        if args.ra_rule not in locked_rules:
            parser.error(
                f"Threshold lock does not contain rule {args.ra_rule!r}"
            )
        locked_meta = _check_lock_provenance(lock_payload, args, current_hash, parser)

    in_sample_thresholds = None
    threshold_cv = None
    tuning_label = None
    if args.tune:
        in_sample_thresholds = {}
        for rule in RA_RULES:
            in_sample_thresholds[rule] = tune_threshold(
                labels, _threshold_scores(measurements, rule)
            )
            locked_rules[rule] = in_sample_thresholds[rule]
        tuning_label = "in-sample"
        _write_lock(
            args.lock, _data_pool(pairs), args.pairs, args.reference_source,
            locked_rules, tuning_label,
        )
    if args.tune_cv:
        threshold_cv = {}
        in_sample_thresholds = {}
        for rule in RA_RULES:
            threshold_cv[rule] = _cv_tune(
                pairs, measurements, rule, args.tune_cv, args.seed
            )
            in_sample_thresholds[rule] = tune_threshold(
                labels, _threshold_scores(measurements, rule)
            )
            locked_rules[rule] = {
                "threshold": threshold_cv[rule]["consensus_threshold"],
                "balanced_accuracy": threshold_cv[rule]["mean_balanced_accuracy"],
                "cv": threshold_cv[rule],
            }
        tuning_label = "cv"
        _write_lock(
            args.lock, _data_pool(pairs), args.pairs, args.reference_source,
            locked_rules, tuning_label,
        )

    sensitivity = None
    if args.sensitivity:
        sensitivity = {
            rule: _sensitivity(pairs, measurements, rule) for rule in RA_RULES
        }

    selected_rule = args.ra_rule
    tau = locked_rules[selected_rule]["threshold"] if selected_rule in locked_rules else 0.0
    ra_decisions = _ra_decisions(pairs, measurements, selected_rule, tau)
    ra_scores = _ra_scores(measurements, selected_rule)

    if args.ra_only:
        report = {
            "config": {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "pairs": str(args.pairs),
                "n_pairs": len(pairs),
                "pool": args.pool,
                "dataset_role": args.dataset_role,
                "contract": args.contract,
                "ra_rule": selected_rule,
                "ra_threshold": tau,
                "reference_source": args.reference_source,
                "variable_mapping": args.variable_mapping,
                "tuning": tuning_label,
                "tuned": bool(args.tune or args.tune_cv),
            },
            "locked_thresholds": locked_rules,
            "locked_thresholds_meta": locked_meta,
            "in_sample_thresholds": in_sample_thresholds,
            "threshold_cv": threshold_cv,
            "sensitivity": sensitivity,
            "methods": {
                "ra": _method_block(
                    pairs, ra_decisions, ra_scores,
                    certificate_capable=False,
                    evidence_semantics="thresholded component-discrepancy score",
                    seed=args.seed,
                ),
            },
            "manifest": {
                "contract": args.contract,
                "timeout_seconds": args.seconds,
                "git": git_state,
                "solver_versions": _solver_versions(),
                "hardware": {
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "cpu_count": __import__("os").cpu_count(),
                    "python": sys.version.split()[0],
                },
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                _build_threshold_markdown(report), encoding="utf-8"
            )
        print(f"Saved -> {args.output} (n={len(pairs)}, pool={args.pool}, ra-only)")
        if threshold_cv:
            cv = threshold_cv[selected_rule]
            print(
                f"  tau_cv={cv['consensus_threshold']} "
                f"held_out recall={_fmt(cv['held_out']['error_recall'])} "
                f"fpr={_fmt(cv['held_out']['false_alarm_rate'])}"
            )
        return 0

    if args.mapping_max_hypotheses is not None and args.mapping_max_hypotheses < 1:
        parser.error("--mapping-max-hypotheses must be >= 1")

    resolved_mapping_config = None
    if args.equiceval_mapping == "graph_cegis":
        try:
            resolved_mapping_config = MappingConfig.load(args.mapping_config).with_overrides(
                max_hypotheses=args.mapping_max_hypotheses,
                solver_timeout_seconds=args.seconds,
            )
        except ValueError as exc:
            parser.error(str(exc))

    equiceval = EquiCEvalAdapter(
        seconds=args.seconds,
        mode=args.mode,
        mapping_mode=args.equiceval_mapping,
        mapping_max_hypotheses=args.mapping_max_hypotheses or 12,
        mapping_config=resolved_mapping_config,
    )
    equiceval_decisions = [equiceval.score(pair) for pair in pairs]
    equiceval_scores = _equiceval_scores(equiceval_decisions)

    methods = {
        "equiceval": _method_block(
            pairs, equiceval_decisions, equiceval_scores,
            certificate_capable=True,
            evidence_semantics="semantic certificate or counterexample",
            seed=args.seed,
        ),
        "ra": _method_block(
            pairs, ra_decisions, ra_scores,
            certificate_capable=False,
            evidence_semantics="thresholded component-discrepancy score",
            seed=args.seed,
        ),
    }
    if args.with_naive:
        naive_decisions = [NaiveContainmentAdapter().score(pair) for pair in pairs]
        naive_scores = [
            1.0 if d.outcome == "equivalent" else 0.0 for d in naive_decisions
        ]
        methods["naive_containment"] = _method_block(
            pairs, naive_decisions, naive_scores,
            certificate_capable=False,
            evidence_semantics="identity-coordinate feasible-set containment baseline",
            seed=args.seed,
        )
    if args.with_equivamap:
        equivamap_decisions = [EquivaMapWLAdapter().score(pair) for pair in pairs]
        equivamap_scores = [
            1.0 if d.outcome == "equivalent" else 0.0 for d in equivamap_decisions
        ]
        methods["equivamap_wl"] = _method_block(
            pairs, equivamap_decisions, equivamap_scores,
            certificate_capable=False,
            evidence_semantics="WL structural proxy; not the original EquivaMap system",
            seed=args.seed,
        )

    paired = _paired_analysis(pairs, equiceval_decisions, ra_decisions, args.seed)

    method_inputs = {
        "equiceval": (equiceval_decisions, equiceval_scores, True,
                      "semantic certificate or counterexample"),
        "ra": (ra_decisions, ra_scores, False,
               "thresholded component-discrepancy score"),
    }
    if args.with_naive:
        method_inputs["naive_containment"] = (
            naive_decisions, naive_scores, False,
            "identity-coordinate feasible-set containment baseline",
        )
    if args.with_equivamap:
        method_inputs["equivamap_wl"] = (
            equivamap_decisions, equivamap_scores, False,
            "WL structural proxy; not the original EquivaMap system",
        )
    # Structural tier (§7): metrics restricted to candidates that pass the
    # schema gate, reported next to the all-candidates headline.
    valid_ids = _structurally_valid_pair_ids(raw_input)
    valid_only = None
    if valid_ids is not None:
        valid_idx = [i for i, pair in enumerate(pairs) if pair.pair_id in valid_ids]
        valid_only = {
            "scope": "Candidates whose normalized formulation is structurally valid.",
            "structurally_valid_pairs": len(valid_idx),
            "methods": _method_subset_block(pairs, method_inputs, valid_idx, args.seed),
        }
    # Per-model split (§3): the aggregate is a mixture of very different models.
    by_model = {
        model: {
            "n_pairs": len(idx),
            "methods": _method_subset_block(pairs, method_inputs, idx, args.seed),
        }
        for model, idx in _group_indices(pairs, lambda pair: pair.model).items()
    }

    equiceval_verdicts = [
        (d.diagnostics or {}).get("verdict") or d.outcome for d in equiceval_decisions
    ]
    family_holdout = leave_one_family_out_metrics(
        labels, equiceval_verdicts, [pair.family for pair in pairs]
    )

    generation_summary = (
        raw_input.get("generation_summary") if isinstance(raw_input, dict) else None
    )
    parse_outcomes = (
        raw_input.get("outcomes") if isinstance(raw_input, dict) else None
    )
    parse_failures = None
    if isinstance(parse_outcomes, list):
        parse_failures = sum(
            1 for outcome in parse_outcomes
            if isinstance(outcome, dict)
            and outcome.get("status") not in ("ready", None)
        )

    report = {
        "config": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "pairs": str(args.pairs),
            "n_pairs": len(pairs),
            "pool": args.pool,
            "dataset_role": args.dataset_role,
            "contract": args.contract,
            "equiceval_mode": args.mode,
            "equiceval_mapping": args.equiceval_mapping,
            "mapping_max_hypotheses": (
                resolved_mapping_config.max_hypotheses
                if resolved_mapping_config else args.mapping_max_hypotheses
            ),
            "mapping_config_path": (
                str(args.mapping_config) if resolved_mapping_config else None
            ),
            "mapping_config_resolved": (
                resolved_mapping_config.to_dict() if resolved_mapping_config else None
            ),
            "mapping_config_sha256": (
                resolved_mapping_config.digest() if resolved_mapping_config else None
            ),
            "seconds": args.seconds,
            "ra_rule": selected_rule,
            "ra_threshold": tau,
            "reference_source": args.reference_source,
            "variable_mapping": args.variable_mapping,
            "tuned": bool(args.tune or args.tune_cv),
            "tuning": tuning_label,
        },
        "locked_thresholds": locked_rules,
        "locked_thresholds_meta": locked_meta,
        "in_sample_thresholds": in_sample_thresholds,
        "threshold_cv": threshold_cv,
        "sensitivity": sensitivity,
        "methods": methods,
        "paired": paired,
        "family_holdout": family_holdout,
        "valid_only": valid_only,
        "by_model": by_model,
        "generation_summary": generation_summary,
        "parse_failures": parse_failures,
        "pipeline": _pipeline_summary(raw_input, pairs, methods),
        "manifest": {
            "contract": args.contract,
            "timeout_seconds": args.seconds,
            "git": git_state,
            "solver_versions": _solver_versions(),
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "cpu_count": __import__("os").cpu_count(),
                "python": sys.version.split()[0],
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(_build_markdown(report), encoding="utf-8")

    print(f"Saved -> {args.output} (n={len(pairs)}, pool={args.pool})")
    for name, block in methods.items():
        m = block["metrics"]
        print(f"  {name:18s} FPR={_fmt(m['false_alarm_rate'])} "
              f"recall={_fmt(m['error_recall'])} FAR={_fmt(m['false_acceptance_rate'])} "
              f"decision_cov={_fmt(m['decision_coverage_exact'])} "
              f"certificate_cov={_fmt(m['coverage_exact'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
