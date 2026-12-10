"""Reproducible paper evaluation for a certified EquiCEval benchmark.

The positive class is a *faulty / non-equivalent* formulation throughout:

* FPR: equivalent pairs incorrectly returned as ``disproved``;
* error recall: non-equivalent pairs returned as ``disproved``;
* FAR: non-equivalent pairs incorrectly returned as ``certified``;
* coverage: pairs with an exact binary verdict (``certified``/``disproved``).

``unresolved`` and ``unsupported`` are never coerced to either binary class. They
remain in the error-recall denominator and are reported separately, matching
``src.equiceval.metrics.verification_metrics``.

Publication runs should use a dataset produced by
``experiments.certify_benchmark``. By default this runner refuses boolean labels
that do not carry ``label_verified=true`` and independent oracle evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark.baselines import BASELINES
from src.benchmark.baselines.sampling import SamplingBaseline
from src.benchmark.verified_evaluation import ir_from_dict
from src.benchmark.witness_metrics import localization_check, witness_check
from src.equiceval.contracts import SUPPORTED_CONTRACTS
from src.equiceval.evaluator import EquiCEvalEvaluator
from src.equiceval.metrics import verification_metrics


METHODS = (
    "equiceval", "refform", "strong", "token_match", "canonical_match",
    "sampling", "naive_containment", "equivamap_wl", "string_match",
    "always_equivalent", "ra_original",
)
EXACT_DECISIVE = frozenset({"certified", "disproved"})


FAULT_FAMILY_PREFIXES = (
    ("feasible_set_same_optimum", "feasible_set_same_optimum_value"),
    ("objective_same_optimum", "objective_same_optimum"),
    ("over_constraining_extra", "constraint_structure"),
    ("exclude_witness", "constraint_structure"),
    ("omit_constraint", "constraint_structure"),
    ("reverse_sense", "constraint_structure"),
    ("missing_index_range", "coefficient_constant_unit_index_bigM"),
    ("coefficient_error", "coefficient_constant_unit_index_bigM"),
    ("constant_error", "coefficient_constant_unit_index_bigM"),
    ("unit_error", "coefficient_constant_unit_index_bigM"),
    ("broken_big_m", "coefficient_constant_unit_index_bigM"),
    ("wrong_domain", "variable_type_bound"),
    ("wrong_bound", "variable_type_bound"),
    ("thin_discrepancy", "thin_discrepancy"),
    ("multi_error", "multiple_faults"),
)


def _fault_family(operation: Optional[str]) -> str:
    """Coarse documented fault family from the generator operation string.

    The generator stores an explicit ``fault_family`` field; this function is the
    fallback for records produced by earlier generators (e.g. the v1 artifact).
    """
    if not operation:
        return "unknown"
    if "+" in operation:
        return "multiple_faults"
    for prefix, family in FAULT_FAMILY_PREFIXES:
        if operation.startswith(prefix):
            return family
    return operation



def _rate(numerator: int, denominator: int) -> Dict[str, Optional[float]]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def compute_paper_metrics(labels: List[Optional[bool]], verdicts: List[str]) -> Dict[str, Any]:
    """Return paper metrics with faulty/non-equivalent as the positive class."""
    base = verification_metrics(labels, verdicts)
    numerical = verification_metrics(labels, verdicts, accept_numerical=True)
    labeled = [i for i, label in enumerate(labels) if label is not None]
    true_fault = {i for i in labeled if labels[i] is False}
    predicted_fault = [i for i in labeled if verdicts[i] == "disproved"]
    tp = sum(i in true_fault for i in predicted_fault)
    fp = sum(labels[i] is True for i in predicted_fault)
    precision = tp / (tp + fp) if tp + fp else None
    recall = base["error_recall"]["value"]
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    exact_coverage = _rate(
        sum(verdicts[i] in EXACT_DECISIVE for i in labeled), len(labeled)
    )
    numerical_coverage = _rate(
        sum(verdicts[i] in EXACT_DECISIVE or verdicts[i] == "within_tolerance"
            for i in labeled),
        len(labeled),
    )
    return {
        **base,
        "coverage": exact_coverage,
        "numerical_policy": {
            "false_acceptance_rate": numerical["false_acceptance_rate"],
            "equivalent_confirmation_rate": numerical["equivalent_confirmation_rate"],
            "coverage": numerical_coverage,
        },
        "fault_precision": _rate(tp, tp + fp),
        "fault_f1": f1,
        "fault_confusion": {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative_or_abstained": sum(
                labels[i] is False and verdicts[i] != "disproved" for i in labeled
            ),
            "equivalent_not_disproved": sum(
                labels[i] is True and verdicts[i] != "disproved" for i in labeled
            ),
        },
    }


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> Optional[bool]:
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_verdict(ref_ir, cand_ir, solver_budget: float,
                    seed: int = 20261004) -> Tuple[str, Dict[str, Any]]:
    """Sampling baseline of the target document (same budget, no matching).

    Thin adapter over the independent ``SamplingBaseline`` so the rendering logic
    stays in one place; the budget maps to a sample count.
    """
    n_samples = max(64, min(4000, int(solver_budget * 256)))
    result = SamplingBaseline(n_samples=n_samples, seed=seed).evaluate(ref_ir, cand_ir)
    return result.verdict, dict(result.details)


def _predict(method: str, ref_ir, cand_ir, contract: str,
             solver_budget: float, ra_entry: Dict[str, Any] = None) -> Tuple[str, Dict[str, Any]]:
    if method == "equiceval":
        result = EquiCEvalEvaluator(
            solver_time_limit=solver_budget,
            contract=contract,
            use_certificates=True,
        ).evaluate(ref_ir, cand_ir)
        diagnostic = result.to_diagnostic_vector()
        return diagnostic.get("verdict", "unresolved"), diagnostic

    if method == "ra_original":
        entry = (ra_entry or {}).get("ra_original") or {}
        return entry.get("verdict", "unsupported"), {
            "method": "ra_original",
            "score": entry.get("score"),
            "details": entry.get("details"),
            "scope": "refai_ahmed_original_4_families_only",
            "note": entry.get("note"),
        }

    if method in BASELINES:
        result = BASELINES[method].evaluate(ref_ir, cand_ir)
        return result.verdict, {
            "method": method,
            "score": result.score,
            "details": result.details,
            "scope": result.scope,
        }

    if method == "string_match":
        same = set(ref_ir.variables) == set(cand_ir.variables)
        verdict = "certified" if same else "disproved"
        return verdict, {"method": method, "same_variable_names": same}

    if method == "sampling":
        return _sample_verdict(ref_ir, cand_ir, solver_budget)

    if method == "always_equivalent":
        return "certified", {"method": method}

    raise ValueError(f"Unknown method: {method}")


def _records_for_split(raw: Dict[str, Any], split: str) -> List[Dict[str, Any]]:
    if "splits" in raw:
        names: Iterable[str] = raw["splits"] if split == "all" else (split,)
        records: List[Dict[str, Any]] = []
        for name in names:
            block = raw["splits"][name]
            records.extend(block.get("equivalent", []))
            records.extend(block.get("mutant", []))
        return records

    records = (list(raw.get("equivalent_records", []))
               + list(raw.get("mutant_records", []))
               + list(raw.get("unknown_records", [])))
    return records if split == "all" else [r for r in records if r.get("split") == split]


def _validate_labels(records: List[Dict[str, Any]], allow_unverified: bool) -> None:
    invalid = [r.get("record_id") for r in records if r.get("label") not in (True, False, None)]
    if invalid:
        raise ValueError(f"Records have invalid labels: {invalid[:5]}")
    if allow_unverified:
        return
    unverified = [
        r.get("record_id") for r in records
        if isinstance(r.get("label"), bool) and not r.get("label_verified", False)
    ]
    if unverified:
        raise ValueError(
            "Publication evaluation requires independently verified labels; "
            f"{len(unverified)} record(s) lack label_verified=true. "
            "Run experiments.certify_benchmark first, or use "
            "--allow-unverified-labels only for debugging."
        )


def evaluate(records: List[Dict[str, Any]], method: str, contract: str,
             solver_budget: float, verbose: bool = True,
             bootstrap_replicates: int = 2000,
             bootstrap_seed: int = 20261004,
             leave_one_family_out: bool = False) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    total_time = 0.0
    ra_scores: Dict[str, Any] = {}
    if method == "ra_original":
        from experiments.evaluate_equiceval import score_ra_original
        ra_scores = score_ra_original(records)
    for index, record in enumerate(records, 1):
        ref_ir = ir_from_dict(record["reference_ir"])
        cand_ir = ir_from_dict(record["candidate_ir"])
        started = time.perf_counter()
        verdict, diagnostic = _predict(
            method, ref_ir, cand_ir, contract, solver_budget,
            ra_entry=ra_scores.get(record.get("record_id")),
        )
        elapsed = time.perf_counter() - started
        total_time += elapsed
        localization = None
        witness_present = witness_valid = False
        if isinstance(diagnostic, dict):
            localization = localization_check(
                ref_ir, cand_ir, record.get("oracle_evidence"), diagnostic)
            witness_present, witness_valid = witness_check(ref_ir, cand_ir, diagnostic)
        rows.append({
            "record_id": record.get("record_id"),
            "family": record.get("base_problem_name") or record.get("family", "unknown"),
            "base_instance_id": record.get("base_instance_id") or record.get("record_id"),
            "split": record.get("split"),
            "operation": record.get("operation"),
            "fault_family": (
                record.get("fault_family") or _fault_family(record.get("operation"))
            ) if record.get("label") is False else None,
            "label": record.get("label"),
            "label_verified": bool(record.get("label_verified", False)),
            "verdict": verdict,
            "elapsed_s": round(elapsed, 6),
            "diagnostic": diagnostic,
            "localization": localization,
            "witness": {"present": witness_present, "valid": witness_valid},
            "anomaly_score": _anomaly_score(diagnostic),
            "none_reason": (
                (record.get("oracle_evidence") or {}).get("reason")
                if record.get("label") is None else None
            ),
        })
        if verbose and (index % 50 == 0 or index == len(records)):
            print(f"  [{index}/{len(records)}] elapsed={total_time:.2f}s")

    labels = [row["label"] for row in rows]
    verdicts = [row["verdict"] for row in rows]
    per_family_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        per_family_rows[row["family"]].append(row)
    per_family = {
        family: compute_paper_metrics(
            [row["label"] for row in family_rows],
            [row["verdict"] for row in family_rows],
        )
        for family, family_rows in sorted(per_family_rows.items())
    }
    macro_keys = (
        "false_alarm_rate", "error_recall", "false_acceptance_rate",
        "coverage", "unresolved_rate", "unsupported_rate",
    )
    macro = {}
    for key in macro_keys:
        values = [_value(metrics, key) for metrics in per_family.values()]
        values = [value for value in values if value is not None]
        macro[key] = {
            "n_families": len(values),
            "value": sum(values) / len(values) if values else None,
        }
    numerical_values = [
        _value(metrics["numerical_policy"], "coverage")
        for metrics in per_family.values()
    ]
    numerical_values = [value for value in numerical_values if value is not None]
    macro["numerical_coverage"] = {
        "n_families": len(numerical_values),
        "value": (sum(numerical_values) / len(numerical_values)
                  if numerical_values else None),
    }

    clustered_ci = _clustered_bootstrap(
        rows, bootstrap_replicates, bootstrap_seed
    ) if bootstrap_replicates else {}

    fault_rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["label"] is False:
            fault_rows[row["fault_family"] or "unknown"].append(row)
    recall_by_fault_family = {
        family: {
            "n": len(family_rows),
            "detected": sum(r["verdict"] == "disproved" for r in family_rows),
            "error_recall": _rate(
                sum(r["verdict"] == "disproved" for r in family_rows),
                len(family_rows),
            ),
        }
        for family, family_rows in sorted(fault_rows.items())
    }

    lofo = {}
    if leave_one_family_out:
        all_families = sorted({row["family"] for row in rows})
        for held_out in all_families:
            subset = [row for row in rows if row["family"] != held_out]
            lofo[held_out] = {
                "n_held_out": sum(row["family"] == held_out for row in rows),
                **compute_paper_metrics(
                    [row["label"] for row in subset],
                    [row["verdict"] for row in subset],
                ),
            }

    witness_present = [row for row in rows if (row.get("witness") or {}).get("present")]
    witness_valid = [row for row in witness_present if row["witness"].get("valid")]
    return {
        "overall": compute_paper_metrics(labels, verdicts),
        "macro": macro,
        "per_family": per_family,
        "recall_by_fault_family": recall_by_fault_family,
        "leave_one_family_out": lofo,
        "localization": _localization_metrics(rows),
        "witness_validity": _rate(len(witness_valid), len(witness_present)),
        "anomaly": _auroc_auprc(rows),
        "risk_coverage": _risk_coverage(rows),
        "none_reasons": _none_reasons(rows),
        "solver_cost": _solver_cost(rows),
        "mapping_coverage": _mapping_coverage(rows),
        "clustered_bootstrap_95ci": clustered_ci,
        "per_record": rows,
        "total_elapsed_s": round(total_time, 6),
        "avg_elapsed_s": round(total_time / len(rows), 6) if rows else 0.0,
    }


def _localization_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Top-1 / top-3 component localization over faults with a counterexample."""
    faults = [row for row in rows
              if row.get("label") is False and row.get("localization")]
    if not faults:
        return {"top1": _rate(0, 0), "top3": _rate(0, 0),
                "per_fault_family": {}, "with_counterexample": 0}

    def _hit(row: Dict[str, Any], k: int) -> bool:
        true_names = set((row["localization"] or {}).get("true") or [])
        predicted = ((row["localization"] or {}).get("predicted") or [])[:k]
        return any(name in true_names for name in predicted)

    per_fault_family: Dict[str, Any] = {}
    families = sorted({row.get("fault_family") or "unknown" for row in faults})
    for family in families:
        family_rows = [row for row in faults
                       if (row.get("fault_family") or "unknown") == family]
        per_fault_family[family] = {
            "n": len(family_rows),
            "top1": _rate(sum(_hit(row, 1) for row in family_rows), len(family_rows)),
            "top3": _rate(sum(_hit(row, 3) for row in family_rows), len(family_rows)),
        }
    return {
        "top1": _rate(sum(_hit(row, 1) for row in faults), len(faults)),
        "top3": _rate(sum(_hit(row, 3) for row in faults), len(faults)),
        "per_fault_family": per_fault_family,
        "with_counterexample": len(faults),
    }


def _anomaly_score(diagnostic: Any) -> Optional[float]:
    """Continuous anomaly used for AUROC / risk--coverage.

    Preference: a method's own score (baselines), then the engine's directional
    violation bound, then ``1 - MatchCoverage``.
    """
    if not isinstance(diagnostic, dict):
        return None
    score = diagnostic.get("score")
    if isinstance(score, (int, float)) and isfinite(float(score)):
        return float(score)
    deltas = [
        float(value) for value in (diagnostic.get("Delta_right"), diagnostic.get("Delta_left"))
        if isinstance(value, (int, float)) and isfinite(float(value))
    ]
    if deltas:
        return max(deltas)
    coverage = diagnostic.get("MatchCoverage")
    if isinstance(coverage, (int, float)) and isfinite(float(coverage)):
        return 1.0 - float(coverage)
    return None


def _auroc_auprc(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    eligible = [row for row in rows
                if row.get("label") is not None and row.get("anomaly_score") is not None]
    if not eligible:
        return {"auroc": None, "auprc": None, "n": 0}
    try:
        from src.benchmark.analysis import compute_auroc_auprc
        y_true = [0 if row["label"] is True else 1 for row in eligible]
        y_score = [float(row["anomaly_score"]) for row in eligible]
        auroc, auprc = compute_auroc_auprc(y_true, y_score)
        return {"auroc": auroc, "auprc": auprc, "n": len(eligible)}
    except ImportError:
        return {"auroc": None, "auprc": None, "n": len(eligible),
                "note": "scikit-learn not installed"}


def _risk_coverage(rows: List[Dict[str, Any]], max_points: int = 50) -> Dict[str, Any]:
    """Selective-classification curve: accept records far from the decision boundary.

    Convention: predict *faulty* when ``anomaly_score > 0``; accept a record when
    ``|anomaly_score| >= margin``.  ``risk`` is the error rate among accepted
    records and ``coverage`` the fraction accepted.
    """
    labeled = [row for row in rows
               if row.get("label") is not None and row.get("anomaly_score") is not None]
    if not labeled:
        return {"points": [], "convention": "predict faulty iff anomaly>0; accept |anomaly|>=margin",
                "n_labeled": 0}
    margins = sorted({abs(float(row["anomaly_score"])) for row in labeled}, reverse=True)
    if len(margins) > max_points:
        step = len(margins) / max_points
        margins = [margins[min(int(i * step), len(margins) - 1)] for i in range(max_points)]
    points = []
    for margin in margins:
        accepted = [row for row in labeled
                    if abs(float(row["anomaly_score"])) >= margin]
        if not accepted:
            continue
        errors = sum(
            (float(row["anomaly_score"]) > 0) != (row["label"] is False)
            for row in accepted
        )
        points.append({
            "margin": round(margin, 8),
            "coverage": len(accepted) / len(labeled),
            "risk": errors / len(accepted),
        })
    return {
        "points": points,
        "convention": "predict faulty iff anomaly>0; accept |anomaly|>=margin",
        "n_labeled": len(labeled),
    }


def _none_reasons(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Counter = Counter()
    for row in rows:
        if row.get("label") is None:
            counts[row.get("none_reason") or "unspecified"] += 1
    return dict(counts.most_common())


def _solver_cost(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_calls = total_behavioral = 0
    total_elapsed = 0.0
    witness_times: List[float] = []
    for row in rows:
        diagnostic = row.get("diagnostic") or {}
        total_calls += int(diagnostic.get("SolverCalls") or 0)
        total_behavioral += int(diagnostic.get("BehavioralSolverCalls") or 0)
        elapsed = float(row.get("elapsed_s") or 0.0)
        total_elapsed += elapsed
        if (row.get("witness") or {}).get("present"):
            witness_times.append(elapsed)
    n = len(rows)
    return {
        "total_solver_calls": total_calls,
        "total_behavioral_solver_calls": total_behavioral,
        "total_elapsed_s": round(total_elapsed, 6),
        "avg_elapsed_s": round(total_elapsed / n, 6) if n else 0.0,
        "mean_witness_time_s": (round(sum(witness_times) / len(witness_times), 6)
                                if witness_times else None),
        "n_witnesses": len(witness_times),
    }


def _mapping_coverage(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = ("MapCoverage", "MatchCoverage", "NumericalMatchCoverage")
    collected: Dict[str, List[float]] = {key: [] for key in keys}
    for row in rows:
        diagnostic = row.get("diagnostic") or {}
        for key in keys:
            value = diagnostic.get(key)
            if isinstance(value, (int, float)) and isfinite(float(value)):
                collected[key].append(float(value))

    def mean(values: List[float]) -> Optional[float]:
        return sum(values) / len(values) if values else None

    return {
        "mean_map_coverage": mean(collected["MapCoverage"]),
        "mean_match_coverage": mean(collected["MatchCoverage"]),
        "mean_numerical_match_coverage": mean(collected["NumericalMatchCoverage"]),
        "n_with_diagnostic": len(collected["MapCoverage"]),
    }


def _clustered_bootstrap(rows: List[Dict[str, Any]], replicates: int,
                         seed: int) -> Dict[str, Any]:
    """Bootstrap whole base instances, preserving correlation among their variants."""
    if replicates <= 0 or not rows:
        return {}
    clusters: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[str(row["base_instance_id"])].append(row)
    cluster_ids = sorted(clusters)
    rng = random.Random(seed)
    samples = defaultdict(list)
    for _ in range(replicates):
        sampled_rows = []
        for cluster_id in rng.choices(cluster_ids, k=len(cluster_ids)):
            sampled_rows.extend(clusters[cluster_id])
        metrics = compute_paper_metrics(
            [row["label"] for row in sampled_rows],
            [row["verdict"] for row in sampled_rows],
        )
        values = {
            "false_alarm_rate": _value(metrics, "false_alarm_rate"),
            "error_recall": _value(metrics, "error_recall"),
            "false_acceptance_rate": _value(metrics, "false_acceptance_rate"),
            "exact_coverage": _value(metrics, "coverage"),
            "numerical_coverage": _value(metrics["numerical_policy"], "coverage"),
        }
        for key, value in values.items():
            if value is not None:
                samples[key].append(value)

    def percentile(values: List[float], probability: float) -> Optional[float]:
        if not values:
            return None
        ordered = sorted(values)
        position = probability * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    return {
        "unit": "base_instance_id",
        "n_clusters": len(cluster_ids),
        "replicates": replicates,
        "seed": seed,
        "intervals": {
            key: {
                "low": percentile(values, 0.025),
                "high": percentile(values, 0.975),
            }
            for key, values in samples.items()
        },
    }


def _value(metric: Dict[str, Any], key: str) -> Optional[float]:
    entry = metric.get(key) or {}
    return entry.get("value") if isinstance(entry, dict) else entry


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def build_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    result = payload["overall"]
    macro = payload.get("macro", {})
    ci = (payload.get("clustered_bootstrap_95ci") or {}).get("intervals", {})
    lines = [
        "# Certified benchmark evaluation",
        "",
        f"- Dataset: `{meta['benchmark']}`",
        f"- Dataset SHA-256: `{meta['benchmark_sha256']}`",
        f"- Git commit: `{meta.get('git_commit') or 'unavailable'}`",
        f"- Git working tree dirty: `{meta.get('git_dirty')}`",
        f"- Method: `{meta['method']}`",
        f"- Split: `{meta['split']}`",
        f"- Contract: `{meta['contract']}`",
        f"- Solver budget: `{meta['solver_budget_s']}s`",
        "- Faulty/non-equivalent is the positive class; abstentions are never coerced.",
        "",
        "| FPR | Error recall | FAR exact | Coverage exact | Coverage numerical | Fault precision | Fault F1 | Unresolved | Unsupported |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| " + " | ".join(
            "n/a" if value is None else f"{value:.4f}"
            for value in (
                _value(result, "false_alarm_rate"),
                _value(result, "error_recall"),
                _value(result, "false_acceptance_rate"),
                _value(result, "coverage"),
                _value(result["numerical_policy"], "coverage"),
                _value(result, "fault_precision"),
                result.get("fault_f1"),
                _value(result, "unresolved_rate"),
                _value(result, "unsupported_rate"),
            )
        ) + " |",
        "",
        "## Macro average across families",
        "",
        "| FPR | Error recall | FAR exact | Coverage exact | Coverage numerical |",
        "|---:|---:|---:|---:|---:|",
        "| " + " | ".join(
            "n/a" if value is None else f"{value:.4f}"
            for value in (
                _value(macro, "false_alarm_rate"),
                _value(macro, "error_recall"),
                _value(macro, "false_acceptance_rate"),
                _value(macro, "coverage"),
                _value(macro, "numerical_coverage"),
            )
        ) + " |",
        "",
        "## Base-instance clustered bootstrap (95% percentile interval)",
        "",
        f"- Replicates: `{(payload.get('clustered_bootstrap_95ci') or {}).get('replicates', 0)}`",
        f"- Clusters: `{(payload.get('clustered_bootstrap_95ci') or {}).get('n_clusters', 0)}`",
    ]
    for key in ("false_alarm_rate", "error_recall", "false_acceptance_rate",
                "exact_coverage", "numerical_coverage"):
        interval = ci.get(key) or {}
        low, high = interval.get("low"), interval.get("high")
        if low is not None and high is not None:
            lines.append(f"- `{key}`: [{low:.4f}, {high:.4f}]")
    lines.extend([
        "- A degenerate interval such as `[0, 0]` only means that this finite sample",
        "  contained no observed error; it is not proof that the population rate is zero.",
    ])
    lines.extend([
        "",
        "## Per family",
        "",
        "| Family | FPR | Error recall | FAR exact | Coverage exact | Coverage numerical |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for family, metrics in payload["per_family"].items():
        values = [
            _value(metrics, "false_alarm_rate"),
            _value(metrics, "error_recall"),
            _value(metrics, "false_acceptance_rate"),
            _value(metrics, "coverage"),
            _value(metrics["numerical_policy"], "coverage"),
        ]
        lines.append(
            f"| {family} | " + " | ".join(
                "n/a" if value is None else f"{value:.4f}" for value in values
            ) + " |"
        )
    fault = payload.get("recall_by_fault_family") or {}
    if fault:
        lines.extend([
            "",
            "## Recall by fault family",
            "",
            "| Fault family | n | detected | Recall |",
            "|---|---:|---:|---:|",
        ])
        for family, entry in fault.items():
            lines.append(
                f"| {family} | {entry['n']} | {entry['detected']} | "
                f"{_fmt(_value(entry, 'error_recall'))} |"
            )
    localization = payload.get("localization") or {}
    if localization.get("with_counterexample"):
        lines.extend([
            "",
            "## Component localization (EquiCEval witnesses)",
            "",
            f"- Faults with an independent counterexample: `{localization['with_counterexample']}`",
            f"- Top-1 localization: `{_fmt(_value(localization, 'top1'))}`",
            f"- Top-3 localization: `{_fmt(_value(localization, 'top3'))}`",
            f"- Witness validity (replayed additionally by the runner): "
            f"`{_fmt(_value(payload.get('witness_validity') or {}, 'value'))}`",
            "",
            "| Fault family | n | Top-1 | Top-3 |",
            "|---|---:|---:|---:|",
        ])
        for family, entry in (localization.get("per_fault_family") or {}).items():
            lines.append(
                f"| {family} | {entry['n']} | {_fmt(_value(entry, 'top1'))} | "
                f"{_fmt(_value(entry, 'top3'))} |"
            )
    lofo = payload.get("leave_one_family_out") or {}
    if lofo:
        lines.extend([
            "",
            "## Leave-one-family-out",
            "",
            "| Held-out family | n held out | FPR | Error recall |",
            "|---|---:|---:|---:|",
        ])
        for family, metrics in lofo.items():
            lines.append(
                f"| {family} | {metrics['n_held_out']} | "
                f"{_fmt(_value(metrics, 'false_alarm_rate'))} | "
                f"{_fmt(_value(metrics, 'error_recall'))} |"
            )
    anomaly = payload.get("anomaly") or {}
    if anomaly.get("n"):
        lines.extend([
            "",
            "## Continuous anomaly (descriptive)",
            "",
            f"- AUROC: `{_fmt(anomaly.get('auroc'))}`  AUPRC: `{_fmt(anomaly.get('auprc'))}` "
            f"(n={anomaly['n']})",
        ])
    risk_coverage = payload.get("risk_coverage") or {}
    if risk_coverage.get("points"):
        lines.extend([
            "",
            "## Risk--coverage (selective)",
            "",
            f"- Convention: {risk_coverage.get('convention')}",
            "",
            "| margin | coverage | risk |",
            "|---:|---:|---:|",
        ])
        for point in risk_coverage["points"][:20]:
            lines.append(
                f"| {point['margin']:.4g} | {point['coverage']:.4f} | {point['risk']:.4f} |"
            )
    none_reasons = payload.get("none_reasons") or {}
    if none_reasons:
        lines.extend(["", "## None by reason", "", "| Reason | n |", "|---|---:|"])
        for reason, count in none_reasons.items():
            lines.append(f"| {reason} | {count} |")
    cost = payload.get("solver_cost") or {}
    if cost:
        lines.extend([
            "",
            "## Cost",
            "",
            f"- Total solver calls: `{cost.get('total_solver_calls')}` "
            f"(behavioral `{cost.get('total_behavioral_solver_calls')}`)",
            f"- Total time: `{cost.get('total_elapsed_s')}s`, average `{cost.get('avg_elapsed_s')}s`",
            f"- Mean time among records with a witness: `{cost.get('mean_witness_time_s')}`",
        ])
    mapping = payload.get("mapping_coverage") or {}
    if mapping.get("n_with_diagnostic"):
        lines.extend([
            "",
            "## Mapping coverage (EquiCEval diagnostics)",
            "",
            f"- Mean MapCoverage: `{_fmt(mapping.get('mean_map_coverage'))}`",
            f"- Mean MatchCoverage: `{_fmt(mapping.get('mean_match_coverage'))}`",
            f"- Mean NumericalMatchCoverage: `{_fmt(mapping.get('mean_numerical_match_coverage'))}`",
        ])
    lines.append("")
    return "\n".join(lines)


def build_comparison_markdown(payload: Dict[str, Any]) -> str:
    meta = payload["meta"]
    methods = payload["methods"]
    lines = [
        "# Certified benchmark — method comparison",
        "",
        f"- Dataset: `{meta['benchmark']}`",
        f"- Dataset SHA-256: `{meta['benchmark_sha256']}`",
        f"- Git commit: `{meta.get('git_commit') or 'unavailable'}`",
        f"- Git working tree dirty: `{meta.get('git_dirty')}`",
        f"- Split: `{meta['split']}`",
        f"- Contract: `{meta['contract']}`",
        f"- Solver budget: `{meta['solver_budget_s']}s`",
        "- Faulty/non-equivalent is the positive class; abstentions are never coerced.",
        "",
        "| Method | FPR | Error recall | FAR exact | Coverage exact | Coverage numerical | Unresolved |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, result in methods.items():
        metrics = result["overall"]
        lines.append(
            f"| {method} | " + " | ".join(_fmt(value) for value in (
                _value(metrics, "false_alarm_rate"),
                _value(metrics, "error_recall"),
                _value(metrics, "false_acceptance_rate"),
                _value(metrics, "coverage"),
                _value(metrics["numerical_policy"], "coverage"),
                _value(metrics, "unresolved_rate"),
            )) + " |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path,
                        default=Path("data/certified_multi_instance_v1.json"))
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--families", nargs="*", default=[],
                        help="Optional family filter; useful for checkpointed long MILP runs")
    parser.add_argument("--method", choices=METHODS, default="equiceval")
    parser.add_argument("--all-methods", action="store_true",
                        help="Run every registered method on the same records and emit a "
                             "comparison table (E1/E2 across methods)")
    parser.add_argument("--leave-one-family-out", action="store_true",
                        help="Recompute metrics holding out each problem family in turn")
    parser.add_argument("--contract", choices=SUPPORTED_CONTRACTS,
                        default="feasible_set_and_objective_affine")
    parser.add_argument("--solver-budget", type=float, default=30.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261004)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--allow-unverified-labels", action="store_true",
                        help="Debug only: permit construction labels without oracle evidence")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.output.exists() or (args.report and args.report.exists()):
        parser.error("Output already exists; choose a new path to preserve the audit trail")
    if not args.benchmark.exists():
        parser.error(f"Benchmark not found: {args.benchmark}")
    if args.solver_budget <= 0:
        parser.error("--solver-budget must be positive")
    if args.bootstrap_replicates < 0:
        parser.error("--bootstrap-replicates must be non-negative")

    raw = json.loads(args.benchmark.read_text())
    records = _records_for_split(raw, args.split)
    if args.families:
        wanted = set(args.families)
        records = [
            record for record in records
            if (record.get("base_problem_name") or record.get("family")) in wanted
        ]
        if not records:
            parser.error(f"No records match --families {sorted(wanted)}")
    _validate_labels(records, args.allow_unverified_labels)
    methods = list(METHODS) if args.all_methods else [args.method]
    print(f"Evaluating {len(records)} records: method={'all' if args.all_methods else args.method}, "
          f"split={args.split}")
    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": str(args.benchmark),
        "benchmark_sha256": _sha256(args.benchmark),
        "benchmark_version": raw.get("version"),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "split": args.split,
        "method": "all" if args.all_methods else args.method,
        "families": sorted(set(args.families)) if args.families else "all_in_split",
        "contract": args.contract,
        "solver_budget_s": args.solver_budget,
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "positive_class": "faulty_non_equivalent",
        "abstention_policy": "preserve_unresolved_and_unsupported",
    }
    results = {}
    for method in methods:
        results[method] = evaluate(
            records, method, args.contract, args.solver_budget,
            verbose=not args.quiet and not args.all_methods,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            leave_one_family_out=args.leave_one_family_out,
        )
    if args.all_methods:
        payload = {"meta": meta, "methods": results}
    else:
        payload = {"meta": meta, **results[args.method]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            build_comparison_markdown(payload) if args.all_methods
            else build_markdown(payload)
        )

    if args.all_methods:
        print("method        FPR      Recall   FAR      Coverage(exact/num)  Unresolved")
        for method in methods:
            metrics = results[method]["overall"]
            print("  {name:12s} {fpr}  {recall}  {far}  {cov_exact}/{cov_num}  {unres}".format(
                name=method,
                fpr=_fmt(_value(metrics, "false_alarm_rate")),
                recall=_fmt(_value(metrics, "error_recall")),
                far=_fmt(_value(metrics, "false_acceptance_rate")),
                cov_exact=_fmt(_value(metrics, "coverage")),
                cov_num=_fmt(_value(metrics["numerical_policy"], "coverage")),
                unres=_fmt(_value(metrics, "unresolved_rate")),
            ))
        return

    metrics = payload["overall"]
    print(
        "FPR={fpr} Recall={recall} FAR={far} CoverageExact={coverage} "
        "CoverageNumerical={coverage_numerical} "
        "Unresolved={unresolved} elapsed={elapsed:.2f}s".format(
            fpr=_value(metrics, "false_alarm_rate"),
            recall=_value(metrics, "error_recall"),
            far=_value(metrics, "false_acceptance_rate"),
            coverage=_value(metrics, "coverage"),
            coverage_numerical=_value(metrics["numerical_policy"], "coverage"),
            unresolved=_value(metrics, "unresolved_rate"),
            elapsed=payload["total_elapsed_s"],
        )
    )


if __name__ == "__main__":
    main()
