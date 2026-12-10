"""Run EquiCEval (tier 1) on the EquivaFormulation dataset (EquivaMap, ICML 2025).

This is the object-level pipeline applied to a third-party equivalence-checking
dataset. Paper metrics require an independently verified relabel file for the
selected contract. Published quasi-Karp transformation labels may be used only
for an explicitly requested diagnostic run.

Data source (pinned, non-commercial license -- read ``SOURCE`` before
publishing): https://huggingface.co/datasets/humainlab/EquivaFormulation

Usage::

    # small smoke test (one instance) on the argument-preserving contract
    PYTHONPATH=. .venv/bin/python -m experiments.run_equivaformulation \\
        --data-root external/EquivaFormulation/sample-data-easy \\
        --relabeled-labels data/equiva_affine_labels_v2_safe.json \\
        --contract feasible_set_and_objective_affine --limit 20 \\
        --budgets 1 --modes certificates \\
        --output output/equiva_$(date +%s).json

Nothing is overwritten: ``--output`` must not exist.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.run_verified_evaluation import run
from src.benchmark.analysis import (
    RobustStatsCalculator,
    bonferroni_level,
    compute_auroc_auprc,
    compute_localization_accuracy,
    cost_profiling_by_size,
    leave_one_family_out_metrics,
    paired_difference_ci,
)
from src.benchmark.baselines import build_baselines
from src.benchmark.equivaformulation import SOURCE, build_records, file_sha256, summary
from src.benchmark.independent_oracle import independent_label
from src.benchmark.verified_evaluation import ir_from_dict
from src.benchmark.witness_metrics import witness_metrics
from src.equiceval.canonical_ir import build_projection_certificate
from src.equiceval.contracts import (
    OBJECTIVE_AFFINE,
    OBJECTIVE_VALUE,
    PRIMARY_EQUIVAFORMULATION_CONTRACT,
    SUPPORTED_CONTRACTS,
)
from src.equiceval.metrics import verification_metrics
from src.equiceval.precheck import BoundStatus, FeasStatus, ModelPreChecker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "external" / "EquivaFormulation" / "sample-data-easy"
BASELINE_MODES = ("refform", "strong")
_FAULT_TOL = 1e-9

# Reason codes for the reference-acceptance filter (upgrade paper §1049-1055:
# a problem is admitted only if it has a feasible solution and a trustworthy
# solver status; an unbounded domain is allowed but only with a declared
# bounded test box, handled separately).
REFERENCE_EXCLUSION_CODES = (
    "reference_out_of_scope",
    "reference_infeasible",
    "reference_solver_unknown",
)


def filter_records_by_reference(records, solver_time_limit: float = 1.0):
    """Drop records whose reference fails the §1049-1055 admission criteria.

    Returns ``(kept, excluded, funnel)`` where ``funnel`` records the counts at
    every filtering step (initial -> excluded by reason -> final), as required
    by §1061 ("báo số lượng ... qua từng bước lọc, không chỉ báo số cuối").
    Domain-unbounded references are kept (a bounded test box is a separate
    concern) but counted for transparency.
    """
    checker = ModelPreChecker(solver_time_limit=solver_time_limit)
    kept, excluded = [], []
    domain_unbounded = 0
    for record in records:
        reference = ir_from_dict(record["raw_reference_ir"])
        if reference.unsupported_scope_features():
            excluded.append({"record_id": record["record_id"],
                             "reason": "reference_out_of_scope"})
            continue
        feasible, _, _ = checker.check_feasibility(reference)
        if feasible == FeasStatus.INFEASIBLE:
            excluded.append({"record_id": record["record_id"],
                             "reason": "reference_infeasible"})
            continue
        if feasible != FeasStatus.FEASIBLE:
            excluded.append({"record_id": record["record_id"],
                             "reason": "reference_solver_unknown"})
            continue
        bounded, _, _ = checker.check_boundedness(reference)
        if bounded == BoundStatus.DOMAIN_UNBOUNDED:
            domain_unbounded += 1
        kept.append(record)
    by_reason = {code: sum(1 for e in excluded if e["reason"] == code)
                 for code in REFERENCE_EXCLUSION_CODES}
    funnel = {
        "initial": len(records),
        "excluded": len(excluded),
        "final": len(kept),
        "by_reason": by_reason,
        "domain_unbounded_kept": domain_unbounded,
        "excluded_records": [e["record_id"] for e in excluded],
    }
    return kept, excluded, funnel


def stratified_limit(records, limit: int, seed: int = 42):
    """Take a subset that preserves the dataset's equivalent/faulty ratio.

    The archive is roughly 2:1 equivalent:non-equivalent; a 50/50 split would
    distort the overall unresolved/cost rates even though per-class FPR/recall
    are unaffected. Counts are rounded down and the larger class absorbs the
    remainder so the subset is exactly ``limit`` records when possible.
    """
    if not limit or limit >= len(records):
        return records
    equivalent = [r for r in records if r["is_semantically_equivalent"]]
    faulty = [r for r in records if not r["is_semantically_equivalent"]]
    total = len(records)
    n_equivalent = min(len(equivalent), max(1, round(limit * len(equivalent) / total)))
    n_faulty = min(len(faulty), max(0, limit - n_equivalent))
    # If one class was exhausted, top up from the other to reach the limit.
    if n_equivalent + n_faulty < limit:
        n_equivalent = min(len(equivalent), limit - n_faulty)
    rng = random.Random(seed)
    rng.shuffle(equivalent)
    rng.shuffle(faulty)
    picked = equivalent[:n_equivalent] + faulty[:n_faulty]
    rng.shuffle(picked)
    return picked


def _rate(value):
    return value.get("value") if isinstance(value, dict) else value


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fmt_ci(ci, digits=3):
    return "n/a" if not ci else f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _verdict_by_suffix(results, mode=None):
    """Count verdicts per variation suffix, for the most informative mode.

    Prefers ``certificates`` (the default reporting mode) so the table reflects
    the certificate-backed verdicts rather than the bare directional probes.
    """
    if not results:
        return {}
    modes = [row["mode"] for row in results]
    chosen = mode or ("certificates" if "certificates" in modes else modes[0])
    table = {}
    for row in results:
        if row["mode"] != chosen:
            continue
        suffix = (row.get("input") or {}).get("variation_suffix", "?")
        label = row.get("label")
        entry = table.setdefault(suffix, {
            "equivalent": bool(label), "verdicts": {}})
        verdict = (row.get("diagnostic") or {}).get("verdict", "unknown")
        entry["verdicts"][verdict] = entry["verdicts"].get(verdict, 0) + 1
    return table


def _baseline_verdict(score: float) -> str:
    return "disproved" if score > _FAULT_TOL else "certified"


def aligned_baseline_pair(record):
    """Reference/candidate IRs aligned with the *published* variable mapping.

    Gives the Refai-Ahmed baseline the same *safe adapter output* and verified
    one-to-one correspondence that EquiCEval receives. This is a
    mapping-aligned baseline, not the unmodified original-paper baseline.
    Without a verified mapping, the processed pair is returned unchanged.
    """
    ref = ir_from_dict(record["reference_ir"])
    cand = ir_from_dict(record["candidate_ir"])
    substitutions = record.get("provided_substitutions") or {}
    certificate = build_projection_certificate(ref, cand, substitutions)
    if not certificate.is_verified:
        return ref, cand
    mapping = {}
    for cand_name, spec in substitutions.items():
        coeffs = (spec or {}).get("coeffs") or {}
        if len(coeffs) == 1 and (spec or {}).get("constant", 0.0) == 0.0:
            ref_name, scale = next(iter(coeffs.items()))
            if scale:
                mapping[cand_name] = (ref_name, float(scale))
    if mapping:
        renamed = _rename_candidate_ir(cand, mapping)
        if renamed is not None:
            return ref, renamed
    return ref, cand


def _rename_candidate_ir(cand_ir, mapping):
    """Rename/scale candidate variables into the reference space.

    ``mapping[cand] = (ref, scale)`` means ``candidate_var = scale * reference_var``.
    Returns ``None`` if two candidate variables collide on one reference variable.
    """
    from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR, CanonicalVariable

    variables = {}
    for name, var in cand_ir.variables.items():
        if name not in mapping:
            variables[name] = var
            continue
        ref_name, scale = mapping[name]
        if ref_name in variables:
            return None
        low, high = var.lower_bound, var.upper_bound
        if scale > 0:
            new_low, new_high = low / scale, high / scale
        else:
            new_low, new_high = high / scale, low / scale
        variables[ref_name] = CanonicalVariable(
            name=ref_name, var_type=var.var_type,
            lower_bound=new_low, upper_bound=new_high)

    def remap(coeffs):
        out = {}
        for var_name, coeff in coeffs.items():
            if var_name in mapping:
                ref_name, scale = mapping[var_name]
                out[ref_name] = out.get(ref_name, 0.0) + coeff * scale
            else:
                out[var_name] = out.get(var_name, 0.0) + coeff
        return {k: v for k, v in out.items() if v != 0}

    constraints = [CanonicalConstraint(c.name, remap(c.coeffs), c.constant, c.sense)
                   for c in cand_ir.constraints]
    return CanonicalIR(cand_ir.problem_name, variables, constraints,
                       cand_ir.objective_sense, remap(cand_ir.objective_coeffs),
                       cand_ir.objective_constant, metadata=dict(cand_ir.metadata))


def score_baselines(records, modes=BASELINE_MODES, aligned=False):
    """Run each baseline on the reference/candidate pair.

    ``aligned=False`` (default) uses the *raw* pair, as an external tool would
    see it. ``aligned=True`` gives the baseline the published variable mapping
    (see ``aligned_baseline_pair``) so the comparison with EquiCEval is not
    confounded by a different input correspondence (§1184-1185).
    """
    evaluated = build_baselines(modes)
    out = {}
    for record in records:
        ref, cand = (aligned_baseline_pair(record) if aligned
                     else (ir_from_dict(record["raw_reference_ir"]),
                           ir_from_dict(record["raw_candidate_ir"])))
        out[record["record_id"]] = {
            mode: {"score": result.score, "verdict": result.verdict,
                   "details": result.details}
            for mode in modes
            for result in [evaluated[mode].evaluate(ref, cand)]
        }
    return out


def _cluster_ci(rows, indicator):
    if not rows:
        return None
    values = [float(indicator(r)) for r in rows]
    clusters = [r["family"] or "unknown" for r in rows]
    if len(set(clusters)) < 2:
        return None
    low, high = RobustStatsCalculator.clustered_bootstrap_ci(values, clusters)
    return [low, high]


# Verdicts that actually decide the pair. ``unresolved``/``unsupported`` carry
# no decision and must not be scored as "not faulty": replacing them by 0 is
# exactly what paper §8.2 forbids. They are excluded from AUROC/AUPRC and the
# coverage of the resulting subset is reported instead.
_DECISIVE_VERDICTS = frozenset({"certified", "within_tolerance", "disproved", "within_scope"})


def _auroc(rows, score_key, exclude=None):
    labeled = [r for r in rows if r["label"] is not None]
    if exclude is not None:
        eligible = [r for r in labeled if not exclude(r)]
    else:
        eligible = labeled
    y_true = [0 if r["label"] else 1 for r in eligible]
    y_score = [score_key(r) for r in eligible]
    if len(set(y_true)) < 2:
        return None, None, len(eligible)
    auroc, auprc = compute_auroc_auprc(y_true, y_score)
    return ((None if math.isnan(auroc) else auroc),
            (None if math.isnan(auprc) else auprc), len(eligible))


def _anomaly_score(diagnostic):
    """Continuous ``higher = more faulty`` score for AUROC/AUPRC.

    Pre-registered as ``max(Delta_right, Delta_left, Delta_f)``: the largest
    directed discrepancy the solver found. Mapping/row coverage is *explanatory*
    and is deliberately not mixed in (paper §8.2 lists it separately), so a
    certified pair with unmatched-but-redundant rows is not scored as faulty.
    """
    def finite(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if math.isfinite(value) else None
    values = [finite(diagnostic.get(k)) for k in ("Delta_right", "Delta_left", "Delta_f")]
    values = [v for v in values if v is not None]
    return float(max(values)) if values else 0.0


def _budget_stats(rows):
    """Aggregate shared-budget cost fields reported per pair (paper §8.3)."""
    budget = [(r["diagnostic"].get("budget") or {}) for r in rows]
    calls = [b.get("solver_calls", 0) for b in budget]
    elapsed = [b.get("elapsed_seconds", 0.0) for b in budget]
    timeout = sum(
        1 for r in rows
        if any(c.get("status") == "Timeout"
               for c in (r["diagnostic"].get("budget") or {}).get("calls", [])))
    return {
        "total_solver_calls": int(sum(calls)),
        "mean_solver_calls": float(np.mean(calls)) if calls else 0.0,
        "mean_elapsed_s": float(np.mean(elapsed)) if elapsed else 0.0,
        "timeout_records": timeout,
        "timeout_rate": (timeout / len(rows)) if rows else None,
        "cost_by_size": cost_profiling_by_size([
            {"size": r.get("candidate_size", 0) or 0,
             "solver_calls": (r["diagnostic"].get("budget") or {}).get("solver_calls", 0)}
            for r in rows]),
    }


def map_coverage_by_suffix(results):
    """Mean mapping/row coverage and verdict counts per transformation suffix.

    Makes the ``_j`` failure mode explicit instead of silently counting it as a
    miss: a mapping-failure pair must still appear in the coverage report
    (paper §7.6).
    """
    rows = [r for r in results if r["mode"] == results[0]["mode"]] if results else []
    table: dict = {}
    for row in rows:
        suffix = (row.get("input") or {}).get("variation_suffix", "?")
        d = row["diagnostic"]
        entry = table.setdefault(suffix, {
            "equivalent": bool(row.get("label")),
            "n": 0, "var_match": [], "con_match": [], "map_coverage": [],
            "match_coverage": [], "verdicts": {}, "unresolved": 0, "unsupported": 0,
        })
        entry["n"] += 1
        verdict = d.get("verdict", "unknown")
        entry["verdicts"][verdict] = entry["verdicts"].get(verdict, 0) + 1
        if verdict in ("unresolved", "unsupported"):
            entry["unresolved"] += 1
        if verdict == "unsupported":
            entry["unsupported"] += 1
        for key, field in (("var_match", "VarMatch"), ("con_match", "ConMatch"),
                           ("map_coverage", "MapCoverage"), ("match_coverage", "MatchCoverage")):
            value = d.get(field)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                entry[key].append(float(value))
    for entry in table.values():
        for key in ("var_match", "con_match", "map_coverage", "match_coverage"):
            values = entry.pop(key)
            entry[f"mean_{key}"] = float(np.mean(values)) if values else None
    return table


def label_audit(results, records, contract=PRIMARY_EQUIVAFORMULATION_CONTRACT):
    """Separate dataset-label conflicts from genuine evaluator errors.

    Two independent checks per disagreement:

    * label ``True`` but EquiCEval ``disproved`` with an independently re-verified
      witness: the published transformation is contradicted by an exact point,
      so the dataset label is wrong for this instance (label conflict).
    * label ``False`` but EquiCEval certifies: run the *independent* instance
      oracle on the raw models. If it also finds the pair equivalent, the label
      is formulation-level while EquiCEval is instance-level (granularity gap);
      otherwise it is a genuine false acceptance.

    Returns per-record annotations plus the three id lists. The dataset label is
    never changed; adjusted rates are always reported next to the raw ones.
    """
    by_id = {r["record_id"]: r for r in records}
    rows = [r for r in results if r["mode"] == results[0]["mode"]] if results else []
    conflicts, granularity, false_accept, unverifiable = [], [], [], []
    for row in rows:
        row["label_audit"] = None
        if row.get("label") is None:
            continue
        verdict = row["diagnostic"]["verdict"]
        witness = row.get("witness") or {}
        if row["label"] is True and verdict == "disproved":
            if witness.get("valid"):
                row["label_audit"] = "label_conflict"
                conflicts.append(row["record_id"])
        elif row["label"] is False and verdict in ("certified", "within_tolerance", "within_scope"):
            record = by_id.get(row["record_id"], {})
            try:
                ref = ir_from_dict(record["raw_reference_ir"])
                cand = ir_from_dict(record["raw_candidate_ir"])
                instance_label, evidence = independent_label(ref, cand, contract)
            except (KeyError, ValueError, TypeError):
                instance_label, evidence = None, None
            if instance_label is True:
                row["label_audit"] = "label_granularity"
                granularity.append({"record_id": row["record_id"],
                                    "method": (evidence or {}).get("method")})
            elif instance_label is False:
                row["label_audit"] = "false_acceptance"
                false_accept.append(row["record_id"])
            else:
                row["label_audit"] = "unverified_false_acceptance"
                unverifiable.append(row["record_id"])
    return {
        "label_conflicts": conflicts,
        "label_granularity": granularity,
        "false_acceptances": false_accept,
        "unverified_false_acceptances": unverifiable,
    }


def baseline_comparison(results, baselines, modes=BASELINE_MODES, subgroup="overall",
                        selector=None):
    """FPR/Recall/AUROC/AUPRC per method plus paired-difference CIs.

    ``selector`` optionally restricts the rows to a stratum (e.g. equivalent
    suffixes or over-constraining ``_l``) so the comparison is reported on the
    subsets the research questions target.
    """
    rows = [r for r in results if r["mode"] == results[0]["mode"]]
    if selector is not None:
        rows = [r for r in rows if selector(r)]
    rows = [r for r in rows if r["label"] is not None]
    if not rows:
        return {"subgroup": subgroup, "n": 0}

    def _eq_flag(r):
        return 1.0 if (r["diagnostic"].get("verdict") == "disproved") else 0.0

    def _base_flag(r, mode):
        entry = baselines.get(r["record_id"], {}).get(mode, {})
        verdict = entry.get("verdict") or _baseline_verdict(entry.get("score", 0.0))
        return 1.0 if verdict == "disproved" else 0.0

    labels = [r["label"] for r in rows]
    # Rows whose dataset label is itself contradicted by a verified witness
    # (label conflict) or that are equivalent at instance level despite a
    # formulation-level "non-equivalent" label (granularity gap) must not count
    # against any checker. Raw rates are always kept next to the adjusted ones.
    adjusted_labels = [
        None if r.get("label_audit") in ("label_conflict", "label_granularity") else r["label"]
        for r in rows
    ]
    eq_rows = [r for r in rows if r["label"] is True]
    mut_rows = [r for r in rows if r["label"] is False]
    clusters = [r["family"] or "unknown" for r in rows]

    eq_verdicts = [r["diagnostic"]["verdict"] for r in rows]
    raw_metrics = verification_metrics(labels, eq_verdicts)
    adjusted_metrics = verification_metrics(adjusted_labels, eq_verdicts)

    auroc, auprc, auroc_n = _auroc(
        rows, lambda r: _anomaly_score(r["diagnostic"]),
        exclude=lambda r: r["diagnostic"]["verdict"] not in _DECISIVE_VERDICTS)

    localization_rows = [r["localization"] for r in rows if r.get("localization")]
    localization_top1 = (
        compute_localization_accuracy(
            [x["true"] for x in localization_rows],
            [x["predicted"] for x in localization_rows])
        if localization_rows else None)

    def _mean(field):
        vals = [r["diagnostic"].get(field) for r in rows]
        vals = [float(v) for v in vals
                if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return float(np.mean(vals)) if vals else None

    decisive = [r for r in rows
                if r["diagnostic"]["verdict"] in _DECISIVE_VERDICTS and r["label"] is not None]
    rho = tau = None
    if len(decisive) >= 3:
        rho, tau = RobustStatsCalculator.compute_rank_correlations(
            [_anomaly_score(r["diagnostic"]) for r in decisive],
            [1.0 if r["label"] is False else 0.0 for r in decisive])
        if math.isnan(rho):
            rho = None
        if math.isnan(tau):
            tau = None

    entry = {
        "subgroup": subgroup,
        "n": len(rows),
        "n_equivalent": len(eq_rows),
        "n_non_equivalent": len(mut_rows),
        "label_audit": {
            "equivalent_disproved": len([r for r in eq_rows
                                         if r["diagnostic"]["verdict"] == "disproved"]),
            "equivalent_label_conflicts": len([r for r in rows
                                               if r.get("label_audit") == "label_conflict"]),
            "non_equivalent_instance_equivalent": len([r for r in rows
                                                       if r.get("label_audit") == "label_granularity"]),
            "false_acceptances": len([r for r in rows
                                      if r.get("label_audit") == "false_acceptance"]),
            "unverified_false_acceptances": len([r for r in rows
                                                 if r.get("label_audit") == "unverified_false_acceptance"]),
        },
        "equiceval": {
            "false_alarm_rate": _rate(raw_metrics["false_alarm_rate"]),
            "false_alarm_rate_adjusted": _rate(adjusted_metrics["false_alarm_rate"]),
            "error_recall": _rate(raw_metrics["error_recall"]),
            "error_recall_adjusted": _rate(adjusted_metrics["error_recall"]),
            "false_acceptance_rate": _rate(raw_metrics["false_acceptance_rate"]),
            "equivalent_confirmation_rate": _rate(raw_metrics["equivalent_confirmation_rate"]),
            "auroc": auroc,
            "auprc": auprc,
            "auroc_n": auroc_n,
            "unresolved_rate": _rate(raw_metrics["unresolved_rate"]),
            "unsupported_rate": _rate(raw_metrics["unsupported_rate"]),
            "witness": {
                **witness_metrics(rows),
                # Dataset labels carry no independent counterexample, so
                # ``fault_kind`` is unset; define coverage directly over the
                # non-equivalent-labelled pairs (paper §8.2).
                "coverage_vs_non_equivalent": {
                    "numerator": len([r for r in mut_rows
                                      if (r.get("witness") or {}).get("valid")]),
                    "denominator": len(mut_rows),
                    "value": (len([r for r in mut_rows
                                   if (r.get("witness") or {}).get("valid")]) / len(mut_rows))
                             if mut_rows else None,
                },
            },
            "localization_top1": {"value": localization_top1, "n": len(localization_rows)},
            "map_coverage": {
                "mean_var_match": _mean("VarMatch"),
                "mean_con_match": _mean("ConMatch"),
                "mean_map_coverage": _mean("MapCoverage"),
                "mean_match_coverage": _mean("MatchCoverage"),
            },
            "cost": _budget_stats(rows),
            "leave_one_family_out": leave_one_family_out_metrics(labels, eq_verdicts, clusters),
            "rank_correlations": {"spearman_anomaly_vs_label": rho,
                                  "kendall_anomaly_vs_label": tau,
                                  "n": len(decisive)},
        },
        "baselines": {},
        "paired_diff": {},
    }
    adj_level = bonferroni_level(2 * max(len(modes), 1))
    for mode in modes:
        b_scores = [baselines.get(r["record_id"], {}).get(mode, {}).get("score", 0.0)
                    for r in rows]
        b_verdicts = [_baseline_verdict(s) for s in b_scores]
        b_raw = verification_metrics(labels, b_verdicts)
        b_adj = verification_metrics(adjusted_labels, b_verdicts)
        b_auroc, b_auprc, b_auroc_n = _auroc(
            rows, lambda r, m=mode: baselines.get(r["record_id"], {}).get(m, {}).get("score", 0.0))
        entry["baselines"][mode] = {
            "false_alarm_rate": _rate(b_raw["false_alarm_rate"]),
            "false_alarm_rate_adjusted": _rate(b_adj["false_alarm_rate"]),
            "error_recall": _rate(b_raw["error_recall"]),
            "error_recall_adjusted": _rate(b_adj["error_recall"]),
            "unresolved_rate": None,
            "auroc": b_auroc,
            "auprc": b_auprc,
            "auroc_n": b_auroc_n,
            "false_alarm_ci": _cluster_ci(eq_rows, lambda r, m=mode: _base_flag(r, m) == 1.0),
            "error_recall_ci": _cluster_ci(mut_rows, lambda r, m=mode: _base_flag(r, m) == 1.0),
        }
        entry["paired_diff"][mode] = {}
        for name, subset in (("false_alarm_rate", eq_rows), ("error_recall", mut_rows)):
            if not subset:
                entry["paired_diff"][mode][name] = None
                continue
            values_a = [_eq_flag(r) for r in subset]
            values_b = [_base_flag(r, mode) for r in subset]
            sub_clusters = [r["family"] or "unknown" for r in subset]
            base = paired_difference_ci(values_a, values_b, sub_clusters)
            adjusted = paired_difference_ci(values_a, values_b, sub_clusters, ci_level=adj_level)
            entry["paired_diff"][mode][name] = {
                **base,
                "adjusted_ci_lower": adjusted["ci_lower"],
                "adjusted_ci_upper": adjusted["ci_upper"],
                "adjusted_ci_level": adj_level,
            }
    return entry


def _suffix_of(row):
    return (row.get("input") or {}).get("variation_suffix")


def stratified_comparison(results, baselines, modes=BASELINE_MODES):
    """Overall + the target strata the research questions name explicitly.

    Besides Group A (all equivalent variants) and Group B (``_l``), the two
    canonical false-penalisation sources (``_e`` redundant rows, ``_i`` objective
    rescale) and the ``_j`` mapping-failure stratum are reported separately.
    """
    return {
        "overall": baseline_comparison(results, baselines, modes, "overall"),
        "equivalent_variants": baseline_comparison(
            results, baselines, modes, "equivalent_variants",
            selector=lambda r: _suffix_of(r) in frozenset("defghi")),
        "add_valid_inequalities_e": baseline_comparison(
            results, baselines, modes, "add_valid_inequalities_e",
            selector=lambda r: _suffix_of(r) == "e"),
        "rescale_objective_i": baseline_comparison(
            results, baselines, modes, "rescale_objective_i",
            selector=lambda r: _suffix_of(r) == "i"),
        "dropped_constraint_l": baseline_comparison(
            results, baselines, modes, "dropped_constraint_l",
            selector=lambda r: _suffix_of(r) == "l"),
        "random_unrelated_j": baseline_comparison(
            results, baselines, modes, "random_unrelated_j",
            selector=lambda r: _suffix_of(r) == "j"),
    }


def ablation_table(records, contract, *, seconds=1.0, safety_box_bound=None,
                   baseline_metrics=None):
    """§1307 one-component-off table using the switches the engine exposes.

    ``AblationRunner`` (``src/benchmark/ablation.py``) is legacy and calls an
    ``ablate=`` argument the evaluator does not implement, so we ablate with the
    real knobs: contextual implication (context matching), group matching and
    the verification mode (direct probes vs certificates vs early stop).
    ``baseline_metrics`` reuses the main run's row so the baseline is not
    re-evaluated (a warm solver cache can otherwise shift borderline verdicts).
    """
    configs = {
        "no_context_matching": dict(mode="certificates", context_matching=False,
                                    group_matching=False),
        "group_matching": dict(mode="certificates", context_matching=True,
                               group_matching=True),
        "direct_only": dict(mode="direct_only", context_matching=True, group_matching=False),
        "early_stop": dict(mode="early_stop", context_matching=True, group_matching=False),
    }
    table = {}
    if baseline_metrics is not None:
        table["baseline"] = dict(baseline_metrics, mode="certificates",
                                 context_matching=True, group_matching=False)
    for name, config in configs.items():
        report = run(records, [seconds], contract, [config["mode"]],
                     context_matching=config["context_matching"],
                     group_matching=config["group_matching"],
                     safety_box_bound=safety_box_bound, use_record_labels=True)
        exact = report["summaries"][0]["exact_acceptance"]
        table[name] = {
            "mode": config["mode"],
            "context_matching": config["context_matching"],
            "group_matching": config["group_matching"],
            "fpr": _rate(exact["false_alarm_rate"]),
            "recall": _rate(exact["error_recall"]),
            "unresolved": _rate(exact["unresolved_rate"]),
            "unsupported": _rate(exact["unsupported_rate"]),
            "verdicts": exact["verdict_counts"],
        }
    return table


def baseline_threshold_analysis(records, baselines, mode="refform", *, seed=42,
                                selection_fraction=0.5):
    """§1188-1192: fix the baseline decision rule on a selection split, report
    sensitivity on the held-out split. Families (all variants of one instance)
    stay in a single split (§1026)."""
    labeled = [r for r in records if r["is_semantically_equivalent"] is not None]
    if not labeled:
        return None

    def score(record):
        return baselines.get(record["record_id"], {}).get(mode, {}).get("score", 0.0)

    families = sorted({r["source_instance_id"] for r in labeled})
    rng = random.Random(seed)
    rng.shuffle(families)
    n_selection = max(1, round(len(families) * selection_fraction))
    selection_families = set(families[:n_selection])
    selection = [r for r in labeled if r["source_instance_id"] in selection_families]
    test = [r for r in labeled if r["source_instance_id"] not in selection_families]

    def metrics(rows, threshold):
        eq = [r for r in rows if r["is_semantically_equivalent"] is True]
        neq = [r for r in rows if r["is_semantically_equivalent"] is False]
        false_alarms = sum(1 for r in eq if score(r) > threshold)
        true_pos = sum(1 for r in neq if score(r) > threshold)
        return {
            "n_equivalent": len(eq), "n_non_equivalent": len(neq),
            "false_alarms": false_alarms, "true_positives": true_pos,
            "fpr": (false_alarms / len(eq)) if eq else None,
            "recall": (true_pos / len(neq)) if neq else None,
        }

    values = [score(r) for r in labeled]
    candidates = sorted({min(values) - 1e-6} | set(values) | {max(values) + 1e-6})
    best_threshold, best_balanced = None, None
    for threshold in candidates:
        m = metrics(selection, threshold)
        fpr = m["fpr"] if m["fpr"] is not None else 0.0
        recall = m["recall"] if m["recall"] is not None else 0.0
        balanced = 0.5 * (recall + (1.0 - fpr))
        if best_balanced is None or balanced > best_balanced:
            best_threshold, best_balanced = threshold, balanced
    sweep = [dict(threshold=threshold, **metrics(test, threshold))
             for threshold in candidates]
    distinct_scores = sorted(set(values))
    return {
        "mode": mode,
        "seed": seed,
        "selection_families": len(selection_families),
        "test_families": len(families) - len(selection_families),
        "distinct_scores": distinct_scores,
        "score_is_constant": len(distinct_scores) == 1,
        "criterion": "max balanced accuracy on selection",
        "chosen_threshold": best_threshold,
        "selection": metrics(selection, best_threshold),
        "test": metrics(test, best_threshold),
        "sweep_test": sweep,
    }


def dataset_coverage_report(records, results, reference_funnel):
    """Full-set vs labeled-set metrics (§1219) and explicit unhandled cases."""
    mode = results[0]["mode"] if results else None
    rows = [r for r in results if r["mode"] == mode]
    n_true = sum(1 for r in rows if r["label"] is True)
    n_false = sum(1 for r in rows if r["label"] is False)
    n_none = sum(1 for r in rows if r["label"] is None)
    false_alarms = sum(1 for r in rows
                       if r["label"] is True and r["diagnostic"]["verdict"] == "disproved")
    true_positives = sum(1 for r in rows
                         if r["label"] is False and r["diagnostic"]["verdict"] == "disproved")
    decisive = sum(1 for r in rows
                   if r["diagnostic"]["verdict"] in _DECISIVE_VERDICTS)
    unresolved = sum(1 for r in rows
                     if r["diagnostic"]["verdict"] == "unresolved")
    unsupported = sum(1 for r in rows
                      if r["diagnostic"]["verdict"] == "unsupported")
    unlabeled_by_suffix = {}
    for r in rows:
        if r["label"] is None:
            s = r["input"]["variation_suffix"]
            unlabeled_by_suffix[s] = unlabeled_by_suffix.get(s, 0) + 1
    unresolved_by_suffix = {}
    for r in rows:
        if r["diagnostic"]["verdict"] in ("unresolved", "unsupported"):
            s = r["input"]["variation_suffix"]
            unresolved_by_suffix[s] = unresolved_by_suffix.get(s, 0) + 1
    return {
        "total_pairs": len(rows),
        "labeled": n_true + n_false,
        "unlabeled": n_none,
        "label_coverage": ((n_true + n_false) / len(rows)) if rows else None,
        "decisive_verdicts": decisive,
        "verdict_coverage": (decisive / len(rows)) if rows else None,
        "unresolved": unresolved,
        "unsupported": unsupported,
        "labeled_fpr": (false_alarms / n_true) if n_true else None,
        "labeled_recall": (true_positives / n_false) if n_false else None,
        "detected_verified_faults": true_positives,
        "reference_excluded": reference_funnel["by_reason"],
        "unlabeled_by_suffix": unlabeled_by_suffix,
        "equiceval_unresolved_or_unsupported_by_suffix": unresolved_by_suffix,
    }


def _source_hash_mismatches(record, label_entry):
    """Trả danh sách artifact đã đổi kể từ lúc relabel.

    Record ID giống nhau chưa đủ: một LP hoặc mapping bị sửa nhưng giữ nguyên tên
    sẽ làm nhãn cũ không còn là ground truth của lần chạy hiện tại.
    """
    expected = label_entry.get("source_artifacts") or {}
    actual = record.get("source_artifacts") or {}
    mismatches = []
    for key in ("reference_lp", "candidate_lp", "candidate_variable_mapping"):
        if key not in expected:
            mismatches.append(f"{key}:missing_in_label")
            continue
        expected_hash = (expected.get(key) or {}).get("sha256")
        actual_hash = (actual.get(key) or {}).get("sha256")
        if key != "candidate_variable_mapping" and not expected_hash:
            mismatches.append(f"{key}:missing_in_label")
        elif expected_hash != actual_hash:
            mismatches.append(f"{key}:sha256_changed")
    return mismatches


def _git_commit():
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_dirty():
    proc = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                          capture_output=True, text=True)
    return bool(proc.stdout.strip()) if proc.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference-root", type=Path, default=None,
                        help="Two-roots layout: directory holding <id>/model.lp for "
                             "the original O (default None = legacy in-archive _c proxy)")
    parser.add_argument("--instances", nargs="*", default=None,
                        help="Restrict to specific instance ids, e.g. 61 132")
    parser.add_argument("--limit", type=int, default=0,
                        help="Stratified subset size (0 = all pairs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", nargs="+", type=float, default=[1.0])
    parser.add_argument("--modes", nargs="+",
                        choices=["direct_only", "certificates", "early_stop"],
                        default=["certificates"])
    parser.add_argument("--contract", choices=SUPPORTED_CONTRACTS,
                        default=PRIMARY_EQUIVAFORMULATION_CONTRACT)
    parser.add_argument("--no-context-matching", action="store_true")
    parser.add_argument("--group-matching", action="store_true")
    parser.add_argument("--no-provided-mapping", action="store_true",
                        help="M1 ablation: do not give the engine the published variable "
                             "mapping; it must discover the correspondence itself.")
    parser.add_argument("--baseline-aligned", action="store_true",
                        help="Give the baselines the published variable mapping too, so the "
                             "comparison is not confounded by a different correspondence.")
    parser.add_argument("--safety-box", type=float, default=None,
                        help="Bounded test box B (§294-295/§320-322): clamp unbounded "
                             "variables to [-B, B]. Default None = whole-instance scope.")
    parser.add_argument("--ablation", action="store_true",
                        help="Run the §1307 one-component-off table using the existing "
                             "switches (context matching, group matching, mode).")
    parser.add_argument("--baselines", nargs="*", choices=list(BASELINE_MODES),
                        default=list(BASELINE_MODES),
                        help="Reference-form baselines to score (empty = none)")
    parser.add_argument("--relabeled-labels", type=Path, default=None,
                        help="JSON do experiments.relabel_equivaformulation sinh ra; "
                             "khi có, nhãn chấm là relabeled_label (None -> bỏ khỏi mẫu số)")
    parser.add_argument("--allow-published-labels", action="store_true",
                        help="Diagnostic only: use published quasi-Karp labels even though "
                             "they may not match the selected contract")
    parser.add_argument("--output", type=Path, required=True,
                        help="A new JSON file; existing files are never overwritten")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; choose a new path to preserve earlier measurements")
    if args.relabeled_labels is None and not args.allow_published_labels:
        parser.error(
            "paper metrics require --relabeled-labels; use "
            "--allow-published-labels only for a marked diagnostic run")

    records = build_records(args.data_root, instance_ids=args.instances,
                            reference_root=args.reference_root)
    if args.no_provided_mapping:
        # Ablation for M1: do not hand the published variable mapping to the
        # engine; it must propose the correspondence itself from names/structure.
        for record in records:
            record["reference_ir"] = record["raw_reference_ir"]
            record["candidate_ir"] = record["raw_candidate_ir"]
            record["provided_substitutions"] = {}
        print("[equiva] --no-provided-mapping: dùng IR thô, M1 tự tìm ánh xạ")
    records, excluded_references, reference_funnel = filter_records_by_reference(
        records, solver_time_limit=min(args.budgets) if args.budgets else 1.0)
    if excluded_references:
        print(f"[equiva] loại {len(excluded_references)} cặp theo tiêu chí bài gốc: "
              f"{reference_funnel['by_reason']}")
    records = stratified_limit(records, args.limit, args.seed)
    if not records:
        parser.error(f"No records built from {args.data_root}")

    label_source = "published"
    definitional_disagreements = None
    if args.relabeled_labels is not None:
        if not args.relabeled_labels.is_file():
            parser.error(f"relabeled labels không tồn tại: {args.relabeled_labels}")
        payload = json.loads(args.relabeled_labels.read_text(encoding="utf-8"))
        if str(payload.get("artifact_status", "")).startswith("historical_invalidated"):
            parser.error(
                "file relabel đã bị vô hiệu hóa bởi kiểm toán; hãy chạy lại "
                "experiments.relabel_equivaformulation")
        if payload.get("label_schema") != "equivaformulation-relabel-2.0-safe":
            parser.error(
                "file relabel không có schema an toàn "
                "equivaformulation-relabel-2.0-safe")
        if payload.get("contract") != args.contract:
            parser.error(
                "contract của file relabel không khớp: "
                f"{payload.get('contract')!r} != {args.contract!r}")
        entries = payload.get("entries") or []
        by_id = {e["record_id"]: e for e in entries}
        if len(by_id) != len(entries):
            parser.error("file relabel có record_id trùng nhau")
        matched = 0
        stale_artifacts = []
        for record in records:
            entry = by_id.get(record["record_id"])
            if entry is not None:
                if entry.get("contract") != args.contract:
                    parser.error(
                        f"contract của nhãn {record['record_id']} không khớp")
                mismatches = _source_hash_mismatches(record, entry)
                if mismatches:
                    stale_artifacts.append({
                        "record_id": record["record_id"],
                        "mismatches": mismatches,
                    })
            record["published_label"] = record["is_semantically_equivalent"]
            record["is_semantically_equivalent"] = (
                entry["relabeled_label"] if entry is not None else None)
            matched += 1 if entry is not None else 0
        if stale_artifacts:
            first = stale_artifacts[0]
            parser.error(
                "LP/mapping hiện tại không khớp artifact đã dùng để relabel; "
                f"ví dụ {first['record_id']}: {first['mismatches']}. "
                "Hãy relabel lại, không dùng nhãn cũ.")
        if matched == 0:
            parser.error("file relabel không chứa cặp nào của lần chạy này")
        label_source = f"relabeled:{args.relabeled_labels}"
        # Nhãn quasi-Karp công bố và contract đang chạy có thể khác định nghĩa.
        # Báo riêng các ca này, không tự gọi chúng là lỗi của công cụ.
        disagreement_by_suffix: Dict[str, int] = {}
        examples = []
        for record in records:
            published = record.get("published_label")
            relabeled = record["is_semantically_equivalent"]
            if published is None or relabeled is None or published == relabeled:
                continue
            suffix = record["variation_suffix"]
            disagreement_by_suffix[suffix] = disagreement_by_suffix.get(suffix, 0) + 1
            if len(examples) < 20:
                examples.append(record["record_id"])
        definitional_disagreements = {
            "total": sum(disagreement_by_suffix.values()),
            "by_suffix": disagreement_by_suffix,
            "examples": examples,
            "interpretation": (
                "Exact-value semantics rejects positive objective scaling/translation."
                if args.contract == OBJECTIVE_VALUE else
                "Positive-affine semantics accepts global a*f+b (a>0); remaining "
                "differences come from feasible-set or other semantic changes."
                if args.contract == OBJECTIVE_AFFINE else
                "Published quasi-Karp and the selected contract are not identical."),
        }
        print(f"[equiva] nhãn relabel: khớp {matched}/{len(records)} cặp; "
              f"contract relabel={payload.get('contract')}")
        print(f"[equiva] bất đồng định nghĩa (published vs contract): "
              f"{definitional_disagreements['total']} cặp {disagreement_by_suffix}")

    print(f"[equiva] {len(records)} pairs from {args.data_root}")
    if args.reference_root is not None:
        print(f"[equiva] reference O from {args.reference_root}")
    print(f"[equiva] contract={args.contract} budgets={args.budgets} modes={args.modes}")

    report = run(records, args.budgets, args.contract, args.modes,
                 context_matching=not args.no_context_matching,
                 group_matching=args.group_matching,
                 safety_box_bound=args.safety_box,
                 use_record_labels=True)
    report["config"]["dataset"] = "EquivaFormulation"
    report["config"]["data_root"] = str(args.data_root)
    report["config"]["reference_root"] = (
        str(args.reference_root) if args.reference_root is not None else "in-archive:_c")
    report["config"]["label_source"] = label_source
    report["config"]["label_file_sha256"] = (
        file_sha256(args.relabeled_labels) if args.relabeled_labels is not None else None)
    report["config"]["git_commit"] = _git_commit()
    report["config"]["git_dirty"] = _git_dirty()
    report["config"]["paper_metrics_eligible"] = args.relabeled_labels is not None
    report["reference_acceptance"] = reference_funnel
    report["definitional_disagreements"] = definitional_disagreements
    report["config"]["safety_box_bound"] = args.safety_box
    report["config"]["provided_mapping"] = not args.no_provided_mapping
    report["config"]["baseline_aligned"] = args.baseline_aligned
    report["config"]["scope"] = ("whole_instance" if args.safety_box is None
                                 else f"box[-{args.safety_box:g},{args.safety_box:g}]")
    if args.ablation:
        print("[equiva] chạy ablation §1307 ...")
        baseline_exact = report["summaries"][0]["exact_acceptance"]
        baseline_metrics = {
            "fpr": _rate(baseline_exact["false_alarm_rate"]),
            "recall": _rate(baseline_exact["error_recall"]),
            "unresolved": _rate(baseline_exact["unresolved_rate"]),
            "unsupported": _rate(baseline_exact["unsupported_rate"]),
            "verdicts": baseline_exact["verdict_counts"],
        }
        report["ablation"] = ablation_table(
            records, args.contract,
            seconds=min(args.budgets) if args.budgets else 1.0,
            safety_box_bound=args.safety_box,
            baseline_metrics=baseline_metrics)
    report["config"]["provenance"] = SOURCE
    report["config"]["platform"] = platform.platform()
    report["config"]["created_utc"] = datetime.now(timezone.utc).isoformat()
    report["dataset_summary"] = summary(records)
    report["verdict_by_suffix"] = _verdict_by_suffix(report["results"])
    report["map_coverage_by_suffix"] = map_coverage_by_suffix(report["results"])
    report["reporting_note"] = (
        "Labels are formulation-level (an equivalence must hold for every "
        "instance of the family); EquiCEval is instance-level. Raw rates are "
        "reported next to adjusted rates that exclude dataset-label conflicts "
        "(verified non-equivalence against an 'equivalent' label) and "
        "granularity gaps (instance-equivalent pairs under a family-level "
        "'non-equivalent' label).")

    baseline_modes = tuple(args.baselines)
    baselines = {}
    comparison = {}
    audit = label_audit(report["results"], records, args.contract)
    report["label_audit"] = audit
    if baseline_modes:
        print(f"[equiva] scoring baselines: {', '.join(baseline_modes)}")
        baselines = score_baselines(records, baseline_modes,
                                    aligned=args.baseline_aligned)
        comparison = stratified_comparison(report["results"], baselines, baseline_modes)
    report["baseline_scores"] = baselines
    report["baseline_comparison"] = comparison
    report["coverage"] = dataset_coverage_report(records, report["results"], reference_funnel)
    if baselines:
        threshold_mode = "refform" if "refform" in baseline_modes else baseline_modes[0]
        report["baseline_threshold"] = baseline_threshold_analysis(
            records, baselines, mode=threshold_mode)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)

    lines = ["# EquiCEval on EquivaFormulation (tier 1)", "",
             f"- Source: {SOURCE['huggingface_repo']} @ {SOURCE['huggingface_revision']}",
             f"- License: {SOURCE['license']} ({SOURCE['license_note']})",
             f"- Pairs: {len(records)} | contract: {args.contract}"]
    n_labeled = sum(1 for r in records if r["is_semantically_equivalent"] is not None)
    lines.append(f"- Label coverage: {n_labeled}/{len(records)} "
                 f"({(n_labeled / len(records)) if records else 0:.3f}) | "
                 f"unlabeled: {len(records) - n_labeled} (FPR/Recall computed on labeled pairs)")
    lines += [
             f"- Scope: {report['config']['scope']} (§294-295/§320-322)",
             "",
             "## Reference acceptance (§1049-1055)",
             f"- Initial pairs: {report['reference_acceptance']['initial']} | "
             f"excluded: {report['reference_acceptance']['excluded']} | "
             f"final: {report['reference_acceptance']['final']}",
             f"- Excluded by reason: {report['reference_acceptance']['by_reason']}",
             "", "| mode@seconds | n | equivalent | non-equiv | unknown | verdicts | FPR | recall | unresolved |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in report["summaries"]:
        exact = s["exact_acceptance"]
        verdicts = exact.get("verdict_counts", {})
        lines.append(
            f"| {s['mode']}@{s['seconds']}s | {len(records)} | "
            f"{report['dataset_summary']['equivalent']} | "
            f"{report['dataset_summary']['non_equivalent']} | "
            f"{report['dataset_summary']['unknown_label']} | {verdicts} | "
            f"{_fmt(_rate(exact['false_alarm_rate']))} | {_fmt(_rate(exact['error_recall']))} | "
             f"{_fmt(_rate(exact['unresolved_rate']))} |")
    cov = report.get("coverage")
    if cov:
        lines += ["",
                  "## Full-set vs labeled-set metrics (§1219)",
                  f"- Labeled pairs: {cov['labeled']} | unlabeled (no verified reference "
                  f"label): {cov['unlabeled']}",
                  f"- On labeled pairs: FPR {_fmt(cov['labeled_fpr'])}, "
                  f"Recall {_fmt(cov['labeled_recall'])}",
                  f"- Full-set label coverage: {_fmt(cov['label_coverage'])}; "
                  "không tính `full recall` vì chưa biết các cặp không nhãn là đúng hay sai",
                  f"- Verdict coverage: {_fmt(cov['verdict_coverage'])}; "
                  f"unresolved: {cov['unresolved']}; unsupported: {cov['unsupported']}",
                  f"- Reference excluded by reason: {cov['reference_excluded']}",
                  f"- Unlabeled by suffix: {cov['unlabeled_by_suffix']}",
                  f"- EquiCEval unresolved/unsupported by suffix: "
                  f"{cov['equiceval_unresolved_or_unsupported_by_suffix']}"]
    if report.get("baseline_threshold"):
        bt = report["baseline_threshold"]
        lines += ["",
                  "## Baseline decision rule & threshold sensitivity (§1188-1192)",
                  f"- Baseline `{bt['mode']}`; selection/test families: "
                  f"{bt['selection_families']}/{bt['test_families']}; "
                  f"criterion: {bt['criterion']}",
                  f"- Distinct baseline scores: {bt['distinct_scores']}"
                  + (" (constant -> no threshold can trade off FPR/recall)" if bt["score_is_constant"] else ""),
                  f"- Chosen threshold {bt['chosen_threshold']}: selection "
                  f"FPR {_fmt(bt['selection']['fpr'])} / Recall {_fmt(bt['selection']['recall'])}; "
                  f"test FPR {_fmt(bt['test']['fpr'])} / Recall {_fmt(bt['test']['recall'])}"]
    if report.get("definitional_disagreements"):
        dis = report["definitional_disagreements"]
        lines += ["",
                  "## Definitional disagreements (published quasi-Karp vs chosen contract)",
                  f"- Total: {dis['total']} pairs where the published label differs from "
                  "the contract label. These are not automatically tool errors.",
                  f"- Interpretation: {dis['interpretation']}",
                  f"- By suffix: {dis['by_suffix']}",
                  f"- Examples: {', '.join(dis['examples'][:10])}"]
    if report.get("ablation"):
        lines += ["",
                  "## Ablation (§1307, one component off)",
                  "",
                  "| config | mode | context | group | FPR | Recall | Unresolved | Unsupported |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, row in report["ablation"].items():
            lines.append(
                f"| {name} | {row['mode']} | {row['context_matching']} | "
                f"{row['group_matching']} | {_fmt(row['fpr'])} | {_fmt(row['recall'])} | "
                f"{_fmt(row['unresolved'])} | {_fmt(row['unsupported'])} |")
    lines += ["", "## Verdict by transformation suffix (first mode)",
              "", "| suffix | label | " + " | ".join(
                  sorted({v for row in report["verdict_by_suffix"].values()
                          for v in row["verdicts"]})) + " |",
              "|---|---|" + "---|" * len({
                  v for row in report["verdict_by_suffix"].values()
                  for v in row["verdicts"]})]
    first_mode = report["summaries"][0]["mode"] if report["summaries"] else None
    for suffix, row in sorted(report["verdict_by_suffix"].items()):
        verdicts = row["verdicts"]
        header = sorted({v for r in report["verdict_by_suffix"].values()
                         for v in r["verdicts"]})
        counts = " | ".join(str(verdicts.get(v, 0)) for v in header)
        lines.append(f"| {suffix} | {'equiv' if row['equivalent'] else 'non'} | {counts} |")
    lines += ["",
              "## Map / row coverage and cost by suffix",
              "",
              "| suffix | label | n | mean VarMatch | mean ConMatch | mean MatchCov | unresolved | unsupported |",
              "|---|---|---|---|---|---|---|---|"]
    for suffix, row in sorted(report["map_coverage_by_suffix"].items()):
        lines.append(
            f"| {suffix} | {'equiv' if row['equivalent'] else 'non'} | {row['n']} | "
            f"{_fmt(row['mean_var_match'])} | {_fmt(row['mean_con_match'])} | "
            f"{_fmt(row['mean_match_coverage'])} | {row['unresolved']} | {row['unsupported']} |")
    lines += ["",
              f"> Note: {report['reporting_note']}",
              f"> Counting mode for the suffix table: {first_mode}."]

    lines += ["", "## Dataset-label audit (independent re-check)",
              "",
              f"- Equivalent pairs EquiCEval disproved: {len(audit['label_conflicts']) + len([r for r in report['results'] if r.get('label') is True and r['diagnostic']['verdict'] == 'disproved' and r.get('label_audit') != 'label_conflict'])}",
              f"- Label conflicts (equiv label contradicted by a re-verified witness): {len(audit['label_conflicts'])}",
              f"- Instance-equivalent under a non-equivalent family label: {len(audit['label_granularity'])}",
              f"- Genuine false acceptances (independent oracle also says non-equivalent): {len(audit['false_acceptances'])}",
              f"- Unverifiable false acceptances: {len(audit['unverified_false_acceptances'])}"]
    if audit["label_conflicts"]:
        lines.append(f"- Conflict ids: {', '.join(audit['label_conflicts'][:20])}"
                     + (" ..." if len(audit["label_conflicts"]) > 20 else ""))
    if audit["label_granularity"]:
        ids = [g["record_id"] for g in audit["label_granularity"]]
        lines.append(f"- Granularity ids: {', '.join(ids[:20])}"
                     + (" ..." if len(ids) > 20 else ""))

    if comparison:
        lines += ["", "## EquiCEval vs baselines (paper gốc reference-form)",
                  "",
                  "FPR = tỉ lệ cặp tương đương bị báo sai; Recall = tỉ lệ cặp sai bị phát hiện.",
                  "Unresolved/unsupported vẫn nằm trong mẫu số của recall (báo trung thực).",
                  "`adj` = đã loại label conflict + granularity (xem audit ở trên).",
                  "",
                  "| Stratum | Method | n | eq | non-eq | FPR | FPR adj | Recall | Recall adj | AUROC | AUPRC | Unresolved |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for stratum, entry in comparison.items():
            if not entry or entry.get("n", 0) == 0:
                continue
            eq = entry["equiceval"]
            lines.append(
                f"| {stratum} | EquiCEval | {entry['n']} | {entry['n_equivalent']} | "
                f"{entry['n_non_equivalent']} | {_fmt(_rate(eq['false_alarm_rate']))} | "
                f"{_fmt(_rate(eq['false_alarm_rate_adjusted']))} | "
                f"{_fmt(_rate(eq['error_recall']))} | {_fmt(_rate(eq['error_recall_adjusted']))} | "
                f"{_fmt(eq['auroc'])} | {_fmt(eq['auprc'])} | "
                f"{_fmt(_rate(eq['unresolved_rate']))} |")
            for mode in baseline_modes:
                b = entry["baselines"][mode]
                lines.append(
                    f"| {stratum} | {mode} | {entry['n']} | {entry['n_equivalent']} | "
                    f"{entry['n_non_equivalent']} | {_fmt(_rate(b['false_alarm_rate']))} | "
                    f"{_fmt(_rate(b['false_alarm_rate_adjusted']))} | "
                    f"{_fmt(_rate(b['error_recall']))} | {_fmt(_rate(b['error_recall_adjusted']))} | "
                    f"{_fmt(b['auroc'])} | {_fmt(b['auprc'])} | {_fmt(_rate(b['unresolved_rate']))} |")

        lines += ["", "### Paired difference (EquiCEval − baseline, clustered bootstrap, Bonferroni-adjusted CI)",
                  "",
                  "| Stratum | baseline | Δ FPR | Δ FPR 95% CI | Δ FPR adj. CI | Δ Recall | Δ Recall 95% CI | Δ Recall adj. CI |",
                  "|---|---|---|---|---|---|---|---|"]
        for stratum, entry in comparison.items():
            if not entry or entry.get("n", 0) == 0:
                continue
            for mode in baseline_modes:
                pd = entry.get("paired_diff", {}).get(mode) or {}
                fpr = pd.get("false_alarm_rate")
                rec = pd.get("error_recall")

                def _ci(entry_, lo, hi):
                    if not entry_ or entry_.get(lo) is None:
                        return None
                    return [entry_[lo], entry_[hi]]

                lines.append(
                    f"| {stratum} | {mode} | "
                    f"{_fmt(fpr['observed']) if fpr else 'n/a'} | "
                    f"{_fmt_ci(_ci(fpr, 'ci_lower', 'ci_upper'))} | "
                    f"{_fmt_ci(_ci(fpr, 'adjusted_ci_lower', 'adjusted_ci_upper'))} | "
                    f"{_fmt(rec['observed']) if rec else 'n/a'} | "
                    f"{_fmt_ci(_ci(rec, 'ci_lower', 'ci_upper'))} | "
                    f"{_fmt_ci(_ci(rec, 'adjusted_ci_lower', 'adjusted_ci_upper'))} |")

        overall = comparison.get("overall") or {}
        eq = overall.get("equiceval") or {}
        if eq:
            wit = eq.get("witness", {})
            loc = eq.get("localization_top1", {})
            mc = eq.get("map_coverage", {})
            cost = eq.get("cost", {})
            lines += ["", "## Chẩn đoán & chi phí (overall)",
                      "",
                      f"- Witness validity: {_fmt((wit.get('validity_rate') or {}).get('value'))} "
                      f"({(wit.get('validity_rate') or {}).get('numerator')}/{(wit.get('validity_rate') or {}).get('denominator')})"
                      f" | coverage (non-equiv): "
                      f"{_fmt((wit.get('coverage_vs_non_equivalent') or {}).get('value'))}"
                      f" ({(wit.get('coverage_vs_non_equivalent') or {}).get('numerator')}/"
                      f"{(wit.get('coverage_vs_non_equivalent') or {}).get('denominator')})",
                      f"- Localization top-1: {_fmt(loc.get('value'))} (n={loc.get('n')})",
                      f"- Mean VarMatch/ConMatch/MapCoverage/MatchCoverage: "
                      f"{_fmt(mc.get('mean_var_match'))} / {_fmt(mc.get('mean_con_match'))} / "
                      f"{_fmt(mc.get('mean_map_coverage'))} / {_fmt(mc.get('mean_match_coverage'))}",
                      f"- Solver calls: {cost.get('total_solver_calls')} total, "
                      f"{_fmt(cost.get('mean_solver_calls'), 2)}/pair; "
                      f"elapsed {_fmt(cost.get('mean_elapsed_s'), 4)} s/pair; "
                      f"timeout {cost.get('timeout_records')} ({_fmt(cost.get('timeout_rate'))})",
                      f"- Spearman/Kendall (anomaly vs label, n={eq.get('rank_correlations', {}).get('n')}): "
                      f"{_fmt(eq.get('rank_correlations', {}).get('spearman_anomaly_vs_label'))} / "
                      f"{_fmt(eq.get('rank_correlations', {}).get('kendall_anomaly_vs_label'))}",
                      ""]
            lofo = eq.get("leave_one_family_out") or {}
            if lofo:
                lines += ["### Leave-one-family-out (overall)", "",
                          "| family bỏ | n | FPR | Recall |", "|---|---|---|---|"]
                for family, metrics in list(lofo.items())[:20]:
                    lines.append(
                        f"| {family} | {metrics['n']} | {_fmt(metrics['false_alarm_rate'])} | "
                        f"{_fmt(metrics['error_recall'])} |")
    lines.append("")
    report_text = "\n".join(lines)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report_text)

    print("\n" + report_text)
    print(f"\nSaved -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
