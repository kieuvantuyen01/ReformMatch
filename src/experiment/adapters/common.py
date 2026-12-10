"""Common comparison interface shared by the LLM and meta experiments.

``Pair`` is one (reference, candidate, verified label) unit. Each method adapter
reduces a method's native output to a ``Decision`` with a 5-value outcome:
``equivalent`` / ``faulty`` / ``tolerance`` / ``unresolved`` / ``unsupported``.
The rate helpers then compute class-conditional FPR / Recall and the
supplementary rates the target document asks for (unresolved / unsupported).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class Pair:
    pair_id: str
    family: Optional[str]
    reference_ir: Dict[str, Any]
    candidate_ir: Dict[str, Any]
    label: Optional[bool]
    contract: str
    provided_substitutions: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    base_instance_id: Optional[str] = None
    problem_id: Optional[str] = None
    split: Optional[str] = None
    model: Optional[str] = None
    prompt: Optional[str] = None


@dataclass
class Decision:
    pair_id: str
    method: str
    outcome: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    cost: Dict[str, Any] = field(default_factory=dict)


def load_pairs(path, default_contract: str) -> List[Pair]:
    import json
    from pathlib import Path

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        records = raw.get("pairs") or raw.get("records") or []
    else:
        records = raw
    pairs: List[Pair] = []
    for record in records:
        metadata = record.get("metadata") or record.get("track_c_metadata") or {}
        label = record.get("label", record.get("is_semantically_equivalent"))
        pairs.append(
            Pair(
                pair_id=record.get("pair_id") or record["record_id"],
                family=record.get("family") or record.get("base_problem_name"),
                reference_ir=record["reference_ir"],
                candidate_ir=record["candidate_ir"],
                label=label,
                contract=record.get("contract") or default_contract,
                provided_substitutions=record.get("provided_substitutions") or {},
                metadata=metadata,
                base_instance_id=(
                    record.get("base_instance_id")
                    or metadata.get("base_instance_id")
                    or metadata.get("problem_id")
                    or record.get("problem_id")
                ),
                problem_id=record.get("problem_id") or metadata.get("problem_id"),
                split=record.get("split") or metadata.get("split"),
                model=record.get("model") or metadata.get("model"),
                prompt=record.get("prompt") or metadata.get("prompt"),
            )
        )
    return pairs


def _rate(numerator: int, denominator: int) -> Dict[str, Any]:
    return {"numerator": numerator, "denominator": denominator,
            "value": (numerator / denominator) if denominator else None}


def rates(labels: Sequence[Optional[bool]], outcomes: Sequence[str],
          accepted=("equivalent",)) -> Dict[str, Any]:
    if len(labels) != len(outcomes):
        raise ValueError("labels and outcomes must have equal length")
    eq = [i for i, label in enumerate(labels) if label is True]
    bad = [i for i, label in enumerate(labels) if label is False]
    accepted = set(accepted)
    return {
        "n_total": len(labels),
        "n_equivalent": len(eq),
        "n_faulty": len(bad),
        "n_unverified": sum(label is None for label in labels),
        "false_alarm_rate": _rate(sum(outcomes[i] == "faulty" for i in eq), len(eq)),
        "error_recall": _rate(sum(outcomes[i] == "faulty" for i in bad), len(bad)),
        "equivalent_confirmation_rate": _rate(sum(outcomes[i] in accepted for i in eq), len(eq)),
        "unresolved_rate": _rate(sum(o == "unresolved" for o in outcomes), len(outcomes)),
        "unsupported_rate": _rate(sum(o == "unsupported" for o in outcomes), len(outcomes)),
        "outcome_counts": dict(Counter(outcomes)),
    }


def binary_metrics(labels: Sequence[Optional[bool]], decisions: Sequence[Optional[bool]]) -> Dict[str, Any]:
    """Boolean API: True = equivalent, False = faulty, None = abstain.

    Use the same implementation and abstention denominators as the paper runner.
    """
    if any(type(v) is not bool and v is not None for v in decisions):
        raise ValueError("Boolean decisions must be True/False/None")
    from src.equiceval.metrics import decision_metrics
    metrics = decision_metrics(labels, ["certified" if v is True else
        "disproved" if v is False else "unresolved" for v in decisions])
    return {key:metrics[key] for key in (
        "false_alarm_rate", "error_recall", "false_acceptance_rate",
        "equivalent_confirmation_rate")}


EXACT_ACCEPT = ("equivalent",)
NUMERICAL_ACCEPT = ("equivalent", "tolerance")
_EXACT_VERDICTS = ("certified", "disproved")
_NUMERICAL_VERDICTS = ("certified", "within_tolerance", "disproved")


def fairness_metrics(labels: Sequence[Optional[bool]],
                     decisions: Sequence["Decision"],
                     *, accept_numerical: bool = False,
                     certificate_capable: bool = False) -> Dict[str, Any]:
    """The §10 primary metric set on one frozen, oracle-labelled pair set.

    FPR and Recall use every oracle-labelled pair in the denominator; pairs whose
    gold label is ``None`` are excluded.  Method abstentions (``unresolved`` /
    ``unsupported``) stay in the Recall denominator but count as misses.
    ``decision_coverage_*`` is method-agnostic: it says how often a method makes
    an exact binary decision (or a numerical-tolerance decision).  In contrast,
    ``coverage_exact`` / ``coverage_numerical`` is certificate coverage and is
    only defined when ``certificate_capable=True``.  This prevents a structural
    proxy or thresholded score from being mislabeled as a semantic certificate.
    """
    if len(labels) != len(decisions):
        raise ValueError("labels and decisions must have equal length")
    outcomes = [d.outcome for d in decisions]
    accepted = NUMERICAL_ACCEPT if accept_numerical else EXACT_ACCEPT
    eq = [i for i, label in enumerate(labels) if label is True]
    bad = [i for i, label in enumerate(labels) if label is False]
    labelled = eq + bad
    verified = len(eq) + len(bad)

    def verdict(i: int):
        return (decisions[i].diagnostics or {}).get("verdict")

    coverage_exact = coverage_numerical = None
    if certificate_capable:
        coverage_exact = _rate(
            sum(verdict(i) in _EXACT_VERDICTS for i in labelled), verified
        )
        coverage_numerical = _rate(
            sum(verdict(i) in _NUMERICAL_VERDICTS for i in labelled), verified
        )

    exact_decided = [i for i in labelled if outcomes[i] in ("equivalent", "faulty")]
    numerical_decided = [
        i for i in labelled if outcomes[i] in ("equivalent", "faulty", "tolerance")
    ]

    def correct(i: int, numerical: bool = False) -> bool:
        if labels[i] is False:
            return outcomes[i] == "faulty"
        accepted_true = ("equivalent", "tolerance") if numerical else ("equivalent",)
        return outcomes[i] in accepted_true

    predicted_faulty = [i for i in labelled if outcomes[i] == "faulty"]

    none_reasons: Dict[str, int] = {}
    for decision in decisions:
        if decision.outcome in ("unresolved", "unsupported", "tolerance"):
            diagnostics = decision.diagnostics or {}
            reason = str(
                diagnostics.get("reason")
                or diagnostics.get("verdict")
                or decision.outcome
            )
            none_reasons[reason] = none_reasons.get(reason, 0) + 1

    return {
        "n_total": len(labels),
        "n_equivalent": len(eq),
        "n_faulty": len(bad),
        "n_unverified": sum(label is None for label in labels),
        "false_alarm_rate": _rate(sum(outcomes[i] == "faulty" for i in eq), len(eq)),
        "false_acceptance_rate": _rate(sum(outcomes[i] in accepted for i in bad), len(bad)),
        "error_recall": _rate(sum(outcomes[i] == "faulty" for i in bad), len(bad)),
        "equivalent_confirmation_rate": _rate(
            sum(outcomes[i] in accepted for i in eq), len(eq)
        ),
        "decision_coverage_exact": _rate(len(exact_decided), verified),
        "decision_coverage_numerical": _rate(len(numerical_decided), verified),
        "selective_accuracy_exact": _rate(
            sum(correct(i) for i in exact_decided), len(exact_decided)
        ),
        "selective_accuracy_numerical": _rate(
            sum(correct(i, numerical=True) for i in numerical_decided),
            len(numerical_decided),
        ),
        "fault_detection_precision": _rate(
            sum(labels[i] is False for i in predicted_faulty), len(predicted_faulty)
        ),
        "coverage_exact": coverage_exact,
        "coverage_numerical": coverage_numerical,
        "unresolved_rate": _rate(sum(o == "unresolved" for o in outcomes), len(outcomes)),
        "unsupported_rate": _rate(sum(o == "unsupported" for o in outcomes), len(outcomes)),
        "outcome_counts": dict(Counter(outcomes)),
        "none_reasons": none_reasons,
    }


def macro_recall(labels: Sequence[Optional[bool]],
                 decisions: Sequence["Decision"],
                 groups: Sequence[Optional[str]]) -> Dict[str, Any]:
    """Per-group Recall plus the unweighted macro average over groups with faults."""
    per_group: Dict[str, Dict[str, Any]] = {}
    for label, decision, group in zip(labels, decisions, groups):
        if label is None:
            continue
        bucket = per_group.setdefault(str(group), {"n_faulty": 0, "detected": 0})
        if label is False:
            bucket["n_faulty"] += 1
            if decision.outcome == "faulty":
                bucket["detected"] += 1
    recalls = []
    for name, bucket in per_group.items():
        bucket["recall"] = (
            bucket["detected"] / bucket["n_faulty"] if bucket["n_faulty"] else None
        )
        if bucket["n_faulty"]:
            recalls.append(bucket["recall"])
    return {
        "per_group": per_group,
        "macro_recall": (sum(recalls) / len(recalls)) if recalls else None,
    }


def risk_coverage(labels: Sequence[Optional[bool]],
                  scores: Sequence[float]) -> Dict[str, Any]:
    """Risk-coverage curve for the *equivalence claim*.

    ``scores[i]`` is a confidence that pair ``i`` is equivalent (higher = more
    confident).  For each coverage level the method accepts the most-confident
    pairs as equivalent; risk is the fraction of accepted pairs whose gold label
    is ``False`` (a false acceptance).  Unverified labels are ignored.
    """
    verified = [i for i, label in enumerate(labels) if label is not None]
    if not verified:
        return {"points": [], "n_verified": 0}
    ordered = sorted(verified, key=lambda i: scores[i], reverse=True)
    points = []
    for cut in range(len(ordered) + 1):
        accepted = ordered[:cut]
        coverage = len(accepted) / len(ordered)
        if not accepted:
            points.append({"coverage": coverage, "risk": 0.0,
                           "threshold": scores[ordered[0]]})
            continue
        false_accepts = sum(labels[i] is False for i in accepted)
        points.append({
            "coverage": coverage,
            "risk": false_accepts / len(accepted),
            "threshold": scores[accepted[-1]],
        })
    return {"points": points, "n_verified": len(verified)}
