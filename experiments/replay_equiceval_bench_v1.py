#!/usr/bin/env python3
"""Independently replay EquiCEval-Bench v1 oracle obligations.

This checker intentionally imports no EquiCEval parser, mapper, solver, or
verifier code.  It uses exact ``fractions.Fraction`` arithmetic and exhaustive
enumeration for the small bounded integer fixtures.  Only a completely
successful replay can produce ``dataset.verified.json``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import ceil, floor
from pathlib import Path
from typing import Any, Iterable, Mapping


def _digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def _q(value: Any) -> Fraction:
    return Fraction(str(value))


def _bounds(variable: Mapping[str, Any]) -> tuple[Fraction, Fraction]:
    kind = str(variable["var_type"]).lower()
    lower, upper = _q(variable["lower_bound"]), _q(variable["upper_bound"])
    if kind in {"binary", "bin"}:
        lower, upper = max(lower, Fraction(0)), min(upper, Fraction(1))
    return lower, upper


def _feasible(ir: Mapping[str, Any], point: Mapping[str, Fraction]) -> bool:
    if set(point) != set(ir["variables"]):
        return False
    for name, variable in ir["variables"].items():
        value = point[name]
        lower, upper = _bounds(variable)
        if not lower <= value <= upper:
            return False
        if str(variable["var_type"]).lower() in {"integer", "int", "binary", "bin"}:
            if value.denominator != 1:
                return False
    for row in ir["constraints"]:
        value = sum(_q(coefficient) * point[name]
                    for name, coefficient in row["coeffs"].items()) + _q(row["constant"])
        sense = row["sense"]
        if ((sense == "<=" and value > 0)
                or (sense == ">=" and value < 0)
                or (sense == "==" and value != 0)):
            return False
        if sense not in {"<=", ">=", "=="}:
            raise ValueError(f"Unsupported constraint sense {sense!r}")
    return True


def _objective(ir: Mapping[str, Any], point: Mapping[str, Fraction]) -> Fraction:
    value = sum(_q(coefficient) * point[name]
                for name, coefficient in ir["objective_coeffs"].items())
    value += _q(ir.get("objective_constant", 0))
    return value if ir.get("objective_sense", "minimize") == "minimize" else -value


def _enumerate(ir: Mapping[str, Any]) -> list[dict[str, Fraction]]:
    names = sorted(ir["variables"])
    domains = []
    for name in names:
        variable = ir["variables"][name]
        if str(variable["var_type"]).lower() not in {"integer", "int", "binary", "bin"}:
            raise ValueError("Exhaustive oracle only accepts bounded integer variables")
        lower, upper = _bounds(variable)
        if lower.denominator != 1 or upper.denominator != 1:
            raise ValueError("Integer domain has fractional bounds")
        values = range(ceil(lower), floor(upper) + 1)
        domains.append(values)
    return [
        point
        for values in product(*domains)
        if _feasible(ir, (point := {name: Fraction(value) for name, value in zip(names, values)}))
    ]


def _eval_expression(expression: Mapping[str, Any], point: Mapping[str, Fraction]) -> Fraction:
    return sum(_q(value) * point[name] for name, value in expression["coeffs"].items()) + _q(
        expression.get("constant", 0)
    )


def _project_candidate(point: Mapping[str, Fraction], mapping: Mapping[str, Any]) -> dict[str, Fraction]:
    inverse = mapping.get("reference_from_candidate")
    if not isinstance(inverse, dict):
        raise ValueError("Replay requires an explicit reference_from_candidate relation")
    return {name: _eval_expression(expression, point) for name, expression in inverse.items()}


def _positive_affine(pairs: set[tuple[Fraction, Fraction]]) -> bool:
    """Check whether candidate objective equals a*reference+b for some a>0."""
    if not pairs:
        return False
    ordered = sorted(pairs)
    base_ref, base_cand = ordered[0]
    scale = None
    for ref_value, cand_value in ordered[1:]:
        if ref_value == base_ref:
            if cand_value != base_cand:
                return False
            continue
        proposed = (cand_value - base_cand) / (ref_value - base_ref)
        if scale is None:
            scale = proposed
        elif scale != proposed:
            return False
    return (scale is None) or scale > 0


def _replay_discrete_positive(record: Mapping[str, Any], mapping: Mapping[str, Any]) -> dict[str, Any]:
    reference, candidate = record["reference"]["ir"], record["candidate"]["ir"]
    ref_points, cand_points = _enumerate(reference), _enumerate(candidate)
    projected = [(_project_candidate(point, mapping), point) for point in cand_points]
    ref_set = {tuple(sorted(point.items())) for point in ref_points}
    projected_set = {tuple(sorted(point.items())) for point, _ in projected}
    objective_pairs = {
        (_objective(reference, ref_point), _objective(candidate, cand_point))
        for ref_point, cand_point in projected
    }
    return {
        "passed": ref_set == projected_set and _positive_affine(objective_pairs),
        "reference_feasible_points": len(ref_points),
        "candidate_feasible_points": len(cand_points),
        "projected_points": len(projected_set),
        "projected_feasible_equal": ref_set == projected_set,
        "positive_affine_objective": _positive_affine(objective_pairs),
    }


def _as_fraction_point(value: Mapping[str, Any]) -> dict[str, Fraction]:
    return {name: _q(coordinate) for name, coordinate in value.items()}


def _replay_negative(record: Mapping[str, Any], obligation: Mapping[str, Any]) -> dict[str, Any]:
    witness = obligation.get("witness") or {}
    if witness.get("kind") == "objective_order":
        reference, candidate = record["reference"]["ir"], record["candidate"]["ir"]
        ref_points = [_as_fraction_point(item) for item in witness["reference_points"]]
        cand_points = [_as_fraction_point(item) for item in witness["candidate_points"]]
        valid = all(_feasible(reference, point) for point in ref_points)
        valid = valid and all(_feasible(candidate, point) for point in cand_points)
        ref_delta = _objective(reference, ref_points[1]) - _objective(reference, ref_points[0])
        cand_delta = _objective(candidate, cand_points[1]) - _objective(candidate, cand_points[0])
        return {"passed": valid and ref_delta * cand_delta < 0,
                "reference_delta": str(ref_delta), "candidate_delta": str(cand_delta)}

    reference, candidate = record["reference"]["ir"], record["candidate"]["ir"]
    ref_point = _as_fraction_point(witness["reference_point"])
    if not _feasible(reference, ref_point):
        return {"passed": False, "reason": "reference witness is not feasible"}
    candidate_point = witness.get("candidate_point")
    if candidate_point is not None:
        cand_point = _as_fraction_point(candidate_point)
        passed = not _feasible(candidate, cand_point)
        return {"passed": passed, "candidate_witness_infeasible": passed}
    projected_feasible = {
        tuple(sorted(_project_candidate(point, obligation["mapping"]).items()))
        for point in _enumerate(candidate)
    }
    key = tuple(sorted(ref_point.items()))
    return {"passed": key not in projected_feasible,
            "reference_witness_absent_from_projection": key not in projected_feasible}


def _replay_boundary(record: Mapping[str, Any], obligation: Mapping[str, Any]) -> dict[str, Any]:
    reference, candidate = record["reference"]["ir"], record["candidate"]["ir"]
    ref_points, cand_points = _enumerate(reference), _enumerate(candidate)
    projected_set = {
        tuple(sorted(_project_candidate(point, obligation["mapping"]).items()))
        for point in cand_points
    }
    ref_set = {tuple(sorted(point.items())) for point in ref_points}
    witness = obligation["objective_order_witness"]
    ref_pair = [_as_fraction_point(item) for item in witness["reference_points"]]
    cand_pair = [_as_fraction_point(item) for item in witness["candidate_points"]]
    feasible = all(_feasible(reference, point) for point in ref_pair)
    feasible = feasible and all(_feasible(candidate, point) for point in cand_pair)
    ref_delta = _objective(reference, ref_pair[1]) - _objective(reference, ref_pair[0])
    cand_delta = _objective(candidate, cand_pair[1]) - _objective(candidate, cand_pair[0])
    order_counterexample = feasible and ref_delta * cand_delta < 0
    ref_min = min(_objective(reference, point) for point in ref_points)
    cand_min = min(_objective(candidate, point) for point in cand_points)
    ref_optimizers = {
        tuple(sorted(point.items())) for point in ref_points if _objective(reference, point) == ref_min
    }
    cand_optimizers = {
        tuple(sorted(_project_candidate(point, obligation["mapping"]).items()))
        for point in cand_points if _objective(candidate, point) == cand_min
    }
    return {
        "passed": (ref_set == projected_set and order_counterexample
                   and ref_min == cand_min and ref_optimizers == cand_optimizers),
        "projected_feasible_equal": ref_set == projected_set,
        "objective_order_counterexample": order_counterexample,
        "optimal_value_equal": ref_min == cand_min,
        "projected_optimizer_set_equal": ref_optimizers == cand_optimizers,
    }


def replay(dataset: Mapping[str, Any], oracle: Mapping[str, Any]):
    records = dataset.get("records")
    obligations = oracle.get("obligations")
    if not isinstance(records, list) or not isinstance(obligations, dict):
        raise ValueError("Invalid dataset or oracle document")
    if oracle.get("dataset_sha256") != _digest(records):
        raise ValueError("Dataset no longer matches the frozen oracle obligations")

    results: dict[str, Any] = {}
    updated = deepcopy(dataset)
    all_passed = True
    for source, target in zip(records, updated["records"]):
        ids = source["evidence"]["certificate_ids"] + source["evidence"]["witness_ids"]
        if source["headline_verdict"] == "unresolved":
            ids = source["semantic_profile"]["feasible_projected"]["evidence_ids"]
        if len(ids) != 1 or ids[0] not in obligations:
            result = {"passed": False, "reason": "record must resolve to one oracle obligation"}
            evidence_id = ids[0] if ids else "missing"
        else:
            evidence_id = ids[0]
            obligation = obligations[evidence_id]
            claim = obligation["claim"]
            if claim == "equivalent":
                result = _replay_discrete_positive(source, obligation["mapping"])
            elif claim == "faulty":
                result = _replay_negative(source, obligation)
            elif claim == "profiled_boundary":
                result = _replay_boundary(source, obligation)
            else:
                result = {"passed": False, "reason": f"unknown claim {claim!r}"}
        results[source["record_id"]] = {"evidence_id": evidence_id, **result}
        all_passed = all_passed and bool(result.get("passed"))

    report = {
        "schema_version": "equiceval-bench-v1-independent-replay",
        "arithmetic": "exact_rational",
        "implementation_independence": "does_not_import_equiceval_modules",
        "dataset_sha256": _digest(records),
        "record_count": len(records),
        "passed_count": sum(bool(item.get("passed")) for item in results.values()),
        "all_passed": all_passed,
        "results": results,
    }
    replay_hash = _digest(report)
    if all_passed:
        for record in updated["records"]:
            record["evidence"]["independent_replay"] = "passed"
            record["evidence"]["replay_log_sha256"] = replay_hash
            for outcome in record["semantic_profile"].values():
                if isinstance(outcome, dict) and "verifier_status" in outcome:
                    outcome["verifier_status"] = "independent_exact_replay_passed"
        updated["independent_replay"] = {
            "report_sha256": replay_hash,
            "arithmetic": "exact_rational",
            "all_passed": True,
        }
    return updated, report


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=Path("output/equiceval_bench_v1/dataset.unverified.json"))
    parser.add_argument("--oracle", type=Path,
                        default=Path("output/equiceval_bench_v1/oracle_obligations.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("output/equiceval_bench_v1/dataset.verified.json"))
    parser.add_argument("--report", type=Path,
                        default=Path("output/equiceval_bench_v1/replay_report.json"))
    args = parser.parse_args(argv)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    oracle = json.loads(args.oracle.read_text(encoding="utf-8"))
    verified, report = replay(dataset, oracle)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not report["all_passed"]:
        print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
        return 1
    args.output.write_text(json.dumps(verified, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": True, "records": report["record_count"],
        "replay_report_sha256": _digest(report), "verified_dataset": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
