#!/usr/bin/env python3
"""Replay Hybrid mapping certificates without reading any LLM raw response."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.contracts import OBJECTIVE_AFFINE
from src.equiceval.directed_query import DirectedDiscrepancyEvaluator
from src.equiceval.llm_mapping import (
    MappingProposal,
    compile_mapping_proposal,
    reference_implies_equations,
)
from src.equiceval.mapping_synthesis import collapse_exchangeable_candidate_sums
from src.equiceval.objective_discrepancy import detect_positive_affine_alignment
from src.equiceval.semantic_profile import MappingCertificate
from src.experiment.adapters.common import load_pairs
from src.utils.solver_wrapper import QueryBudget


def _combined(right, left):
    if "disproved" in (right.status, left.status):
        return "disproved"
    if right.status == left.status == "certified":
        return "certified"
    if all(item.status in {"certified", "within_tolerance"} for item in (right, left)):
        return "within_tolerance"
    return "unresolved"


def _exact_aggregates(raw_aggregates):
    return {
        virtual: {
            raw: str(Fraction(str(value)))
            for raw, value in sorted(expression.items())
        }
        for virtual, expression in sorted(raw_aggregates.items())
    }


def _certificate_records(payload):
    if payload.get("schema_version") == "equiceval-hybrid-certificate-manifest-v1":
        return list(payload.get("records") or [])
    # Backward compatibility for the very large v1 evaluation artifact.
    records = []
    for method_name, method in payload.get("methods", {}).items():
        for decision in method.get("decisions", []):
            diagnostic = decision.get("diagnostics") or {}
            certificate = diagnostic.get("mapping_certificate") or {}
            if certificate.get("proposal_provenance"):
                records.append({
                    "method": method_name,
                    "pair_id": decision["pair_id"],
                    "mapping_certificate": certificate,
                })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Refusing to overwrite existing replay report: {args.output}")

    pairs = {pair.pair_id: pair for pair in load_pairs(args.pairs, OBJECTIVE_AFFINE)}
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    records = []
    for item in _certificate_records(evaluation):
        method_name = item["method"]
        certificate = item.get("mapping_certificate") or {}
        provenance = certificate.get("proposal_provenance")
        if not provenance:
            continue
        pair_id = item["pair_id"]
        pair = pairs[pair_id]
        reference = ir_from_dict(pair.reference_ir)
        raw_candidate = ir_from_dict(pair.candidate_ir)
        candidate, raw_aggregates = collapse_exchangeable_candidate_sums(
            reference, raw_candidate
        )
        proposal = MappingProposal(
            rank=int(provenance["proposal_rank"]),
            relation_types=tuple(provenance["relation_types"]),
            reference_from_candidate=provenance["reference_from_candidate"],
            project_out=tuple(provenance.get("project_out") or ()),
        )
        replay = {
            "method": method_name,
            "pair_id": pair_id,
            "map_id": certificate.get("map_id"),
            "passed": False,
        }
        try:
            directed = DirectedDiscrepancyEvaluator(
                args.tolerance, args.seconds, use_certificates=True,
                stop_on_witness=False,
            )
            budget = QueryBudget(args.seconds, None)
            compiled = compile_mapping_proposal(
                proposal, reference, candidate,
                tolerance=max(1e-9, args.tolerance * 1e-3),
                implied_equations_check=(
                    lambda equations: reference_implies_equations(
                        reference, equations, budget, tolerance=args.tolerance
                    )
                ),
            )
            if not compiled.certificate.is_verified:
                raise ValueError(compiled.certificate.reason)
            from src.equiceval.mapping_image import find_candidate_image_certificate
            image = find_candidate_image_certificate(reference, candidate, compiled.certificate, budget)
            if image is None:
                raise ValueError("candidate_image_coverage_not_certified")
            projected = compiled.certificate.project_ir(candidate, reference)
            right = directed.evaluate_delta_right(reference, projected, None, budget)
            left = directed.evaluate_delta_left(reference, projected, None, budget)
            status = _combined(right, left)
            objective_ok = True
            if pair.contract == OBJECTIVE_AFFINE:
                objective_ok = detect_positive_affine_alignment(
                    reference, projected,
                    tolerance=max(1e-12, args.tolerance * 1e-3),
                ).is_resolved
            exact_raw_aggregates = _exact_aggregates(raw_aggregates)
            replayed_certificate = MappingCertificate.from_projection(
                compiled.certificate,
                search_universe_digest=certificate.get(
                    "search_universe_digest"
                ),
                search_complete=bool(certificate.get("search_complete")),
                raw_aggregate_relations=exact_raw_aggregates,
                proposal_provenance=provenance,
                exact_candidate_from_reference=(
                    compiled.exact_candidate_from_reference
                ),
                exact_reference_from_candidate=(
                    proposal.reference_from_candidate
                ),
            )
            replayed = replayed_certificate.to_dict()
            certificate_match = all(
                replayed.get(field) == certificate.get(field)
                for field in (
                    "map_id",
                    "candidate_from_reference",
                    "reference_from_candidate",
                    "candidate_auxiliaries",
                    "reference_eliminations",
                    "objective_projection",
                    "raw_aggregate_relations",
                )
            )
            replay.update({
                "status": status,
                "objective_contract_passed": objective_ok,
                "mapping_certificate_match": certificate_match,
                "raw_aggregate_relations_match": (
                    exact_raw_aggregates
                    == (certificate.get("raw_aggregate_relations") or {})
                ),
                "passed": (
                    status in {"certified", "within_tolerance"}
                    and objective_ok
                    and certificate_match
                ),
                "solver_calls": budget.to_dict().get("solver_calls"),
            })
        except Exception as exc:
            replay.update({
                "status": "replay_error",
                "error": f"{exc.__class__.__name__}:{exc}",
            })
        records.append(replay)

    report = {
        "schema_version": "equiceval-hybrid-certificate-replay-v1",
        "certificate_count": len(records),
        "passed_count": sum(record["passed"] for record in records),
        # Universal statement: when there are no rescued certificates there is
        # nothing to replay, so the replay gate passes vacuously.
        "all_passed": all(record["passed"] for record in records),
        "no_certificates": not records,
        "records": records,
        "raw_llm_responses_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "certificate_count", "passed_count", "all_passed"
    )}, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
