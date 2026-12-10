"""Portable, solver-free replay of exact decisions. LLM metadata is not proof.

The producer may use a floating solver to discover certificates. This checker
only uses rational arithmetic and deterministic affine/continuous projection.
"""
from fractions import Fraction
from dataclasses import replace
from hashlib import sha256
import json
from math import isfinite

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.canonical_ir import CanonicalConstraint, build_projection_certificate
from src.equiceval.contracts import FEASIBLE_SET, OBJECTIVE_AFFINE
from src.equiceval.evidence import (
    check_implication_certificate, check_infeasibility_certificate,
    find_implication_certificate, point_is_feasible, point_violates, rows,
)
from src.equiceval.llm_mapping import MappingProposal, compile_mapping_proposal
from src.equiceval.mapping_synthesis import (
    GraphCandidateGenerator, RelationalMappingGrammar, collapse_exchangeable_candidate_sums,
)
from src.equiceval.objective_discrepancy import detect_positive_affine_alignment
from src.equiceval.mapping_image import check_candidate_image_certificate
from src.equiceval.affine_objective import check_objective_evidence, objective_counterexample, ObjectiveCounterexampleIndex


def digest(value):
    def clean(v):
        if isinstance(v, float) and not isfinite(v):
            return str(v)
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [clean(x) for x in v]
        return v
    return sha256(json.dumps(clean(value), sort_keys=True, separators=(",", ":"),
                             default=str, allow_nan=False).encode()).hexdigest()


def _point(value):
    return {n: Fraction(str(v)) for n, v in value.items()}


def _contradicts(reference, projected, witness):
    point = _point(witness.get("variable_assignment") or {})
    source, target = (projected, reference) if witness.get("direction") == "under_constraining" else (reference, projected)
    return (witness.get("direction") in {"under_constraining", "over_constraining"}
            and point_is_feasible(source, point, snap=False, tolerance=0)
            and point_violates(target, point, tolerance=0))


def _contains(source, target, evidence):
    if not point_is_feasible(source, _point(evidence.get("variable_assignment") or {}),
                             snap=False, tolerance=0):
        return False
    obligations = evidence.get("obligations") or []
    target_rows = rows(target)
    if len(obligations) != len(target_rows):
        return False
    for obligation, (_, row) in zip(obligations, target_rows):
        # Bind each certificate to the actual row, not a row supplied by caller.
        recorded = obligation.get("target_row") or {}
        if ({n: Fraction(str(v)) for n, v in recorded.get("coeffs", {}).items()}
                != {n: Fraction(str(v)) for n, v in row.coeffs.items()}
                or Fraction(str(recorded.get("constant", 0))) != Fraction(str(row.constant))):
            return False
        certificate = obligation.get("certificate")
        if certificate is None and not any(row.coeffs.values()) and row.constant <= 0:
            certificate = {"weights": {}}
        if not check_implication_certificate(source, row, certificate or {}):
            return False
    return True


def _projection(reference, candidate, proof, budget=None):
    diagnostic = proof["diagnostic"]
    recorded = diagnostic.get("mapping_synthesis", {}).get("raw_aggregate_relations") or {}
    if recorded:
        if proof.get("decision_scope") == "provided_mapping":
            raise ValueError("provided mapping forbids aggregate collapse")
        candidate, aggregates = collapse_exchangeable_candidate_sums(reference, candidate)
        if digest(aggregates) != digest(recorded):
            raise ValueError("aggregate relations do not match input columns")
    provenance = (diagnostic.get("mapping_certificate") or {}).get("proposal_provenance")
    if provenance:
        image_proofs = proof.setdefault("image_certificates", []) if budget is not None else (proof.get("image_certificates") or [])
        def implied(equations):
            for coefficients, constant in equations:
                for sign in (1, -1):
                    row = CanonicalConstraint("mapping_image", {n: sign*v for n, v in coefficients.items()}, -sign*constant, "<=")
                    if budget is not None:
                        cert = find_implication_certificate(reference, row, budget)
                        if cert is None:
                            return False, "image_not_certified"
                        image_proofs.append({"row": {"coeffs": row.coeffs, "constant": row.constant}, "certificate": cert})
                    else:
                        if not any(
                            digest(p["row"]) == digest({"coeffs": row.coeffs, "constant": row.constant})
                            and check_implication_certificate(reference, row, p["certificate"])
                            for p in image_proofs
                        ):
                            return False, "image_proof_missing"
            return True, ""
        proposal = MappingProposal(
            rank=int(provenance["proposal_rank"]), relation_types=tuple(provenance["relation_types"]),
            reference_from_candidate=provenance["reference_from_candidate"],
            project_out=tuple(provenance.get("project_out") or ()),
        )
        projection = compile_mapping_proposal(proposal, reference, candidate, tolerance=0,
                                               implied_equations_check=implied).certificate
    else:
        mapping = diagnostic["mapping"]
        provided_scope = proof.get("decision_scope") == "provided_mapping"
        overlap = set() if provided_scope else {
            n for n, k in mapping.get("relation_classes", {}).items() if k == "epigraph"
        }
        projection = build_projection_certificate(
            reference, candidate, mapping["affine_substitutions"], tolerance=0,
            allow_relational=True, strict_provided=True,
            overlap_candidates=overlap,
        )
        if provided_scope and projection.ref_eliminations:
            raise ValueError("provided mapping must not synthesize reference eliminations")
    if not projection.is_verified:
        raise ValueError("mapping cannot be independently reconstructed")
    return candidate, projection.project_ir(candidate, reference), projection


def make_proof(pair, diagnostic, mapping_config=None, budget=None):
    proof = {
        "schema_version": "equiceval-decision-proof-v1", "pair_id": pair.pair_id,
        "inputs_sha256": digest([pair.reference_ir, pair.candidate_ir]),
        "contract": pair.contract, "verdict": diagnostic["verdict"],
        "decision_scope": diagnostic.get("decision_scope"),
        "mapping_config": mapping_config.to_dict() if mapping_config else None,
        "diagnostic": {k: diagnostic.get(k) for k in (
            "mapping", "mapping_certificate", "mapping_synthesis", "right_evidence",
            "left_evidence", "structural_witness", "infeasibility_proof",
            "objective_alignment_evidence", "candidate_image_proof",
        )},
    }
    if (proof["verdict"] == "certified" and
            (diagnostic.get("mapping_certificate") or {}).get("proposal_provenance")):
        _projection(ir_from_dict(pair.reference_ir), ir_from_dict(pair.candidate_ir), proof, budget)
    # Round-trip to portable rational strings; hashes are independent of process.
    proof = json.loads(json.dumps(proof, default=str, allow_nan=False))
    proof["proof_sha256"] = digest(proof)
    return proof


def replay_decision(pair, proof):
    """No solver, network access or raw LLM response is needed here."""
    if not isinstance(proof, dict):
        return False, "malformed_proof"
    try:
        body = {k: v for k, v in proof.items() if k != "proof_sha256"}
        if proof.get("proof_sha256") != digest(body):
            return False, "proof_hash_mismatch"
        if (proof.get("schema_version") != "equiceval-decision-proof-v1"
                or proof.get("pair_id") != pair.pair_id or proof.get("contract") != pair.contract
                or proof.get("inputs_sha256") != digest([pair.reference_ir, pair.candidate_ir])):
            return False, "input_or_contract_mismatch"
        reference, candidate = ir_from_dict(pair.reference_ir), ir_from_dict(pair.candidate_ir)
        from src.equiceval.evaluator import EquiCEvalEvaluator
        diagnostic = proof["diagnostic"]
        structural = diagnostic.get("structural_witness")
        if structural:
            issue = EquiCEvalEvaluator._structural_issue(candidate)
            ok = (EquiCEvalEvaluator._structural_issue(reference) is None and issue is not None
                  and issue[2] == "false" and issue[0] == structural["reason_code"]
                  and digest(issue[1]) == digest(structural["details"]) and proof["verdict"] == "disproved")
            return ok, "structural_validation"
        if any(EquiCEvalEvaluator._structural_issue(ir) is not None for ir in (reference, candidate)):
            return False, "invalid_or_unsupported_input"
        emptiness = diagnostic.get("infeasibility_proof")
        if emptiness:
            side = emptiness.get("infeasible_side")
            if side not in {"reference", "candidate"}:
                return False, "invalid_infeasible_side"
            empty, nonempty = (reference, candidate) if side == "reference" else (candidate, reference)
            ok = (proof["verdict"] == "disproved"
                  and check_infeasibility_certificate(empty, emptiness["farkas"])
                  and point_is_feasible(nonempty, _point(emptiness["feasible_point"]), tolerance=0, snap=False))
            return ok, "rational_farkas_and_primal"
        if pair.contract not in {FEASIBLE_SET, OBJECTIVE_AFFINE}:
            return False, "replay_contract_not_supported"
        synthesis = diagnostic.get("mapping_synthesis") or {}
        has_provided_mapping = bool(pair.provided_substitutions)
        if proof["verdict"] == "disproved" and synthesis.get("reason") == "all-declared-mappings-refuted":
            if has_provided_mapping or proof.get("decision_scope") != "declared_mapping_grammar":
                return False, "grammar_refutation_conflicts_with_provided_mapping"
            config = proof.get("mapping_config")
            if not config or not synthesis.get("verification_complete") or not synthesis.get("enumeration_complete"):
                return False, "incomplete_mapping_search"
            candidate, aggregates = collapse_exchangeable_candidate_sums(reference, candidate)
            generator = GraphCandidateGenerator(config["graph_iterations"], config["max_candidates_per_variable"])
            grammar = RelationalMappingGrammar(config["max_group_size"], config["beam_width"], config["max_hypotheses"])
            iterator, state = grammar.stream(reference, candidate, generator.generate(reference, candidate))
            if state["universe_digest"] != synthesis.get("search_universe_digest"):
                return False, "grammar_digest_mismatch"
            bank = synthesis.get("witness_bank") or []
            objective_index = (ObjectiveCounterexampleIndex(reference, synthesis.get("objective_points") or [])
                               if pair.contract == OBJECTIVE_AFFINE else None)
            checked = 0
            for hypothesis in iterator:
                projection = build_projection_certificate(
                    reference, candidate, hypothesis.serializable_substitutions(), tolerance=0,
                    allow_relational=True, strict_provided=True,
                    overlap_candidates={n for n, r in hypothesis.relation_classes.items() if r == "epigraph"},
                )
                if not projection.is_verified:
                    return False, "mapping_not_refuted"
                # Objective disagreement at exactly feasible reference points is
                # already a necessary-condition refutation of this mapping. It
                # needs only the exact objective pullback, not constraint/FM work.
                objective_refuted = False
                if objective_index is not None:
                    obj = projection.project_objective(candidate, reference)
                    objective_only = replace(reference, objective_sense=candidate.objective_sense,
                                             objective_coeffs=obj.coeffs, objective_constant=obj.constant)
                    objective_refuted = objective_index.refutes(objective_only)
                if not objective_refuted:
                    projected = projection.project_ir(candidate, reference)
                    if not any(_contradicts(reference, projected, w) for w in bank):
                        return False, "mapping_refutation_missing"
                checked += 1
            return (state["complete"] and checked > 0
                    and checked == synthesis.get("hypotheses_tested")), "complete_grammar_refutation"
        if has_provided_mapping:
            if proof.get("decision_scope") != "provided_mapping":
                return False, "provided_mapping_scope_mismatch"
            if (diagnostic.get("mapping_certificate") or {}).get("proposal_provenance"):
                return False, "provided_mapping_forbids_proposal_provenance"
            recorded_mapping = diagnostic.get("mapping") or {}
            if "epigraph" in (recorded_mapping.get("relation_classes") or {}).values():
                return False, "provided_mapping_forbids_epigraph_overlap"
            def _canon_subs(exprs):
                return {n: ({v: Fraction(str(a)) for v, a in e["coeffs"].items() if Fraction(str(a))},
                            Fraction(str(e.get("constant", 0)))) for n, e in exprs.items()}
            if _canon_subs(pair.provided_substitutions) != _canon_subs(recorded_mapping["affine_substitutions"]):
                return False, "provided_mapping_substitution_mismatch"
        mapped_candidate, projected, projection = _projection(reference, candidate, proof)
        if not check_candidate_image_certificate(
                reference, mapped_candidate, projection, diagnostic.get("candidate_image_proof")):
            return False, "candidate_image_coverage_not_certified"
        if proof["verdict"] == "disproved":
            if not has_provided_mapping:
                return False, "provided_mapping_missing"
            if proof.get("decision_scope") not in {"provided_mapping", "declared_mapping_grammar"}:
                return False, "unjustified_negative_scope"
            # A selected inferred mapping is not a complete grammar proof.
            if proof.get("decision_scope") == "declared_mapping_grammar":
                return False, "selected_mapping_is_not_exhaustive"
            obj_ev = diagnostic.get("objective_alignment_evidence")
            if pair.contract == OBJECTIVE_AFFINE and obj_ev is not None:
                if obj_ev.get("status") in {"certified", "disproved"} and not check_objective_evidence(reference, projected, obj_ev):
                    return False, "invalid_objective_evidence"
            region_refuted = any(_contradicts(reference, projected, diagnostic.get(k) or {}) for k in ("right_evidence", "left_evidence"))
            obj_refuted = bool(
                pair.contract == OBJECTIVE_AFFINE
                and obj_ev and obj_ev.get("status") == "disproved"
                and check_objective_evidence(reference, projected, obj_ev)
            )
            return (region_refuted or obj_refuted), "fixed_map_counterexample"
        if proof["verdict"] != "certified":
            return False, "not_an_exact_decision"
        ok = (_contains(projected, reference, diagnostic.get("right_evidence") or {})
              and _contains(reference, projected, diagnostic.get("left_evidence") or {}))
        if pair.contract == OBJECTIVE_AFFINE:
            objective_evidence = diagnostic.get("objective_alignment_evidence")
            ok = ok and (
                objective_evidence.get("status") == "certified"
                and check_objective_evidence(reference, projected, objective_evidence)
                if objective_evidence else detect_positive_affine_alignment(reference, projected).is_resolved
            )
        return bool(ok), "rational_two_way_certificates"
    except (AttributeError, ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError) as exc:
        return False, f"malformed_or_unproved:{type(exc).__name__}:{exc}"
