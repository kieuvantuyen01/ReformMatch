#!/usr/bin/env python3
"""Evaluate saved EquivaMap/SOVER proposals with the same exact verifier.

This is a component experiment, not the native baseline. Failed proposals stay
unknown. It uses neither human labels nor LLM responses to construct a verdict.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json_atomic(destination, payload):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, default=str, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)


def load_checkpoints(directory, pairs, method, model_id):
    """Only atomic per-pair checkpoints are authoritative after an interruption."""
    from src.equiceval.replay import replay_decision, digest
    by_id = {pair.pair_id: pair for pair in pairs}
    saved = {}
    for checkpoint in sorted(directory.glob("*.json")):
        record = json.loads(checkpoint.read_text())
        row, proof = record["decision"], record["proof"]
        pair_id = row["pair_id"]
        if (pair_id not in by_id or pair_id in saved
                or checkpoint.name != digest(pair_id) + ".json"
                or row.get("model_id") != model_id
                or row.get("method") != method + "_proposals_shared_verifier"
                or row.get("verdict") not in {"certified", "unresolved"}):
            raise ValueError(f"Invalid or duplicate checkpoint: {checkpoint.name}")
        if row["verdict"] == "certified":
            if (not proof or row.get("proof_sha256") != proof.get("proof_sha256")
                    or proof.get("verdict") != "certified"
                    or not replay_decision(by_id[pair_id], proof)[0]):
                raise ValueError(f"Checkpoint proof failed replay: {pair_id}")
        elif proof is not None:
            raise ValueError(f"Unresolved checkpoint must not contain an accepted proof: {pair_id}")
        saved[pair_id] = record
    return saved


def write_journal_record(decision_file, proof_file, record):
    # A crash cannot commit a decision without first committing its checkpoint.
    if record["proof"] is not None:
        proof_file.write(json.dumps(record["proof"], default=str, allow_nan=False) + "\n")
        proof_file.flush()
    decision_file.write(json.dumps(record["decision"], allow_nan=False) + "\n")
    decision_file.flush()


def normalize_mapping(raw, reference_names, candidate_names):
    from src.equiceval.llm_mapping import MappingProposal
    if set(raw) != set(reference_names):
        raise ValueError("incomplete_reference_mapping")
    expressions, used = {}, set()
    for name, terms in raw.items():
        if not isinstance(terms, list) or not terms:
            raise ValueError("missing_mapping_terms")
        coefficients = {}
        for term in terms:
            if not isinstance(term, dict):
                raise ValueError("mapping_term_is_not_an_object")
            variable = term.get("variable")
            if variable not in candidate_names:
                raise ValueError("unknown_candidate_variable")
            coefficient = Fraction(str(term.get("coefficient", term.get("constant", 1))))
            coefficients[variable] = coefficients.get(variable, Fraction(0)) + coefficient
        coefficients = {n: str(v) for n, v in coefficients.items() if v}
        if not coefficients:
            raise ValueError("empty_affine_expression")
        used.update(coefficients)
        expressions[name] = {"coeffs": coefficients, "constant": "0"}
    return MappingProposal(1, ("aggregate", "scale"), expressions, tuple(sorted(set(candidate_names) - used)))


def verify_saved_proposal(pair, proposal, model_id, budget=None):
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.equiceval.llm_mapping import compile_mapping_proposal, reference_implies_equations
    from src.equiceval.directed_query import DirectedDiscrepancyEvaluator
    from src.equiceval.evaluator import combine_directions, EquiCEvalEvaluator
    from src.equiceval.semantic_profile import MappingCertificate
    from src.equiceval.objective_discrepancy import detect_positive_affine_alignment
    from src.equiceval.affine_objective import AffineObjectiveOracle
    from src.equiceval.replay import make_proof, replay_decision
    from src.utils.solver_wrapper import QueryBudget
    reference, candidate = ir_from_dict(pair.reference_ir), ir_from_dict(pair.candidate_ir)
    if any(EquiCEvalEvaluator._structural_issue(ir) is not None for ir in (reference, candidate)):
        return "unresolved", None, "invalid_or_unsupported_input"
    budget = budget if budget is not None else QueryBudget(180)
    compiled = compile_mapping_proposal(proposal, reference, candidate, tolerance=0,
        implied_equations_check=lambda equations: reference_implies_equations(reference, equations, budget, tolerance=0))
    if not compiled.certificate.is_verified:
        return "unresolved", None, compiled.certificate.reason
    from src.equiceval.mapping_image import find_candidate_image_certificate
    image = find_candidate_image_certificate(reference, candidate, compiled.certificate, budget)
    if image is None:
        return "unresolved", None, "candidate_image_coverage_not_certified"
    projected = compiled.certificate.project_ir(candidate, reference)
    verifier = DirectedDiscrepancyEvaluator()
    right = verifier.evaluate_delta_right(reference, projected, budget=budget)
    left = verifier.evaluate_delta_left(reference, projected, budget=budget)
    objective_evidence = AffineObjectiveOracle(reference, budget).evaluate(projected)
    if combine_directions(right, left) != "certified" or objective_evidence["status"] != "certified":
        return "unresolved", None, "proposal_not_exactly_verified"
    provenance = {"proposal_rank": proposal.rank, "relation_types": list(proposal.relation_types),
                  "reference_from_candidate": proposal.reference_from_candidate,
                  "project_out": list(proposal.project_out), "model_id": model_id,
                  "evidence_role": "proposal_only_not_semantic_evidence"}
    certificate = MappingCertificate.from_projection(compiled.certificate, proposal_provenance=provenance,
        exact_candidate_from_reference=compiled.exact_candidate_from_reference,
        exact_reference_from_candidate=proposal.reference_from_candidate)
    diagnostic = {"verdict": "certified", "decision_scope": "provided_mapping",
                  "mapping": compiled.certificate.to_dict(), "mapping_certificate": certificate.to_dict(),
                  "mapping_synthesis": {}, "right_evidence": right.to_dict(), "left_evidence": left.to_dict(),
                  "objective_alignment_evidence": objective_evidence, "candidate_image_proof": image}
    proof = make_proof(pair, diagnostic, budget=budget)
    passed, reason = replay_decision(pair, proof)
    return ("certified" if passed else "unresolved"), proof if passed else None, reason


def main():
    from src.experiment.adapters.common import load_pairs
    from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
    from src.equiceval.metrics import decision_metrics
    from src.equiceval.replay import digest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True, help="EquivaMap witnesses.jsonl or SOVER mappings.jsonl")
    parser.add_argument("--method", choices=("equivamap", "sover"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse committed pair checkpoints only when input, proposals and code match")
    args = parser.parse_args()
    manifest_path = args.proposals.parent / ("run.json" if args.method == "equivamap" else "manifest.json")
    if not manifest_path.exists():
        parser.error("Native run manifest is required to verify the proposer model")
    native_manifest = json.loads(manifest_path.read_text())
    declared = ((native_manifest.get("llm") or {}).get("config") or {}).get("model")
    if args.method == "sover":
        declared = (native_manifest.get("lock", {}).get("llm") or {}).get("model")
    if declared != args.model_id:
        parser.error(f"Proposer model mismatch: native run declares {declared!r}")
    pairs = load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    if not pairs or len({pair.pair_id for pair in pairs}) != len(pairs):
        parser.error("Empty dataset or duplicate pair IDs")
    from experiments.verified_proof_cache import file_digest
    from experiments.run_verified_development import source_digest
    lock = {"pairs_sha256": file_digest(args.pairs),
            "proposals_sha256": file_digest(args.proposals),
            "native_lock": native_manifest.get("lock", native_manifest.get("config")),
            "method": args.method, "model_id": args.model_id,
            "source_sha256": source_digest(), "solver_timeout_seconds": 180.0}
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if (not args.resume or previous.get("schema_version") != "equiceval-shared-proposals-run-v1"
                or previous.get("lock") != lock):
            parser.error("Resume requires identical input, proposals, model and source; retain the old run and use a new output directory")
    elif args.out.exists() and any(args.out.iterdir()):
        parser.error("Existing output has no compatible resume manifest; retain it and use a new output directory")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(manifest_path, {"schema_version": "equiceval-shared-proposals-run-v1", "lock": lock})
    proposals = {}
    for line in args.proposals.read_text().splitlines():
        item = json.loads(line)
        for mapping in item.get("mapping_history", [item.get("mapping")]):
            proposals.setdefault(item["pair_id"], []).append({**item, "mapping": mapping})
    checkpoint_dir = args.out / "records"
    checkpoint_dir.mkdir(exist_ok=True)
    saved = load_checkpoints(checkpoint_dir, pairs, args.method, args.model_id)
    # Rebuild derived journals from durable checkpoints, including recovery from
    # a partial last journal line. Raw native responses are never changed.
    with (args.out / "proofs.jsonl").open("w") as proof_file, (args.out / "decisions.jsonl").open("w") as decision_file:
        for pair in pairs:
            if pair.pair_id in saved:
                write_journal_record(decision_file, proof_file, saved[pair.pair_id])
        for index, pair in enumerate(pairs, 1):
            if pair.pair_id in saved:
                continue
            from src.utils.solver_wrapper import QueryBudget
            budget = QueryBudget(180)
            verdict, reason, proof = "unresolved", "no_proposal", None
            for item in proposals.get(pair.pair_id, []):
                if budget.remaining <= 0:
                    reason = "shared_pair_budget_exhausted"
                    break
                try:
                    if item.get("model_id", args.model_id) != args.model_id:
                        raise ValueError("proposal_model_mismatch")
                    hashes = item.get("input_sha256")
                    if hashes is None:
                        raise ValueError("proposal_input_hash_missing")
                    expected = digest([pair.reference_ir, pair.candidate_ir])
                    if isinstance(hashes, str) and hashes != expected:
                        raise ValueError("proposal_input_hash_mismatch")
                    if isinstance(hashes, dict):
                        from experiments.equivamap.ir_utils import ir_hashes
                        if hashes != ir_hashes({"reference_ir": pair.reference_ir, "candidate_ir": pair.candidate_ir}):
                            raise ValueError("proposal_input_hash_mismatch")
                    proposal = normalize_mapping(item["mapping"], pair.reference_ir["variables"], pair.candidate_ir["variables"])
                    verdict, proof, reason = verify_saved_proposal(pair, proposal, args.model_id, budget=budget)
                except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
                    reason = str(exc)
                if verdict == "certified":
                    break
            row = {"pair_id": pair.pair_id, "verdict": verdict, "reason": reason, "model_id": args.model_id,
                   "method": args.method + "_proposals_shared_verifier", "base_instance_id": pair.base_instance_id}
            if proof:
                row["proof_sha256"] = proof["proof_sha256"]
            record = {"decision": row, "proof": proof}
            write_json_atomic(checkpoint_dir / (digest(pair.pair_id) + ".json"), record)
            saved[pair.pair_id] = record
            write_journal_record(decision_file, proof_file, record)
            if index % 25 == 0:
                print(f"shared verifier {index}/{len(pairs)}", flush=True)
    if (source_digest() != lock["source_sha256"]
            or file_digest(args.pairs) != lock["pairs_sha256"]
            or file_digest(args.proposals) != lock["proposals_sha256"]):
        raise RuntimeError("Input, proposals or source changed during the shared run; results retained")
    summary = {"method": args.method + "_proposals_shared_verifier", "model_id": args.model_id,
               "metrics": decision_metrics([pair.label for pair in pairs],
                   [saved[pair.pair_id]["decision"]["verdict"] for pair in pairs]), "llm_calls": 0,
               "complete": True, "n_pairs": len(pairs),
               "pairs_sha256": lock["pairs_sha256"], "proposals_sha256": lock["proposals_sha256"],
               "decisions_sha256": file_digest(args.out / "decisions.jsonl"),
               "proofs_sha256": file_digest(args.out / "proofs.jsonl"),
               "scope": "mapping component; not a native baseline result"}
    write_json_atomic(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
