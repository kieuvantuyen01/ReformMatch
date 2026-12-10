"""Common decision records; a native/heuristic prediction is not an exact proof."""
VERDICTS = {"certified", "disproved", "unknown", "unsupported", "absent"}
PROFILE_FIELDS = ("feasible_projected", "objective_affine", "optimal_value", "optimizer_set")


def result(record, method, task="discovery", *, scope=None, evidence_type="exact"):
    return {"version": "fresh-decision-v2", "record_id": record["record_id"],
            "method": method, "task": task,
            "scope": scope or ("provided_mapping" if task == "supplied" else "declared_mapping_grammar"),
            "mapping_source": "supplied" if task == "supplied" else "core",
            "evidence_type": evidence_type, "verdict": "unknown", "reason": "no_certificate",
            "profile": {k: "unknown" for k in PROFILE_FIELDS}, "mapping": None, "proof": None,
            "replay_passed": False, "first_certificate_seconds": None,
            "oracle_agreement": None, "independent_audit": None,
            "telemetry_complete": True, "grammar": None, "projection": None,
            "grammar_hash": None, "protocol_sha256": None,
            "hypotheses": 0, "pruned": 0, "verifier_calls": 0, "solver_calls": 0,
            "counterexamples": 0, "input_tokens": 0, "output_tokens": 0,
            "cost_usd": 0.0, "actual_cost_usd": 0.0, "elapsed_seconds": 0.0}


def accept(decision, proof, elapsed):
    decision.update(verdict=proof["verdict"], proof=proof, profile=proof["profile"],
                    mapping=proof.get("mapping"), replay_passed=True, reason="checked_evidence")
    if proof["verdict"] == "certified":
        decision["first_certificate_seconds"] = elapsed
    return decision


def abstain(decision, reason, verdict="unknown"):
    decision.update(verdict=verdict, reason=reason, mapping=None, proof=None, replay_passed=False,
                    first_certificate_seconds=None, profile={k: "unknown" for k in PROFILE_FIELDS})
    return decision
