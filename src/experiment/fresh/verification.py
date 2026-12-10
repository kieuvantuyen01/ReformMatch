"""The shared semantic verifier and solver-free replay dispatch."""
from .exact import produce, replay, replay_prescreen, prescreen, Incomplete
from .config import protocol


def verify(reference, candidate, mapping, budget, *, projection="P1", settings=None):
    config = protocol(settings)
    if projection == "P1":
        if config["version"] == "equiceval-fresh-study-v5":
            from .exact_v5 import produce as produce_v5
            return produce_v5(reference, candidate, mapping, budget, config["projection_limits"])
        return produce(reference, candidate, mapping, budget, config["projection_limits"])
    if projection != "P0":
        raise ValueError("Unknown projection mode")
    from .method import p0
    return p0(reference, candidate, mapping, budget.remaining,
              max_hypotheses=config["resources"]["max_hypotheses"])


def replay_proof(reference, candidate, proof):
    if not isinstance(proof, dict) or not proof:
        return False
    if proof.get("version") == "fresh-p1-v3":
        from .exact_v5 import replay as replay_v5
        return replay_v5(reference, candidate, proof)
    if proof.get("kind") == "emptiness_mismatch":
        return replay_prescreen(reference, candidate, proof)
    if proof.get("kind") != "p0":
        return replay(reference, candidate, proof)
    if proof.get("version") != "fresh-p0-wrapper-v1":
        return False
    from src.experiment.adapters.common import Pair
    from src.equiceval.replay import replay_decision
    try:
        from .method import p0_expressions, p0_profile
        from fractions import Fraction
        def canonical(expressions):
            return {n: ({v: Fraction(str(a)) for v, a in e["coeffs"].items() if Fraction(str(a))},
                        Fraction(str(e.get("constant", 0)))) for n, e in expressions.items()}
        expressions = p0_expressions(reference, candidate, proof["mapping"])
        legacy_proof = proof["legacy_proof"]
        diagnostic = legacy_proof["diagnostic"]
        scope = legacy_proof.get("decision_scope")
        allowed_scopes = {"provided_mapping", "mapping_independent"} if diagnostic.get("infeasibility_proof") else {"provided_mapping"}
        if (scope not in allowed_scopes
                or (diagnostic.get("mapping_certificate") or {}).get("proposal_provenance")
                or (diagnostic.get("mapping_synthesis") or {}).get("reason") == "all-declared-mappings-refuted"
                or "epigraph" in (diagnostic["mapping"].get("relation_classes") or {}).values()):
            return False
        recorded = diagnostic["mapping"]["affine_substitutions"]
        if (canonical(expressions) != canonical(proof["legacy_pair"]["provided_substitutions"])
                or canonical(expressions) != canonical(recorded)
                or proof["profile"] != p0_profile(legacy_proof)):
            return False
        pair = Pair("provided", None, reference, candidate, None, "feasible_set_and_objective_affine",
                    expressions)
        passed, _ = replay_decision(pair, legacy_proof)
        return (passed and proof["verdict"] in {"certified", "disproved"}
                and proof["verdict"] == legacy_proof["verdict"])
    except (AttributeError, Incomplete, ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError):
        return False


def independent_audit(record, proof):
    from .oracle import audit, audit_emptiness
    oracle = (audit_emptiness(record["reference_ir"], record["candidate_ir"])
              if proof.get("kind") == "emptiness_mismatch" else
              audit(record["reference_ir"], record["candidate_ir"], proof["mapping"]))
    return {"replay": replay_proof(record["reference_ir"], record["candidate_ir"], proof), "oracle": oracle}
