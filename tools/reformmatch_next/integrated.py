"""ReformMatch's shared verifier, including an exact LP containment fallback."""
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.replay import digest
from src.experiment.fresh import exact, exact_v5, method, verification
from tools import fresh_v6_verifier as region
from tools.reformmatch_next import verifier as original

VERSION = "reformmatch-projected-affine-v1"


def objective_context(reference, candidate, mapping):
    """Compare both objectives on the graph of the candidate-to-reference relation."""
    ref, cand = map(ir_from_dict, (reference, candidate))
    exact.validate_input(ref)
    exact.validate_input(cand)
    exact.validate_map(ref, cand, mapping)
    joint = exact.poly_ir(exact.rows(cand, "c:") + exact.relation_rows(mapping),
                          {**exact.renamed_variables(ref, "r:"), **exact.renamed_variables(cand, "c:")})

    def lift(model, side):
        return replace(joint, objective_sense=model.objective_sense,
                       objective_coeffs={side + n: a for n, a in model.objective_coeffs.items()},
                       objective_constant=model.objective_constant)

    return lift(ref, "r:"), lift(cand, "c:")


def check_affine(reference, candidate, mapping, budget):
    left, right = objective_context(reference, candidate, mapping)
    proof = exact_v5.equality_objective(left, right, budget)
    if proof is None:
        proof = original.RationalObjective(left, budget).evaluate(right)
    if proof["status"] == "unresolved":
        return "unknown", proof
    if not region.check_objective_evidence(left, right, proof):
        raise ValueError("Affine objective proof failed replay")
    return ("true" if proof["status"] == "certified" else "false"), proof


def continuous_pair(reference, candidate):
    ref, cand = map(ir_from_dict, (reference, candidate))
    return all(exact.kind(v) == "continuous" for model in (ref, cand) for v in model.variables.values())


def replay(reference, candidate, proof):
    if not isinstance(proof, dict) or not proof:
        return False
    if proof.get("version") != VERSION:
        if proof.get("kind") in {"projected_feasibility", "coordinate_region_counterexample"}:
            return False
        return original.replay(reference, candidate, proof)
    try:
        mapping, region_proof, objective = (proof[k] for k in ("mapping", "region", "objective"))
        if (proof["kind"] != "projected_affine_fallback" or proof["inputs"] != digest([reference, candidate])
                or region_proof.get("kind") not in {"projected_feasibility", "coordinate_region_counterexample"}
                or mapping != region_proof["mapping"] or not continuous_pair(reference, candidate)
                or proof["obligations"] != region_proof.get("obligations", {})
                or region_proof["version"] != region.VERSION or not region.replay(reference, candidate, region_proof)):
            return False
        feasibility = region_proof["profile"]["feasible_projected"]
        profile = dict(feasible_projected=feasibility, objective_affine="unknown",
                       optimal_value="unknown", optimizer_set="unknown")
        if feasibility == "true":
            left, right = objective_context(reference, candidate, mapping)
            if objective["status"] not in {"certified", "disproved"} or not region.check_objective_evidence(
                    left, right, objective):
                return False
            profile["objective_affine"] = "true" if objective["status"] == "certified" else "false"
        elif feasibility != "false" or objective is not None:
            return False
        return proof["profile"] == profile and proof["verdict"] == exact.verdict(profile)
    except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError, exact.Incomplete):
        return False


class Verifier(original.Verifier):
    def verify(self, reference, candidate, mapping, budget, *, projection="P1", settings=None):
        try:
            prior = super().verify(reference, candidate, mapping, budget, projection=projection, settings=settings)
        except exact.Incomplete as error:
            prior = None
            failure = error
        if prior and prior["verdict"] != "unknown":
            return prior
        if (projection == "P1" and budget.remaining > .001
                and (not prior or prior["profile"]["feasible_projected"] == "unknown")
                and continuous_pair(reference, candidate)):
            region_proof = region.region_only(reference, candidate, mapping, budget, settings)
            if region_proof:
                feasibility = region_proof["profile"]["feasible_projected"]
                objective_status, objective = "unknown", None
                if feasibility == "true":
                    objective_status, objective = check_affine(reference, candidate, mapping, budget)
                profile = dict(feasible_projected=feasibility, objective_affine=objective_status,
                               optimal_value="unknown", optimizer_set="unknown")
                verdict = exact.verdict(profile)
                if verdict != "unknown" and budget.remaining > 0:
                    self.paths["projected_affine_fallback_" + verdict] += 1
                    return dict(version=VERSION, kind="projected_affine_fallback", inputs=digest([reference, candidate]),
                                mapping=mapping, region=region_proof, objective=objective, profile=profile,
                                verdict=verdict, obligations=region_proof.get("obligations", {}))
        if prior is None:
            raise failure
        return prior


def evaluate(record, *, task, budget_seconds, config, proposals):
    evaluator = Verifier()
    with ExitStack() as stack:
        stack.enter_context(patch.object(verification, "verify", evaluator.verify))
        stack.enter_context(patch.object(verification, "replay_proof", replay))
        stack.enter_context(patch.object(method, "proposals", proposals))
        result = method.evaluate(record, "g1_p1_graph_feedback", task=task, seconds=budget_seconds, settings=config)
    result["verification_paths"] = dict(evaluator.paths)
    return result
