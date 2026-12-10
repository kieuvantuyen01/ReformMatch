from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.canonical_ir import CanonicalConstraint
from src.experiment.fresh import analysis, oracle
from src.utils.solver_wrapper import QueryBudget
from tools.reformmatch_next import data, run, study, verifier


def test_index_permutation_is_verified_without_supplying_the_map():
    good, bad = data.case("transportation", 0, "development", "indexed_rename")
    context = study.settings(study.DEFAULT_STUDY)
    guesses = list(verifier.index_maps(ir_from_dict(good["reference_ir"]), ir_from_dict(good["candidate_ir"])))
    assert guesses == [good["supplied_mapping"]]
    result = verifier.evaluate(run.previous.normalized_record(good, "discovery"), task="discovery",
                               budget_seconds=10, config=context, study=study.DEFAULT_STUDY)
    proof = result["proof"]
    assert result["verdict"] == "certified"
    assert oracle.audit(good["reference_ir"], good["candidate_ir"], proof["mapping"])["label"] is True
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay called solver")):
        assert verifier.replay(good["reference_ir"], good["candidate_ir"], proof)
        assert not verifier.replay(good["reference_ir"], bad["candidate_ir"], proof)
        damaged = deepcopy(proof)
        damaged["profile"]["objective_affine"] = "false"
        assert not verifier.replay(good["reference_ir"], good["candidate_ir"], damaged)


def test_lattice_gap_uses_coefficients_instead_of_rhs_precision():
    ref, _ = data.reference("assignment", 0, "development")
    ir = ir_from_dict(ref)
    target = CanonicalConstraint("fractional", {"x_0_0": 2, "x_0_1": 4}, "-1/1000", "<=")
    result = verifier.integer_violation(ir, target)
    assert result.constraints[-1].constant == Fraction(2)
    assert result.constraints[-1].coeffs == {"x_0_0": -2, "x_0_1": -4}
    ref["variables"]["x_0_0"]["var_type"] = "continuous"
    assert verifier.integer_violation(ir_from_dict(ref), target) is None


def test_controlled_pair_oracles_are_independent_and_negatives_are_scoped():
    candidates = list(data.case("knapsack_covering", 1, "development", "objective_rows"))
    mapped = [data.check_controlled(item) for item in candidates]
    good, bad = mapped
    assert good["gold"]["nonemptiness"]["reference_nonempty"] is True
    assert good["gold"]["nonemptiness"]["candidate_nonempty"] is True
    assert analysis.label_for(good, "discovery") is True
    assert analysis.label_for(bad, "supplied") is False
    assert analysis.label_for(bad, "discovery") is None


def test_shared_proposals_use_remaining_budget(monkeypatch):
    good, _ = data.case("blending", 0, "development", "indexed_rename")
    observations = []
    def fake(self, reference, candidate, mapping, budget, *, settings):
        observations.append(budget.remaining)
        return {"verdict": "unknown"}
    monkeypatch.setattr(verifier.Verifier, "verify", fake)
    proposal = {"arrival_seconds": 119.5, "mapping": good["supplied_mapping"]}
    row = run.propose_and_verify(good, "sover_shared_v7", [proposal], 120, {})
    assert row["verdict"] == "unknown"
    assert len(observations) == 1 and 0 < observations[0] <= .5


def test_new_binary_proof_replays_and_preserves_its_input_binding():
    names = [f"item_{n}" for n in range(13)]
    domains = {n: data.design.variable("binary", 0, 1) for n in names}
    ref = data.design.model(domains, [data.design.row({names[0]: 2, names[1]: 4}, "-5/4")], {names[-1]: 1})
    cand = data.design.model(domains, [data.design.row({names[0]: 1, names[1]: 1})], {names[-1]: 1})
    supplied = data.design.mapping({n: {n: 1} for n in names}, True)
    config = study.settings(study.DEFAULT_STUDY)
    proof = verifier.Verifier().verify(ref, cand, supplied, QueryBudget(15), settings=config)
    assert proof["version"] == verifier.VERSION
    assert proof["verdict"] == "certified"
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay called solver")):
        assert verifier.replay(ref, cand, proof)
        damaged = deepcopy(proof)
        damaged["trees"]["backward"].clear()
        assert not verifier.replay(ref, cand, damaged)
