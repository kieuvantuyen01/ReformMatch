from copy import deepcopy
from unittest.mock import patch

import pytest

from src.utils.solver_wrapper import QueryBudget
from tools import reformmatch_structure as structure
from tools.reformmatch_next import data, run, study, verifier


def rename(model, side):
    clone = deepcopy(model)
    names = {n: f"{side}{7*i+19}" for i, n in enumerate(reversed(list(clone["variables"])))}
    clone["variables"] = {names[n]: v for n, v in clone["variables"].items()}
    clone["objective_coeffs"] = {names[n]: a for n, a in clone["objective_coeffs"].items()}
    clone["constraints"].reverse()
    for row in clone["constraints"]:
        row["coeffs"] = {names[n]: a for n, a in row["coeffs"].items()}
    return clone


@pytest.mark.parametrize(("family", "index", "relation"), [
    ("production", 1, "sparse_affine"),
    ("blending", 3, "continuous_projection"),
    ("knapsack_covering", 0, "objective_rows"),
])
def test_proposer_discovers_fresh_maps_after_opaque_rename(family, index, relation):
    good, bad = data.case(family, index, "development", relation)
    record = run.previous.normalized_record(good, "discovery")
    record["reference_ir"] = rename(record["reference_ir"], "reference")
    record["candidate_ir"] = rename(record["candidate_ir"], "candidate")
    info = structure.evaluate(record, task="discovery", budget_seconds=20,
                              config=study.settings(study.DEFAULT_STUDY), study=study.DEFAULT_STUDY)
    assert info["verdict"] == "certified"
    assert info["method"] == "reformmatch_structural"
    proof = info["proof"]
    ref, cand = record["reference_ir"], record["candidate_ir"]
    assert data.audit_mapping(ref, cand, proof["mapping"])["label"] is True
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay called solver")):
        assert verifier.replay(ref, cand, proof)
        assert not verifier.replay(ref, rename(bad["candidate_ir"], "candidate"), proof)


def test_row_matching_accepts_a_different_equality_basis():
    from fractions import Fraction
    from src.benchmark.verified_evaluation import ir_from_dict

    good, _ = data.case("transportation", 0, "development", "indexed_rename")
    ref = rename(good["reference_ir"], "reference")
    cand = rename(good["candidate_ir"], "candidate")
    first, second, *_ = [r for r in cand["constraints"] if r["sense"] == "=="]
    for name in first["coeffs"].keys() | second["coeffs"].keys():
        value = Fraction(second["coeffs"].get(name, 0)) + 2 * Fraction(first["coeffs"].get(name, 0))
        second["coeffs"][name] = str(value)
    second["constant"] = str(Fraction(second["constant"]) + 2 * Fraction(first["constant"]))
    cfg = study.settings(study.DEFAULT_STUDY)
    guess = next(structure.aligned(ir_from_dict(ref), ir_from_dict(cand), cfg, modulo_equalities=True))
    assert data.audit_mapping(ref, cand, guess)["label"] is True
    proof = verifier.Verifier().verify(ref, cand, guess, QueryBudget(10), settings=cfg)
    assert proof["verdict"] == "certified"
    assert verifier.replay(ref, cand, proof)
