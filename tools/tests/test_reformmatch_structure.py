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


def test_lp_bounds_are_proposal_only():
    from fractions import Fraction
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.experiment.fresh.design import model, variable, row
    from tools.reformmatch_bounds import prepare
    from tools.reformmatch_next import integrated
    ref = model({"x": variable(upper="inf")}, [row({"x": 3}, -5)], {"x": 1})
    cand = model({"y": variable(upper="inf")}, [row({"y": 6}, -5)], {"y": 1})
    r, c = map(ir_from_dict, (ref, cand))
    assert prepare(r, c, 5, False)[2] == "missing_bounds"
    a, b, status = prepare(r, c, 5, True)
    assert status == "inferred"
    assert a.variables["x"].upper_bound == Fraction(5, 3)
    assert b.variables["y"].upper_bound == Fraction(5, 6)
    assert r.variables["x"].upper_bound == c.variables["y"].upper_bound == float("inf")
    cfg = study.settings(study.DEFAULT_STUDY)
    cfg["alignment"] = {"infer_bounds": True}
    trace = {}
    guess = next(structure.proposals(r, c, "G1", True, QueryBudget(10), settings=cfg, trace=trace))
    assert trace["stage"] == "direct" and trace["attempted_direct"]
    proof = integrated.Verifier().verify(ref, cand, guess, QueryBudget(10), settings=cfg)
    assert proof["verdict"] == "certified" and integrated.replay(ref, cand, proof)
    other = deepcopy(ref)
    other["variables"]["x"]["upper_bound"] = "5/3"
    assert not integrated.replay(other, cand, proof)


def test_bounds_fail_closed_and_handle_fixed_coordinates():
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.experiment.fresh.design import model, variable, row
    from tools.reformmatch_bounds import prepare
    def domain(rows):
        return ir_from_dict(model({"x": variable(upper="inf")}, rows, {"x": 1}))
    r = domain([])
    assert prepare(r, r, 5, True)[2] == "unbounded"
    assert prepare(r, r, 0, True)[2] == "limit"
    assert prepare(domain([row({"x": 1}, 0)]), r, 5, True)[2] == "width"
    assert prepare(domain([row({"x": 1}, 2)]), r, 5, True)[2] == "infeasible_relaxation"


def test_normalized_names_preserve_terms_and_reject_collisions():
    from src.experiment.fresh.design import model, variable, row
    from tools.run_alignment_study import normalize
    ir = model({"x_1_0": variable()}, [row({"x_1_0": 2}, -3)], {"x_1_0": 1})
    renamed = normalize(ir)
    assert renamed["objective_coeffs"] == {"x[1,0]": "1"}
    assert renamed["constraints"][0]["coeffs"] == {"x[1,0]": "2"}
    assert "x_1_0" in ir["variables"]
    ir["variables"]["x[1,0]"] = variable()
    with pytest.raises(ValueError):
        normalize(ir)
