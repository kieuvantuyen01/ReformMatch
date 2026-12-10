from dataclasses import replace
import importlib.util
from pathlib import Path
import pytest

from experiments.evaluate_external_proposals import normalize_mapping, verify_saved_proposal
from experiments.export_for_external_methods import build_problem_info, build_name_map
from src.benchmark.verified_evaluation import ir_to_dict
from src.equiceval.contracts import OBJECTIVE_AFFINE
from src.experiment.adapters.common import Pair
from tests.test_exact_decision_replay import ir


def test_external_proposal_can_certify_but_bad_mapping_never_creates_faulty():
    model = ir()
    pair = Pair("id", "unit", ir_to_dict(model), ir_to_dict(model), True, OBJECTIVE_AFFINE)
    proposal = normalize_mapping({"x": [{"variable": "x", "constant": 1}]}, {"x"}, {"x"})
    verdict, proof, reason = verify_saved_proposal(pair, proposal, "fixture")
    assert verdict == "certified", reason
    assert proof
    wrong = normalize_mapping({"x": [{"variable": "x", "coefficient": 2}]}, {"x"}, {"x"})
    verdict, _, _ = verify_saved_proposal(pair, wrong, "fixture")
    assert verdict == "unresolved"
    with pytest.raises(ValueError, match="incomplete"):
        normalize_mapping({}, {"x"}, {"x"})


def test_native_export_includes_variable_bounds():
    source = ir_to_dict(ir(upper=2))
    info = build_problem_info(source, "", build_name_map(source), "reference")
    code = [c["code"]["gurobipy"] for c in info["constraints"]]
    assert any("x <= 2" in c for c in code)
    assert any("x >= 0" in c for c in code)


def test_pinned_native_sover_on_identity_and_bound_difference():
    path = Path("external/baselines/sover_official/code/Sover_solver_final.py")
    if not path.exists():
        pytest.skip("Fetch the pinned SOVER source for external conformance tests")
    spec = importlib.util.spec_from_file_location("sover_conformance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def info(upper):
        source = ir_to_dict(ir(upper=upper))
        return build_problem_info(source, "", build_name_map(source), "test")
    mapping = {"x": [{"variable": "x", "constant": 1}]}
    assert module.verify_and_capture(info(1), info(1), mapping, {})[0] == "Pass"
    assert module.verify_and_capture(info(1), info(2), mapping, {})[0] == "Feasibility Mismatch"


def test_malformed_mapping_term_is_rejected_before_verification():
    with pytest.raises(ValueError, match='mapping_term_is_not_an_object'):
        normalize_mapping({'x': ['not-an-object']}, {'x'}, {'x'})


def test_saved_proposals_share_the_provided_pair_budget():
    from src.utils.solver_wrapper import QueryBudget
    model = ir()
    pair = Pair('budget', 'unit', ir_to_dict(model), ir_to_dict(model), True, OBJECTIVE_AFFINE)
    proposal = normalize_mapping({'x': [{'variable': 'x', 'constant': 1}]}, {'x'}, {'x'})
    budget = QueryBudget(0)
    verdict, proof, reason = verify_saved_proposal(pair, proposal, 'fixture', budget=budget)
    assert verdict == 'unresolved'
    assert proof is None
