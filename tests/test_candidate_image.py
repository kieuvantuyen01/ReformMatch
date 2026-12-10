from copy import deepcopy
from dataclasses import replace

import pytest

from src.benchmark.verified_evaluation import ir_to_dict
from src.equiceval.canonical_ir import (
    CanonicalIR, CanonicalVariable, CanonicalConstraint, build_projection_certificate,
)
from src.equiceval.contracts import OBJECTIVE_AFFINE
from src.equiceval.evaluator import EquiCEvalEvaluator
from src.equiceval.mapping_image import (
    candidate_image_obligations, find_candidate_image_certificate,
    check_candidate_image_certificate,
)
from src.equiceval.replay import make_proof, replay_decision, digest
from src.experiment.adapters.common import Pair
from src.utils.solver_wrapper import QueryBudget


def models(envelope="correct", equality=False):
    ref = CanonicalIR("ref", {"x": CanonicalVariable("x", "continuous", 0, 1)},
                      [], "minimize", {"x": 1})
    cand = CanonicalIR("cand", {
        "y": CanonicalVariable("y", "continuous", 0, 1),
        "t": CanonicalVariable("t", "continuous", -float("inf"), float("inf")),
    }, [CanonicalConstraint("envelope", {"t": -1, **({"y": 1} if envelope == "correct" else {})},
                            0, "==" if equality else "<=")], "minimize", {"t": 1})
    return ref, cand


@pytest.mark.parametrize("envelope", ["correct", "wrong"])
def test_epigraph_section_cannot_prove_strict_equivalence(envelope):
    ref, cand = models(envelope)
    result = EquiCEvalEvaluator(contract=OBJECTIVE_AFFINE, solver_time_limit=5,
                               mapping_mode="graph_cegis", mapping_max_hypotheses=24).evaluate(
                                   ref, cand, run_precheck=False)
    assert result.verdict == "unresolved"
    assert result.mapping_certificate is None


def test_exact_candidate_equality_has_replayable_image_proof(monkeypatch):
    ref, cand = models(equality=True)
    projection = build_projection_certificate(
        ref, cand, {"y": {"coeffs": {"x": 1}, "constant": 0},
                    "t": {"coeffs": {"x": 1}, "constant": 0}},
        tolerance=0, allow_relational=True, strict_provided=True, overlap_candidates={"t"})
    assert projection.is_verified
    assert len(candidate_image_obligations(ref, cand, projection)) == 2
    certificate = find_candidate_image_certificate(ref, cand, projection, QueryBudget(5))
    assert certificate
    monkeypatch.setattr(QueryBudget, "solve", lambda *a, **k: pytest.fail("solver in replay"))
    assert check_candidate_image_certificate(ref, cand, projection, certificate)
    assert not check_candidate_image_certificate(ref, cand, projection, None)
    bad = deepcopy(certificate)
    bad["obligations"][0]["certificate"]["weights"] = {}
    assert not check_candidate_image_certificate(ref, cand, projection, bad)


def test_portable_epigraph_proof_cannot_omit_image_obligations(monkeypatch):
    ref, cand = models(equality=True)
    result = EquiCEvalEvaluator(contract=OBJECTIVE_AFFINE, solver_time_limit=5,
                               mapping_mode="graph_cegis", mapping_max_hypotheses=24).evaluate(
                                   ref, cand, run_precheck=False)
    assert result.verdict == "certified"
    pair = Pair("epi-equality", "test", ir_to_dict(ref), ir_to_dict(cand), True, OBJECTIVE_AFFINE)
    proof = make_proof(pair, result.to_diagnostic_vector())
    monkeypatch.setattr(QueryBudget, "solve", lambda *a, **k: pytest.fail("solver in replay"))
    assert replay_decision(pair, proof)[0]
    bad = deepcopy(proof)
    bad["diagnostic"].pop("candidate_image_proof")
    bad["proof_sha256"] = digest({k: v for k, v in bad.items() if k != "proof_sha256"})
    assert replay_decision(pair, bad) == (False, "candidate_image_coverage_not_certified")
    # A legacy proof's successful section checks cannot validate an inequality epigraph.
    _, loose = models()
    other = replace(pair, candidate_ir=ir_to_dict(loose))
    bad["inputs_sha256"] = digest([other.reference_ir, other.candidate_ir])
    bad["proof_sha256"] = digest({k: v for k, v in bad.items() if k != "proof_sha256"})
    assert not replay_decision(other, bad)[0]
