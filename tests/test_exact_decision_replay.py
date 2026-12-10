from collections import Counter
from fractions import Fraction
from dataclasses import replace

from src.benchmark.verified_evaluation import ir_to_dict
from src.equiceval.canonical_ir import CanonicalIR, CanonicalVariable, CanonicalConstraint, _drop_implied_rows, _fourier_motzkin_eliminate
from src.equiceval.contracts import OBJECTIVE_AFFINE
from src.equiceval.directed_query import CounterexampleWitness
from src.equiceval.evidence import verified_point, point_is_feasible, find_infeasibility_certificate, check_infeasibility_certificate
from src.equiceval.mapping_synthesis import CounterexampleGuidedMappingSynthesizer, collapse_exchangeable_candidate_sums
from src.equiceval.mapping_config import MappingConfig
from src.equiceval.replay import replay_decision
from src.experiment.adapters.common import Pair
from src.experiment.adapters.equiceval_adapter import EquiCEvalAdapter
from src.utils.solver_wrapper import QueryBudget


def ir(name="p", upper=1):
    return CanonicalIR(name, {"x": CanonicalVariable("x", "continuous", 0, upper)}, [], "minimize", {"x": 1})


def test_near_parallel_and_small_constants_are_not_deleted():
    a = CanonicalConstraint("a", {"x": 1, "y": 1}, 0, "<=")
    b = CanonicalConstraint("b", {"x": 1, "y": 1.0000000005}, 0, "<=")
    assert len(_drop_implied_rows([a, b])) == 2
    tight = replace(a, name="tight", constant=1e-12)
    assert _drop_implied_rows([a, tight]) == [tight]


def test_fm_retains_tiny_nonzero_coefficient():
    a = CanonicalConstraint("a", {"z": 1, "x": 1e-15}, 0, "<=")
    b = CanonicalConstraint("b", {"z": -1}, 0, "<=")
    out = _fourier_motzkin_eliminate([a, b], "z")
    assert out[0].coeffs["x"] == Fraction(1, 10**15)


def test_exact_point_does_not_accept_slack_and_returns_reconstruction():
    assert not point_is_feasible(ir(upper=0), {"x": 5e-10}, snap=False)
    model = replace(ir(), constraints=[CanonicalConstraint("third", {"x": 3}, -1, "==")])
    point = verified_point(model, {"x": .3333333333333333})
    assert point == {"x": Fraction(1, 3)}
    assert point_is_feasible(model, point, snap=False)


def test_one_refuted_seven_unknown_never_proves_exhaustion():
    ref = replace(ir(), variables={n: CanonicalVariable(n, "binary", 0, 1) for n in ("x", "y")}, objective_coeffs={})
    cand = replace(ref, variables={n: CanonicalVariable(n, "binary", 0, 1) for n in ("a", "b")})
    class Verifier:
        n = 0
        def evaluate_delta_right(self, *args):
            self.n += 1
            return CounterexampleWitness("under_constraining", 0, {}, [], status="disproved" if self.n == 1 else "unresolved")
        def evaluate_delta_left(self, *args):
            return CounterexampleWitness("over_constraining", 0, {}, [])
    result = CounterexampleGuidedMappingSynthesizer(max_group_size=1, max_hypotheses=100, counterexample_feedback=False).synthesize(ref, cand, Verifier(), QueryBudget(30))
    assert result.search_complete
    assert not result.verification_complete
    assert result.status == "unresolved"
    assert Counter(x["status"] for x in result.trace) == {"disproved": 1, "unresolved": 7}


def test_farkas_replays_without_solver_and_rejects_mutation(monkeypatch):
    model = replace(ir(), constraints=[CanonicalConstraint("empty", {"x": 1}, 1, "<=")])
    certificate = find_infeasibility_certificate(model, QueryBudget(10))
    assert certificate
    monkeypatch.setattr(QueryBudget, "solve", lambda *a, **k: (_ for _ in ()).throw(AssertionError("solver called")))
    assert check_infeasibility_certificate(model, certificate)
    bad = {**certificate, "weights": {k: "-1" for k in certificate["weights"]}}
    assert not check_infeasibility_certificate(model, bad)


def test_core_proof_roundtrip_and_tamper_rejection(monkeypatch):
    pair = Pair("same", "test", ir_to_dict(ir()), ir_to_dict(ir()), True, OBJECTIVE_AFFINE)
    decision = EquiCEvalAdapter(mapping_config=MappingConfig()).score(pair)
    assert decision.diagnostics["verdict"] == "certified", decision.diagnostics.get("proof_check_reason")
    proof = decision.diagnostics["proof"]
    monkeypatch.setattr(QueryBudget, "solve", lambda *a, **k: (_ for _ in ()).throw(AssertionError("solver called")))
    assert replay_decision(pair, proof)[0]
    assert not replay_decision(pair, {**proof, "verdict": "disproved"})[0]
    assert not replay_decision(replace(pair, candidate_ir=ir_to_dict(ir(upper=2))), proof)[0]


def test_objective_only_refutation_never_needs_full_projection(monkeypatch):
    from src.equiceval.canonical_ir import ProjectionCertificate
    ref = CanonicalIR("ref", {n: CanonicalVariable(n, "binary", 0, 1) for n in ("x", "y")},
                      [], "minimize", {"x": 1, "y": 1})
    cand = replace(ref, variables={n: CanonicalVariable(n, "binary", 0, 1) for n in ("a", "b")},
                   objective_coeffs={})
    pair = Pair("nonconstant-vs-constant", "test", ir_to_dict(ref), ir_to_dict(cand), False, OBJECTIVE_AFFINE)
    decision = EquiCEvalAdapter(mapping_config=MappingConfig()).score(pair)
    proof = decision.diagnostics["proof"]
    assert proof["verdict"] == "disproved"
    assert proof["diagnostic"]["mapping_synthesis"]["reason"] == "all-declared-mappings-refuted"
    monkeypatch.setattr(ProjectionCertificate, "project_ir", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("constraint projection is unnecessary for this objective refutation")))
    assert replay_decision(pair, proof)[0]


def test_prescreen_has_farkas_and_primal_proof():
    candidate = replace(ir(), constraints=[CanonicalConstraint("empty", {"x": 1}, 1, "<=")])
    pair = Pair("empty", "test", ir_to_dict(ir()), ir_to_dict(candidate), False, OBJECTIVE_AFFINE)
    decision = EquiCEvalAdapter(mapping_config=MappingConfig(), feasibility_prescreen=True).score(pair)
    assert decision.diagnostics["verdict"] == "disproved", decision.diagnostics.get("proof_check_reason")
    assert replay_decision(pair, decision.diagnostics["proof"])[0]


def test_multiple_disjoint_column_groups_collapse_exactly():
    reference = replace(ir(), variables={n: CanonicalVariable(n, "continuous", 0, 2) for n in ("x", "y")}, objective_coeffs={"x": 1, "y": 2})
    candidate = replace(reference, variables={n: CanonicalVariable(n, "continuous", 0, 1) for n in ("a", "b", "c", "d")}, objective_coeffs={"a": 1, "b": 1, "c": 2, "d": 2})
    collapsed, groups = collapse_exchangeable_candidate_sums(reference, candidate)
    assert len(collapsed.variables) == len(groups) == 2
    assert all(v.upper_bound == 2 for v in collapsed.variables.values())


def test_rational_bounds_are_not_rounded_during_ingestion():
    from src.benchmark.verified_evaluation import ir_from_dict
    raw = ir_to_dict(ir())
    raw["variables"]["x"]["lower_bound"] = "1/3"
    raw["variables"]["x"]["upper_bound"] = 9007199254740993
    restored = ir_from_dict(raw)
    assert restored.variables["x"].lower_bound == Fraction(1, 3)
    assert restored.variables["x"].upper_bound == 9007199254740993


def test_sum_collapse_does_not_hide_an_empty_component_domain():
    reference = ir()
    candidate = replace(reference, variables={
        "a": CanonicalVariable("a", "continuous", 2, 1),
        "b": CanonicalVariable("b", "continuous", 0, 10)},
        objective_coeffs={"a": 1, "b": 1})
    collapsed, groups = collapse_exchangeable_candidate_sums(reference, candidate)
    assert collapsed is candidate
    assert groups == {}


def test_reference_reconstruction_keeps_thirds_and_nearby_constants():
    from src.equiceval.canonical_ir import _continuous_ref_reconstruction, _substitute_ref_constraint
    model = CanonicalIR("thirds", {
        n: CanonicalVariable(n, "continuous") for n in ("x", "r")
    }, [CanonicalConstraint("third", {"r": 3, "x": -1}, 0, "=="),
        CanonicalConstraint("nearby", {"r": 3, "x": -1}, -1e-15, "==")],
        "minimize", {"x": 1})
    proposals = _continuous_ref_reconstruction(model, "r", {"x": "y"}, 0)
    assert len(proposals) == 2
    assert proposals[0].coeffs == {"y": Fraction(1, 3)}
    assert proposals[1].constant == Fraction(1, 3 * 10**15)
    row = _substitute_ref_constraint(model.constraints[0], {"r": proposals[0]}, {"x": "y"}, 0)
    assert row.coeffs == {} and row.constant == 0


def test_bound_affine_grammar_keeps_exact_nonterminating_scale():
    from src.equiceval.mapping_synthesis import RelationalMappingGrammar
    choices = list(RelationalMappingGrammar._bound_affine_options(
        "y", CanonicalVariable("y", "continuous", .1, .2),
        "x", CanonicalVariable("x", "continuous", 0, .3), 0))
    assert choices[0].expression.coeffs == {"x": Fraction(1, 3)}
    assert choices[0].expression.constant == Fraction(1, 10)


def test_integer_auxiliary_cannot_be_eliminated_as_real():
    from src.equiceval.canonical_ir import build_projection_certificate
    ref = replace(ir(), objective_coeffs={})
    cand = replace(ref, variables={**ref.variables,
        'z': CanonicalVariable('z', 'integer', 0, 1)},
        constraints=[CanonicalConstraint('parity', {'x': 1, 'z': -2}, 0, '==')])
    certificate = build_projection_certificate(ref, cand, tolerance=0)
    assert not certificate.is_verified


def test_discrete_group_map_needs_an_image_certificate():
    from src.equiceval.canonical_ir import build_projection_certificate
    ref = replace(ir(), variables={n: CanonicalVariable(n, 'binary', 0, 1) for n in ('x','y')}, objective_coeffs={})
    cand = replace(ref, variables={'z': CanonicalVariable('z', 'integer', 0, 3)})
    cert = build_projection_certificate(ref, cand,
        {'z': {'coeffs': {'x': 1, 'y': 1}, 'constant': 0}}, tolerance=0,
        allow_relational=True, strict_provided=True)
    assert not cert.is_verified
    assert 'discrete-group-image-not-certified' in cert.unsupported_features


def test_reference_integer_reconstruction_cannot_drop_divisibility():
    from src.equiceval.canonical_ir import build_projection_certificate
    ref = replace(ir(), variables={n: CanonicalVariable(n, 'integer', 0, 3) for n in ('x','r')},
        objective_coeffs={'x':1},
        constraints=[CanonicalConstraint('divisibility', {'x':1,'r':-3}, 0, '==')])
    cand = replace(ref, variables={'x':ref.variables['x']},constraints=[])
    cert = build_projection_certificate(ref,cand,tolerance=0)
    assert not cert.is_verified


def test_strict_provided_maps_do_not_compute_unused_fingerprints(monkeypatch):
    import src.equiceval.canonical_ir as module
    def forbidden(*args,**kwargs):
        raise AssertionError('unused heuristic fingerprint')
    monkeypatch.setattr(module,'_unique_fingerprint_index',forbidden)
    cert=module.build_projection_certificate(ir(),ir(),{'x':{'coeffs':{'x':1},'constant':0}},
                                             tolerance=0,strict_provided=True)
    assert cert.is_verified
