from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.canonical_ir import CanonicalConstraint
from src.experiment.fresh import exact
from src.utils.solver_wrapper import QueryBudget
from tools import fresh_v5_confirmation as v5
from tools import fresh_v6_verifier as verifier


def model(constraints, *, objective=None, kind="binary"):
    return {"problem_name": "fixture", "objective_sense": "minimize", "objective_coeffs": objective or {},
            "constraints": constraints, "variables": {
                n: {"var_type": kind, "lower_bound": 0, "upper_bound": 1} for n in ("x", "y")
            }}


def row(name, terms, constant, sense="<="):
    return {"name": name, "coeffs": terms, "constant": constant, "sense": sense}


def identity():
    return {"direction": "reference_from_candidate", "expressions": {
        name: {"coeffs": {name: "1"}, "constant": "0"} for name in ("x", "y")
    }}


def test_binary_split_replays_without_solver_and_rejects_missing_branch():
    source = ir_from_dict(model([row("fractional_cap", {"x": 1}, "-1/2")]))
    target = CanonicalConstraint("at_most_zero", {"x": Fraction(1)}, Fraction(0), "<=")
    proof = verifier.split_tree(source, target, QueryBudget(10), [128])
    assert proof["variable"] == "x"
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used a solver")):
        assert verifier.check_tree(source, target, proof, [128])
        assert not verifier.check_tree(source, target, {"variable": "x", "zero": proof["zero"]}, [128])
        assert not verifier.check_tree(source, target, proof, [1])
    assert verifier.split_tree(source, target, QueryBudget(0), [128]) is None


def test_binary_classification_respects_inequality_direction():
    source = model([row("lower_x", {"x": 1}, "-2", ">="),
                    row("lower_y", {"y": 1}, "0", ">="),
                    row("upper_y", {"y": 1}, "-1")], kind="integer")
    source["variables"]["x"].update(lower_bound=0, upper_bound=10)
    source["variables"]["y"].update(lower_bound=-10, upper_bound=10)
    assert verifier.binary_names(ir_from_dict(source)) == ["y"]


def test_emptiness_replay_rejects_nonbinary_split_on_feasible_integer_model():
    from tools.reformmatch_next import integrated

    source = model([row("lower_x", {"x": 1}, "-2", ">=")], kind="integer")
    source["variables"]["x"]["upper_bound"] = 10
    ir = ir_from_dict(source)
    branches = {name: {"implication": verifier.dual(verifier.fixed(ir, "x", value), verifier.CONTRADICTION,
                                                     QueryBudget(5), "test_empty_branch")}
                for name, value in (("zero", 0), ("one", 1))}
    assert all(branch["implication"] is not None for branch in branches.values())
    tree = {"variable": "x", **branches}
    proof = {"version": verifier.VERSION, "kind": "pair_emptiness", "inputs": verifier.digest([source, source]),
             "sides": {side: {"empty": tree} for side in ("reference", "candidate")},
             "profile": verifier.empty_profile(True), "verdict": "certified"}
    assert not integrated.replay(source, source, proof)


def test_legacy_replay_requires_confirmed_region_before_checking_objective(monkeypatch):
    from tools.reformmatch_next import integrated

    reference = model([], objective={"x": 1}, kind="continuous")
    candidate = model([], objective={"x": 1}, kind="continuous")
    proof = exact.produce(reference, candidate, identity(), QueryBudget(10))
    assert exact.replay(reference, candidate, proof)
    proof["obligations"]["forward"] = {"status": "unknown"}
    proof["profile"].update(feasible_projected="unknown")
    proof["verdict"] = "unknown"
    def fail(*args):
        raise AssertionError("Objective check ran before region confirmation")

    monkeypatch.setattr(exact, "check_objective_evidence", fail)
    assert not exact.replay(reference, candidate, proof)
    assert not integrated.replay(reference, candidate, proof)


def test_shared_affine_check_can_reduce_objectives_modulo_equalities(monkeypatch):
    from tools.reformmatch_next import integrated

    eq = [row("fixed_x", {"x": 1}, "-1", "==")]
    reference = model(eq, objective={"x": 1, "y": 1}, kind="continuous")
    candidate = model(eq, objective={"x": 5, "y": 2}, kind="continuous")

    def fail(*args):
        raise AssertionError("Exact equality reduction should settle the objective first")

    monkeypatch.setattr(integrated.original.RationalObjective, "evaluate", fail)
    status, evidence = integrated.check_affine(reference, candidate, identity(), QueryBudget(10))
    assert status == "true"
    assert (evidence["a"], evidence["b"]) == ("1/2", "-3/2")


def test_binary_projection_verifier_retains_separate_objective_profile():
    ref = model([row("fractional_cap", {"x": 1}, "-1/2")], objective={"y": 1})
    cand = model([row("integer_cap", {"x": 1}, "0")], objective={"y": 1})
    proof = verifier.binary_proof(ir_from_dict(ref), ir_from_dict(cand), identity(), QueryBudget(10), exact.LIMITS)
    proof.update(version=verifier.VERSION, inputs=verifier.digest([ref, cand]), mapping=identity())
    assert proof["verdict"] == "certified"
    assert proof["profile"]["optimal_value"] == "unknown"
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used a solver")):
        assert verifier.replay(ref, cand, proof)
        bad = deepcopy(proof)
        bad["profile"]["optimal_value"] = "true"
        assert not verifier.replay(ref, cand, bad)
        bad = deepcopy(proof)
        bad["trees"]["backward"] = []
        assert not verifier.replay(ref, cand, bad)


def test_both_empty_and_mismatch_replay():
    infeasible = model([row("bad", {"x": 1}, "-1/2", "==")])
    feasible = model([])
    both = verifier.empty_status(infeasible, infeasible, QueryBudget(10), proof_seconds=10)
    mismatch = verifier.empty_status(infeasible, feasible, QueryBudget(10), proof_seconds=10)
    assert both["verdict"] == "certified"
    assert both["profile"]["objective_affine"] == "not_applicable"
    assert mismatch["verdict"] == "disproved"
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used a solver")):
        assert verifier.replay(infeasible, infeasible, both)
        assert verifier.replay(infeasible, feasible, mismatch)
        assert not verifier.replay(infeasible, feasible, both)


def test_coordinate_guard_binary_holes_and_wrong_domain():
    ref = ir_from_dict(model([]))
    bad = identity()
    bad["expressions"]["x"]["coeffs"]["x"] = "2"
    assert not verifier.coordinate_bijection(ref, ref, bad)
    flip = identity()
    flip["expressions"]["x"] = {"coeffs": {"x": "-1"}, "constant": "1"}
    assert verifier.coordinate_bijection(ref, ref, flip, binary_only=True)
    other = ir_from_dict(model([], kind="continuous"))
    assert not verifier.coordinate_bijection(ref, other, identity())


def test_supplied_fixed_map_detects_objective_mismatch():
    config = v5.read(v5.PROTOCOL)
    ref = model([], objective={"x": 1}, kind="continuous")
    cand = model([], objective={"y": 1}, kind="continuous")
    proof = verifier.Verifier(with_binary=True).verify(ref, cand, identity(), QueryBudget(10), settings=config)
    assert proof["verdict"] == "disproved"
    assert verifier.replay(ref, cand, proof)


def test_integer_gap_closes_binary_row_and_keeps_real_relaxation_separate():
    src = ir_from_dict(model([row("fractional_cap", {"x": 1}, "-1/2")]))
    target = CanonicalConstraint("integer_row", {"x": Fraction(1)}, Fraction(0), "<=")
    proof = verifier.prove_row(src, target, QueryBudget(10))
    assert set(proof) == {"integer_violation"}
    with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used a solver")):
        assert verifier.replay_row(src, target, proof)
        relaxed = ir_from_dict(model([row("fractional_cap", {"x": 1}, "-1/2")], kind="continuous"))
        assert not verifier.replay_row(relaxed, target, proof)


def test_scoped_region_is_not_a_certificate_of_objective_agreement():
    config = v5.read(v5.PROTOCOL)
    ref = model([], objective={"x": 1}, kind="continuous")
    cand = model([], objective={"y": 1}, kind="continuous")
    for variant in verifier.REGION_VARIANTS:
        proof = verifier.region_only(ref, cand, identity(), QueryBudget(10), config, variant=variant)
        assert proof["profile"]["feasible_projected"] == "true"
        assert proof["profile"]["objective_affine"] == "not_applicable"
        with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used a solver")):
            assert verifier.replay(ref, cand, proof)


def test_integrated_fallback_replays_region_and_affine_objective(monkeypatch):
    import z3
    from tools.reformmatch_next import integrated

    monkeypatch.setattr(integrated.original.Verifier, "verify",
                        lambda *args, **kwargs: {"verdict": "unknown", "profile": {"feasible_projected": "unknown"}})
    config = v5.read(v5.PROTOCOL)
    ref = model([], objective={"x": 1}, kind="continuous")
    rescaled = model([], objective={"x": 2}, kind="continuous")
    changed = model([], objective={"y": 1}, kind="continuous")
    tighter = model([row("cap", {"x": 1}, "-1/2")], objective={"x": 1}, kind="continuous")
    for candidate, outcome in ((rescaled, "certified"), (changed, "disproved"), (tighter, "disproved")):
        proof = integrated.Verifier().verify(ref, candidate, identity(), QueryBudget(10), settings=config)
        assert proof["version"] == integrated.VERSION and proof["verdict"] == outcome
        with (patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used an optimizer")),
              patch.object(z3.Solver, "check", side_effect=AssertionError("Replay used SMT"))):
            assert integrated.replay(ref, candidate, proof)
            tampered = deepcopy(proof)
            tampered["mapping"]["expressions"]["x"]["constant"] = "1/2"
            assert not integrated.replay(ref, candidate, tampered)
            if proof["profile"]["feasible_projected"] == "true":
                assert not integrated.replay(ref, candidate, {**proof, "objective": None})


def test_coordinate_region_replay_checks_witness_and_unique_lift():
    ref = model([row("cap", {"x": 1}, "-1/4")], kind="continuous")
    cand = model([], kind="continuous")
    for direction, point in (("reference_from_candidate", "3/4"), ("candidate_from_reference", "1/3")):
        mapping = identity()
        mapping["direction"] = direction
        mapping["expressions"]["x"] = {"coeffs": {"x": "1/2"}, "constant": "1/4"}
        proof = {"version": verifier.VERSION, "kind": "coordinate_region_counterexample",
                 "mapping": mapping, "inputs": verifier.digest([ref, cand]), "verdict": "disproved",
                 "profile": verifier.region_profile_for_verdict("disproved"),
                 "witness": {"direction": "under_constraining", "point": {"x": point, "y": "0"}}}
        with patch.object(QueryBudget, "solve", side_effect=AssertionError("Replay used a solver")):
            assert verifier.replay(ref, cand, proof)
            assert not verifier.replay(ref, ref, proof)
            bad = deepcopy(proof)
            bad["witness"]["direction"] = "over_constraining"
            assert not verifier.replay(ref, cand, bad)
            bad = deepcopy(proof)
            bad["mapping"]["expressions"]["y"]["coeffs"] = {"x": "1"}
            assert not verifier.replay(ref, cand, bad)


def test_containment_can_refute_a_later_row_after_unknown(monkeypatch):
    from types import SimpleNamespace

    source = ir_from_dict(model([], kind="continuous"))
    target = ir_from_dict(model([row("loose", {"x": 1}, -1), row("tight", {"y": 1}, 0)], kind="continuous"))
    monkeypatch.setattr(exact, "find_implication_certificate", lambda *args: None)
    monkeypatch.setattr(QueryBudget, "solve", lambda *args, **kwargs: SimpleNamespace(variable_values={"x": 1, "y": 1}))
    assert exact.contained(source, target, QueryBudget(10))["status"] == "unknown"
    proof = exact.contained(source, target, QueryBudget(10), continue_rows=True)
    assert proof["status"] == "false"
    assert exact.check_contained(source, target, proof)
    target.constraints.pop()
    assert exact.contained(source, target, QueryBudget(10), continue_rows=True)["status"] == "unknown"


def test_shared_proposal_never_receives_a_fresh_verifier_budget(monkeypatch):
    from tools import fresh_v6_run as runner
    case = {"record_id": "fixture", "reference_ir": model([]), "candidate_ir": model([])}
    candidate = {"arrival_seconds": 119.75, "mapping": identity()}
    seen = []

    def verify(*args, **kwargs):
        seen.append(args[3].remaining)
        return {"verdict": "unknown"}

    monkeypatch.setattr(verifier, "V5_VERIFY", verify)
    answer = runner.score_proposals(case, "sover_shared_v5", [candidate], 120, v5.read(v5.PROTOCOL))
    assert answer["verdict"] == "unknown"
    assert len(seen) == 1 and 0 < seen[0] < .25


def test_exact_emptiness_recovers_rational_witnesses(monkeypatch):
    # Force the exact fallback rather than the floating-point producer.
    from types import SimpleNamespace
    ir = model([row("third", {"x": 3}, -1, "==")], kind="continuous")
    empty = model([row("empty", {"x": 1}, 1)], kind="continuous")
    monkeypatch.setattr(verifier, "find_implication_certificate", lambda *args: None)
    monkeypatch.setattr(QueryBudget, "solve", lambda *args, **kwargs: SimpleNamespace(variable_values={}))
    proof = verifier.empty_status(empty, ir, QueryBudget(10), proof_seconds=10)
    assert proof["verdict"] == "disproved"
    assert proof["sides"]["candidate"]["point"]["x"] == "1/3"
    assert verifier.replay(empty, ir, proof)


def test_analysis_scores_only_nonempty_positive_groups():
    from tools.fresh_v6 import analyze
    from tools import fresh_v6_run as runner
    from src.experiment.fresh.results import result

    records = [
        {"record_id": f"case{i}", "ancestor_id": f"base{i}", "family": "Bench4Opt", "cohort": "natural",
         "reference_ir": {"variables": dict.fromkeys(range((10, 80, 30)[i]))},
         "gold": {"supplied_map": True, "discovery_positive": True, "profile": {"feasible_projected": "true"}}}
        for i in range(3)
    ]
    methods = (*runner.ARMS, runner.HYBRID, *runner.SOLVERS,
               *(f"{name}_shared_{arm}" for name in runner.COMPARATORS for arm in ("v5", "v6")))
    decisions = []
    emptiness = []
    for i, case in enumerate(records):
        for method in (*runner.ARMS, runner.CONTROL):
            decisions.append(result(case, method, "supplied"))
        for method in methods:
            row = result(case, method, evidence_type="native" if method in runner.SOLVERS else "exact")
            if method == runner.FULL and i < 2:
                row.update(verdict="certified", first_certificate_seconds=.01, replay_passed=True, oracle_agreement=True)
            decisions.append(row)
        emptiness.append(dict(record_id=case["record_id"], emptiness=None,
                              independent={"value": {"reference_nonempty": i < 2, "candidate_nonempty": i < 2}}))
    payload = dict(decisions=decisions, regions=[], emptiness=emptiness)
    design = dict(external_controls=["sover_shared_v6", "equivamap_shared_v6"],
                  confidence=.95, repeats=100, minimum_effect=.05, minimum_positive_bases=2)
    summary = analyze(records, payload, design)
    assert summary["discovery_by_reference_size"]["65–128"][runner.FULL]["certified"] == 1
    assert summary["discovery_by_reference_size"]["17–64"][runner.FULL]["coverage"] is None
    assert summary["positive_nonempty_pairs"] == summary["positive_nonempty_bases"] == 2
    assert summary["supplied"][runner.FULL]["fpr"]["denominator"] == 3
    assert summary["discovery"][runner.FULL]["coverage"] == 1
    assert summary["clear_improvement"]


def test_exact_region_fallback_replays_signed_offset_and_rejects_tampering(monkeypatch):
    ref = model([], objective={"x": 1}, kind="continuous")
    mapping = identity()
    mapping["expressions"]["x"] = {"coeffs": {"x": "-1"}, "constant": "1"}
    monkeypatch.setattr(verifier, "coordinate_region_witness", lambda *args: None)
    monkeypatch.setattr(exact, "contained", lambda *args, **kwargs: {"status": "unknown"})
    for constraints, outcome in (([], "certified"), ([row("cap", {"x": 3}, -1)], "disproved")):
        cand = model(constraints, objective={"y": 1}, kind="continuous")
        proof = verifier.region_only(ref, cand, mapping, QueryBudget(10), v5.read(v5.PROTOCOL))
        assert proof["verdict"] == outcome
        assert proof["profile"]["objective_affine"] == "not_applicable"
        with patch.object(verifier, "rational_query", side_effect=AssertionError("Solver used during replay")):
            assert verifier.replay(ref, cand, proof)
            bad = deepcopy(proof)
            for evidence in bad["obligations"].values():
                if evidence["status"] == "false":
                    evidence["point"] = {}
                elif evidence["status"] == "true":
                    evidence["certificates"] = []
            assert not verifier.replay(ref, cand, bad)


def test_p0_replay_rejects_proposal_provenance_bogus_version_and_forged_objective():
    from src.equiceval.replay import digest as eq_digest
    from src.experiment.fresh import method
    from tools.reformmatch_next import integrated

    ref = {"problem_name": "r", "objective_sense": "minimize", "objective_coeffs": {"x1": 1, "x2": 2},
           "objective_constant": 0, "constraints": [],
           "variables": {"x1": {"var_type": "continuous", "lower_bound": 0, "upper_bound": 1},
                         "x2": {"var_type": "continuous", "lower_bound": 0, "upper_bound": 2}}}
    cand = {"problem_name": "c", "objective_sense": "minimize", "objective_coeffs": {"y1": 1, "y2": 2},
            "objective_constant": 0, "constraints": [],
            "variables": {"y1": {"var_type": "continuous", "lower_bound": 0, "upper_bound": 1},
                          "y2": {"var_type": "continuous", "lower_bound": 0, "upper_bound": 2}}}
    true_map = {"direction": "reference_from_candidate", "expressions": {
        "x1": {"coeffs": {"y1": "1"}, "constant": "0"}, "x2": {"coeffs": {"y2": "1"}, "constant": "0"}}}
    false_map = {"direction": "reference_from_candidate", "expressions": {
        "x1": {"coeffs": {"y2": "1"}, "constant": "0"}, "x2": {"coeffs": {"y1": "1"}, "constant": "0"}}}
    real_p0 = method.p0(ref, cand, true_map, 10)
    assert real_p0["verdict"] == "certified" and integrated.replay(ref, cand, real_p0)

    # 1. Forged proposal_provenance binding bypass
    false_exprs = method.p0_expressions(ref, cand, false_map)
    forged = deepcopy(real_p0)
    forged["mapping"] = false_map
    forged["legacy_pair"]["provided_substitutions"] = false_exprs
    lp = forged["legacy_proof"]
    lp["diagnostic"]["mapping"]["affine_substitutions"] = false_exprs
    lp["diagnostic"]["mapping_certificate"]["proposal_provenance"] = {
        "proposal_rank": 0, "relation_types": ["bijection"],
        "reference_from_candidate": true_map["expressions"], "project_out": [],
    }
    lp.pop("proof_sha256", None)
    lp["proof_sha256"] = eq_digest(lp)
    assert not integrated.replay(ref, cand, forged)

    # 2. Bogus wrapper version
    bogus_ver = deepcopy(real_p0)
    bogus_ver["version"] = "bogus-version"
    assert not integrated.replay(ref, cand, bogus_ver)

    # 3. Unverified objective disproof attached to a region counterexample
    tighter = deepcopy(cand)
    tighter["variables"]["y2"]["upper_bound"] = 1
    disproved_p0 = method.p0(ref, tighter, true_map, 10)
    assert disproved_p0["verdict"] == "disproved" and integrated.replay(ref, tighter, disproved_p0)
    forged_obj = deepcopy(disproved_p0)
    forged_obj["profile"]["objective_affine"] = "false"
    lp2 = forged_obj["legacy_proof"]
    lp2["diagnostic"]["objective_alignment_evidence"] = {"status": "disproved"}
    lp2.pop("proof_sha256", None)
    lp2["proof_sha256"] = eq_digest(lp2)
    assert not integrated.replay(ref, tighter, forged_obj)


def test_integrated_replay_rejects_zero_division_and_wrapped_emptiness():
    from tools.reformmatch_next import integrated

    ref = model([], objective={"x": 1}, kind="continuous")
    rp = verifier.region_only(ref, ref, identity(), QueryBudget(10), v5.read(v5.PROTOCOL))
    bad_zero = {
        "version": integrated.VERSION, "kind": "projected_affine_fallback",
        "inputs": verifier.digest([ref, ref]), "mapping": identity(),
        "region": rp, "obligations": rp["obligations"],
        "objective": {"status": "certified", "a": "1/0", "b": "0"},
        "profile": {"feasible_projected": "true", "objective_affine": "true",
                    "optimal_value": "unknown", "optimizer_set": "unknown"},
        "verdict": "certified",
    }
    assert not integrated.replay(ref, ref, bad_zero)

    infeas = model([row("bad", {"x": 1}, 1)], objective={"x": 1}, kind="continuous")
    ep = verifier.empty_status(infeas, ref, QueryBudget(10), proof_seconds=10)
    wrapped = {
        "version": integrated.VERSION, "kind": "projected_affine_fallback",
        "inputs": verifier.digest([infeas, ref]), "mapping": {"garbage": True},
        "region": {**ep, "mapping": {"garbage": True}}, "obligations": {}, "objective": None,
        "profile": {"feasible_projected": "false", "objective_affine": "unknown",
                    "optimal_value": "unknown", "optimizer_set": "unknown"},
        "verdict": "disproved",
    }
    assert not integrated.replay(infeas, ref, wrapped)


def test_prescreen_replay_rejects_malformed_zero_division():
    infeas = model([row("bad", {"x": 1}, 1)], objective={"x": 1}, kind="continuous")
    feas = model([], objective={"x": 1}, kind="continuous")
    proof = exact.prescreen(infeas, feas, QueryBudget(10))
    assert proof is not None and exact.replay_prescreen(infeas, feas, proof)
    tampered = deepcopy(proof)
    tampered["feasible_point"]["x"] = "1/0"
    assert not exact.replay_prescreen(infeas, feas, tampered)


def test_p0_and_replay_reject_rank_deficient_candidate_from_reference():
    from src.experiment.fresh import method, verification
    from tools.reformmatch_next import integrated

    ref = {
        "problem_name": "strip_2d",
        "variables": {
            "x1": {"name": "x1", "var_type": "continuous", "lower_bound": float("-inf"), "upper_bound": float("inf")},
            "x2": {"name": "x2", "var_type": "continuous", "lower_bound": float("-inf"), "upper_bound": float("inf")},
        },
        "constraints": [
            {"name": "c1", "coeffs": {"x1": 1.0, "x2": 1.0}, "sense": "<=", "constant": -1.0},
            {"name": "c2", "coeffs": {"x1": 1.0, "x2": 1.0}, "sense": ">=", "constant": 0.0},
        ],
        "objective_sense": "minimize",
        "objective_coeffs": {"x1": 1.0, "x2": 1.0},
        "objective_constant": 0.0,
    }
    cand = {
        "problem_name": "interval_1d",
        "variables": {"y1": {"name": "y1", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0}},
        "constraints": [],
        "objective_sense": "minimize",
        "objective_coeffs": {"y1": 1.0},
        "objective_constant": 0.0,
    }
    rank_deficient = {
        "direction": "candidate_from_reference",
        "expressions": {"y1": {"coeffs": {"x1": "1", "x2": "1"}, "constant": "0"}},
    }
    try:
        method.p0(ref, cand, rank_deficient, 10)
        assert False, "method.p0 must reject rank-deficient candidate_from_reference mappings"
    except exact.Incomplete:
        pass
    forged_p0 = {
        "version": "fresh-p0-wrapper-v1",
        "kind": "p0",
        "mapping": rank_deficient,
        "verdict": "certified",
        "profile": {"feasible_projected": "true", "objective_affine": "true",
                    "optimal_value": "unknown", "optimizer_set": "unknown"},
        "legacy_proof": {"verdict": "certified", "diagnostic": {}},
        "legacy_pair": {"provided_substitutions": rank_deficient["expressions"]},
    }
    assert not verification.replay_proof(ref, cand, forged_p0)
    assert not verifier.replay(ref, cand, forged_p0)
    assert not integrated.replay(ref, cand, forged_p0)


def test_replays_reject_unknown_verdict_proofs():
    from src.experiment.fresh import exact_v5
    from tools.reformmatch_next import integrated

    ref = model([], objective={"x": 1}, kind="continuous")
    mapping = identity()
    base = exact.produce(ref, ref, mapping, QueryBudget(10))
    unk_exact = deepcopy(base)
    unk_exact["verdict"] = "unknown"
    unk_exact["objective"] = None
    unk_exact["obligations"] = {k: {"status": "unknown"} for k in unk_exact["obligations"]}
    unk_exact["profile"] = {"feasible_projected": "unknown", "objective_affine": "absent",
                            "optimal_value": "unknown", "optimizer_set": "unknown"}
    assert not exact.replay(ref, ref, unk_exact)

    base_v5 = exact_v5.produce(ref, ref, mapping, QueryBudget(10))
    unk_v5 = deepcopy(base_v5)
    unk_v5["verdict"] = "unknown"
    unk_v5["objective"] = None
    unk_v5["obligations"] = {k: {"status": "unknown"} for k in unk_v5["obligations"]}
    unk_v5["profile"] = {"feasible_projected": "unknown", "objective_affine": "absent",
                         "optimal_value": "unknown", "optimizer_set": "unknown"}
    assert not exact_v5.replay(ref, ref, unk_v5)

    reg = verifier.region_only(ref, ref, mapping, QueryBudget(10), v5.read(v5.PROTOCOL))
    unk_reg = deepcopy(reg)
    unk_reg["verdict"] = "unknown"
    unk_reg["obligations"] = {k: {"status": "unknown"} for k in unk_reg["obligations"]}
    unk_reg["profile"] = {"feasible_projected": "unknown", "objective_affine": "absent",
                          "optimal_value": "unknown", "optimizer_set": "unknown"}
    assert not verifier.replay(ref, ref, unk_reg)
    assert not integrated.replay(ref, ref, unk_reg)


def test_project_ir_eliminates_ge_constraints_and_evidence_checks_variable_support():
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.equiceval.canonical_ir import AffineExpression, CanonicalConstraint, ProjectionCertificate
    from src.equiceval.evidence import check_implication_certificate

    ref = ir_from_dict(model([], objective={"x": 1}, kind="continuous"))
    cand_d = model([], objective={"y": 1}, kind="continuous")
    cand_d["variables"] = {
        "y": {"name": "y", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
        "s": {"name": "s", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0, "is_auxiliary": True},
    }
    cand_d["constraints"] = [{"name": "ge_aux", "coeffs": {"s": 1.0}, "sense": ">=", "constant": -10.0}]
    cand = ir_from_dict(cand_d)
    cert = ProjectionCertificate(
        is_verified=True,
        variable_map={"y": "x"},
        affine_substitutions={"y": AffineExpression({"x": 1.0}, 0.0)},
        existential_variables={"s": "continuous"},
    )
    projected = cert.project_ir(cand, ref)
    assert all("s" not in c.coeffs for c in projected.constraints)

    bad_source = ir_from_dict(model([{"name": "ghost", "coeffs": {"x": 1.0, "s": 1.0}, "sense": "<=", "constant": 0.0}],
                                    objective={"x": 1}, kind="continuous"))
    target = CanonicalConstraint("t", {"x": 1.0}, 0.0, "<=")
    assert not check_implication_certificate(bad_source, target, {"weights": {"ghost": "1"}})


def test_ir_from_dict_none_lower_bound_is_negative_infinity():
    from math import isinf
    from src.benchmark.verified_evaluation import ir_from_dict

    ir = ir_from_dict({
        "problem_name": "unbounded",
        "variables": {"x": {"name": "x", "var_type": "continuous", "lower_bound": None, "upper_bound": None}},
        "constraints": [],
        "objective_sense": "minimize",
        "objective_coeffs": {"x": 1.0},
        "objective_constant": 0.0,
    })
    assert isinf(ir.variables["x"].lower_bound) and ir.variables["x"].lower_bound < 0
    assert isinf(ir.variables["x"].upper_bound) and ir.variables["x"].upper_bound > 0


def test_p0_and_replay_decision_block_epigraph_overlap_and_grammar_refutation_bypass():
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.equiceval.canonical_ir import build_projection_certificate
    from src.equiceval.evidence import find_implication_certificate, rows as ev_rows
    from src.equiceval.mapping_config import MappingConfig
    from src.equiceval.replay import digest as eq_digest, replay_decision
    from src.experiment.adapters.common import Pair
    from src.experiment.adapters.equiceval_adapter import EquiCEvalAdapter
    from src.experiment.fresh import method, verification
    from tools.reformmatch_next import integrated

    # 1. Forged relation_classes={'x2': 'epigraph'} must not certify inequivalent models
    ref = {
        "problem_name": "seg",
        "variables": {
            "x1": {"name": "x1", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
            "x2": {"name": "x2", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
        },
        "constraints": [{"name": "sum1", "coeffs": {"x1": 1.0, "x2": 1.0}, "sense": "==", "constant": -1.0}],
        "objective_sense": "minimize", "objective_coeffs": {"x1": 1.0}, "objective_constant": 0.0,
    }
    cand = {
        "problem_name": "sq",
        "variables": {
            "x1": {"name": "x1", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
            "x2": {"name": "x2", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
        },
        "constraints": [],
        "objective_sense": "minimize", "objective_coeffs": {"x1": 1.0}, "objective_constant": 0.0,
    }
    id_map = {
        "direction": "candidate_from_reference",
        "expressions": {"x1": {"coeffs": {"x1": "1"}, "constant": "0"},
                        "x2": {"coeffs": {"x2": "1"}, "constant": "0"}},
    }
    real_same = method.p0(ref, ref, id_map, 10)
    forged = deepcopy(real_same)
    lp = forged["legacy_proof"]
    lp["inputs_sha256"] = eq_digest([ref, cand])
    lp["diagnostic"]["mapping"]["relation_classes"] = {"x1": "bijection", "x2": "epigraph"}
    lp.pop("proof_sha256", None)
    lp["proof_sha256"] = eq_digest(lp)
    pair1 = Pair("provided", None, ref, cand, None, "feasible_set_and_objective_affine", id_map["expressions"])
    assert not replay_decision(pair1, lp)[0]
    assert not verification.replay_proof(ref, cand, forged)
    assert not integrated.replay(ref, cand, forged)
    r_ir, c_ir = ir_from_dict(ref), ir_from_dict(cand)
    assert not build_projection_certificate(
        r_ir, c_ir, id_map["expressions"], tolerance=0, allow_relational=True,
        strict_provided=True, overlap_candidates={"x2"},
    ).is_verified

    # 2. all-declared-mappings-refuted must not refute a valid supplied mapping outside G0
    r_eq = {
        "problem_name": "r_eq",
        "variables": {"x": {"name": "x", "var_type": "continuous", "lower_bound": 1.0, "upper_bound": float("inf")}},
        "constraints": [], "objective_sense": "minimize", "objective_coeffs": {"x": 1.0}, "objective_constant": 0.0,
    }
    c_eq = {
        "problem_name": "c_eq",
        "variables": {"y": {"name": "y", "var_type": "continuous", "lower_bound": 3.0, "upper_bound": float("inf")}},
        "constraints": [], "objective_sense": "minimize", "objective_coeffs": {"y": 1.0}, "objective_constant": 0.0,
    }
    m3 = {"direction": "candidate_from_reference", "expressions": {"y": {"coeffs": {"x": "3"}, "constant": "0"}}}
    ad = EquiCEvalAdapter(mapping_config=MappingConfig(max_hypotheses=100, solver_timeout_seconds=10),
                          mode="early_stop", run_precheck=False, diagnostic_components=False)
    res_unp = ad.score(Pair("provided", None, r_eq, c_eq, None, "feasible_set_and_objective_affine", None))
    lp2 = deepcopy(res_unp.diagnostics["proof"])
    lp2["diagnostic"]["mapping"] = {"affine_substitutions": m3["expressions"]}
    lp2.pop("proof_sha256", None)
    lp2["proof_sha256"] = eq_digest(lp2)
    pair2 = Pair("provided", None, r_eq, c_eq, None, "feasible_set_and_objective_affine", m3["expressions"])
    assert not replay_decision(pair2, lp2)[0]
    forged2 = {
        "version": "fresh-p0-wrapper-v1", "kind": "p0", "mapping": m3, "verdict": "disproved",
        "profile": method.p0_profile(lp2), "legacy_proof": lp2,
        "legacy_pair": {"provided_substitutions": m3["expressions"]},
    }
    assert not verification.replay_proof(r_eq, c_eq, forged2)
    assert not integrated.replay(r_eq, c_eq, forged2)

    # 3. Direct replay_decision must bind pair.provided_substitutions
    same = {
        "problem_name": "same_1d",
        "variables": {"x": {"name": "x", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0}},
        "constraints": [],
        "objective_sense": "minimize",
        "objective_coeffs": {"x": 1.0},
        "objective_constant": 0.0,
    }
    neg_map = {"x": {"coeffs": {"x": "-1"}, "constant": "0"}}
    pos_map = {"x": {"coeffs": {"x": "1"}, "constant": "0"}}
    neg_p0 = method.p0(same, same, {"direction": "candidate_from_reference", "expressions": neg_map}, 10)
    assert neg_p0["verdict"] == "disproved"
    pair_mismatch = Pair("provided", None, same, same, None, "feasible_set_and_objective_affine", pos_map)
    assert not replay_decision(pair_mismatch, neg_p0["legacy_proof"])[0]
    assert not replay_decision(pair_mismatch, None)[0]


def test_integrated_replay_rejects_top_level_region_only_and_malformed_none():
    from src.experiment.fresh import exact_v5, verification
    from tools.reformmatch_next import integrated

    r_min = model([], objective={"x": 1}, kind="continuous")
    c_max = deepcopy(r_min)
    c_max["objective_sense"] = "maximize"
    reg = verifier.region_only(r_min, c_max, identity(), QueryBudget(10), v5.read(v5.PROTOCOL))
    assert reg["verdict"] == "certified" and verifier.replay(r_min, c_max, reg)
    assert not integrated.replay(r_min, c_max, reg)
    assert not integrated.replay(r_min, c_max, None)
    assert not verifier.replay(r_min, c_max, None)
    assert not exact.replay(r_min, c_max, None)
    assert not exact_v5.replay(r_min, c_max, None)
    assert not verification.replay_proof(r_min, c_max, None)
    from tools.reformmatch_next import verifier as next_verifier
    assert not next_verifier.replay(r_min, c_max, "not_a_dict")
    assert not next_verifier.replay(r_min, c_max, 123)


def test_v5_replay_decision_discovery_scope_collision_and_feasible_set_contract():
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.equiceval.mapping_synthesis import collapse_exchangeable_candidate_sums
    from src.equiceval.replay import FEASIBLE_SET, digest as eq_digest, replay_decision
    from src.experiment.adapters.common import Pair
    from src.experiment.fresh import method

    # 1. Forged decision_scope="provided_mapping" must be rejected in discovery mode (empty provided_substitutions)
    ref1 = {
        "problem_name": "id_r",
        "variables": {"x": {"name": "x", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0}},
        "constraints": [], "objective_sense": "minimize", "objective_coeffs": {"x": 1.0}, "objective_constant": 0.0,
    }
    cand1 = {
        "problem_name": "id_c",
        "variables": {"y": {"name": "y", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0}},
        "constraints": [], "objective_sense": "minimize", "objective_coeffs": {"y": 1.0}, "objective_constant": 0.0,
    }
    neg_p0 = method.p0(ref1, cand1, {"direction": "candidate_from_reference",
                                     "expressions": {"y": {"coeffs": {"x": "-1"}, "constant": "0"}}}, 10)
    assert neg_p0["verdict"] == "disproved"
    disc_pair = Pair("provided", None, ref1, cand1, None, "feasible_set_and_objective_affine", {})
    assert not replay_decision(disc_pair, neg_p0["legacy_proof"])[0]

    # 2. Variable-name collision in collapse_exchangeable_candidate_sums must not overwrite existing variable
    ref2 = {
        "problem_name": "r_col",
        "variables": {
            "x1": {"name": "x1", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 2.0},
            "x2": {"name": "x2", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 2.0},
        },
        "constraints": [{"name": "eq", "coeffs": {"x1": 1.0, "x2": -1.0}, "sense": "==", "constant": 0.0}],
        "objective_sense": "minimize", "objective_coeffs": {"x1": 1.0}, "objective_constant": 0.0,
    }
    cand2 = {
        "problem_name": "c_col",
        "variables": {
            "a": {"name": "a", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
            "b": {"name": "b", "var_type": "continuous", "lower_bound": 0.0, "upper_bound": 1.0},
            "__sum__a__b": {"name": " __sum__a__b".strip(), "var_type": "continuous", "lower_bound": 1.0, "upper_bound": 1.0},
        },
        "constraints": [{"name": "infeas", "coeffs": {"a": 1.0, "b": 1.0, "__sum__a__b": 100.0}, "sense": "<=", "constant": -2.0}],
        "objective_sense": "minimize", "objective_coeffs": {"a": 1.0, "b": 1.0, "__sum__a__b": 999.0}, "objective_constant": 0.0,
    }
    collapsed, aggs = collapse_exchangeable_candidate_sums(ir_from_dict(ref2), ir_from_dict(cand2))
    assert aggs == {}
    assert set(collapsed.variables) == {"a", "b", "__sum__a__b"}

    # 3. Objective counterexample must not disprove FEASIBLE_SET contract
    cand_max = deepcopy(cand1)
    cand_max["objective_sense"] = "maximize"
    id_map = {"y": {"coeffs": {"x": "1"}, "constant": "0"}}
    obj_p0 = method.p0(ref1, cand_max, {"direction": "candidate_from_reference", "expressions": id_map}, 10)
    assert obj_p0["verdict"] == "disproved"
    lp_fs = deepcopy(obj_p0["legacy_proof"])
    lp_fs["contract"] = FEASIBLE_SET
    lp_fs.pop("proof_sha256", None)
    lp_fs["proof_sha256"] = eq_digest(lp_fs)
    fs_pair = Pair("provided", None, ref1, cand_max, None, FEASIBLE_SET, id_map)
    assert not replay_decision(fs_pair, lp_fs)[0]

    # 4. Invalid infeasible_side must be rejected
    lp_bad_side = deepcopy(obj_p0["legacy_proof"])
    lp_bad_side["diagnostic"]["infeasibility_proof"] = {"infeasible_side": "bogus", "farkas": {}, "feasible_point": {}}
    lp_bad_side.pop("proof_sha256", None)
    lp_bad_side["proof_sha256"] = eq_digest(lp_bad_side)
    oa_pair = Pair("provided", None, ref1, cand_max, None, "feasible_set_and_objective_affine", id_map)
    assert not replay_decision(oa_pair, lp_bad_side)[0]

    # 5. Certified verdict with disproved objective_alignment_evidence must fail replay_decision, verification, and integrated.replay
    from src.experiment.fresh import verification
    from tools.reformmatch_next import integrated
    lp_forged_cert = deepcopy(obj_p0["legacy_proof"])
    assert lp_forged_cert["diagnostic"]["objective_alignment_evidence"]["status"] == "disproved"
    lp_forged_cert["verdict"] = "certified"
    lp_forged_cert.pop("proof_sha256", None)
    lp_forged_cert["proof_sha256"] = eq_digest(lp_forged_cert)
    assert not replay_decision(oa_pair, lp_forged_cert)[0]
    forged_p0 = {
        "version": "fresh-p0-wrapper-v1", "kind": "p0",
        "mapping": {"direction": "candidate_from_reference", "expressions": id_map},
        "verdict": "certified",
        "profile": {"feasible_projected": "true", "objective_affine": "true",
                    "optimal_value": "unknown", "optimizer_set": "unknown"},
        "legacy_proof": lp_forged_cert,
        "legacy_pair": {"provided_substitutions": id_map},
    }
    assert not verification.replay_proof(ref1, cand_max, forged_p0)
    assert not integrated.replay(ref1, cand_max, forged_p0)
