"""Regression tests for graph-guided relational mapping synthesis."""

from itertools import permutations, product

from src.equiceval.canonical_ir import (
    AffineExpression,
    CanonicalConstraint,
    CanonicalIR,
    CanonicalVariable,
    build_projection_certificate,
)
from src.equiceval.contracts import FEASIBLE_SET, OBJECTIVE_AFFINE
from src.equiceval.evaluator import EquiCEvalEvaluator
from src.equiceval.mapping_config import DEFAULT_GRAPH_CEGIS_CONFIG, MappingConfig
from src.equiceval.mapping_synthesis import GraphCandidateGenerator, RelationalMappingGrammar
from src.equiceval.metrics import mapping_synthesis_metrics


def _ir(name, variables, constraints=(), objective=None):
    return CanonicalIR(
        problem_name=name,
        variables=variables,
        constraints=list(constraints),
        objective_sense="minimize",
        objective_coeffs=dict(objective or {}),
    )


def _continuous(name, lower=0.0, upper=float("inf")):
    return CanonicalVariable(name, "continuous", lower, upper)


def test_relational_group_mapping_is_opt_in():
    reference = _ir("reference", {
        "x1": _continuous("x1", -float("inf")),
        "x2": _continuous("x2", -float("inf")),
    })
    candidate = _ir("candidate", {"total": _continuous("total")})
    relation = {"total": AffineExpression({"x1": 1.0, "x2": 1.0})}

    legacy = build_projection_certificate(reference, candidate, relation)
    extended = build_projection_certificate(
        reference, candidate, relation,
        allow_relational=True, strict_provided=True,
    )

    assert not legacy.is_verified
    assert "diagonal" in legacy.reason
    assert extended.is_verified
    assert extended.relation_classes == {"total": "group-sum"}


def test_cegis_rejects_misleading_names_then_certifies_swapped_mapping():
    reference = _ir(
        "reference",
        {"x": _continuous("x", 0, 1), "y": _continuous("y", 0, 1)},
        [
            CanonicalConstraint("x_cap", {"x": 1}, -0.2, "<="),
            CanonicalConstraint("y_cap", {"y": 1}, -0.8, "<="),
        ],
        {"x": 1, "y": 2},
    )
    candidate = _ir(
        "candidate",
        {"x": _continuous("x", 0, 1), "y": _continuous("y", 0, 1)},
        [
            CanonicalConstraint("x_cap", {"y": 1}, -0.2, "<="),
            CanonicalConstraint("y_cap", {"x": 1}, -0.8, "<="),
        ],
        {"x": 2, "y": 1},
    )

    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=FEASIBLE_SET,
        mapping_mode="graph_cegis",
        mapping_max_hypotheses=16,
    ).evaluate(reference, candidate, run_precheck=False)

    assert result.verdict == "certified"
    assert result.mapping["mapping_status"] == "certified-by-two-way-verifier"
    assert result.mapping["variable_map"] == {"x": "y", "y": "x"}
    assert any(item["status"] == "disproved"
               for item in result.mapping_synthesis["trace"][:-1])
    assert any(item["status"] == "counterexample-pruned"
               for item in result.mapping_synthesis["trace"][:-1])
    assert result.mapping_synthesis["counterexamples_learned"] >= 1
    assert result.mapping_synthesis["hypotheses_pruned_by_feedback"] >= 1
    assert result.mapping_synthesis["trace"][-1]["status"] == "certified"


def test_counterexample_feedback_reduces_solver_queries_without_changing_verdict():
    reference = _ir(
        "reference",
        {"x": _continuous("x", 0, 1), "y": _continuous("y", 0, 1)},
        [
            CanonicalConstraint("x_cap", {"x": 1}, -0.2, "<="),
            CanonicalConstraint("y_cap", {"y": 1}, -0.8, "<="),
        ],
        {"x": 1, "y": 2},
    )
    candidate = _ir(
        "candidate",
        {"x": _continuous("x", 0, 1), "y": _continuous("y", 0, 1)},
        [
            CanonicalConstraint("x_cap", {"y": 1}, -0.2, "<="),
            CanonicalConstraint("y_cap", {"x": 1}, -0.8, "<="),
        ],
        {"x": 2, "y": 1},
    )
    common = dict(
        solver_time_limit=5,
        contract=FEASIBLE_SET,
        mapping_mode="graph_cegis",
        mapping_max_hypotheses=16,
    )
    no_feedback = EquiCEvalEvaluator(
        **common, mapping_counterexample_feedback=False
    ).evaluate(reference, candidate, run_precheck=False)
    with_feedback = EquiCEvalEvaluator(
        **common, mapping_counterexample_feedback=True
    ).evaluate(reference, candidate, run_precheck=False)

    assert no_feedback.verdict == with_feedback.verdict == "certified"
    assert with_feedback.mapping_synthesis["hypotheses_pruned_by_feedback"] >= 1
    assert with_feedback.budget["solver_calls"] < no_feedback.budget["solver_calls"]


def test_versioned_mapping_config_is_valid_and_hash_changes_with_override():
    config = MappingConfig.load(DEFAULT_GRAPH_CEGIS_CONFIG)
    assert config.mapping_mode == "graph_cegis"
    assert config.counterexample_feedback is True
    assert config.digest() == MappingConfig.from_dict(config.to_dict()).digest()
    assert config.with_overrides(max_hypotheses=13).digest() != config.digest()


def test_finite_rename_complement_search_matches_exhaustive_oracle():
    reference = _ir("reference", {
        "x": CanonicalVariable("x", "binary", 0, 1),
        "y": CanonicalVariable("y", "binary", 0, 1),
    })
    candidate = _ir("candidate", {
        "a": CanonicalVariable("a", "binary", 0, 1),
        "b": CanonicalVariable("b", "binary", 0, 1),
    })
    graph = GraphCandidateGenerator(max_candidates_per_variable=0).generate(
        reference, candidate
    )
    hypotheses, complete, generated = RelationalMappingGrammar(
        max_group_size=1, max_hypotheses=100
    ).enumerate_with_metadata(reference, candidate, graph)

    exhaustive = set()
    for assigned_refs in permutations(("x", "y")):
        for complemented in product((False, True), repeat=2):
            rows = []
            for candidate_name, reference_name, is_complement in zip(
                ("a", "b"), assigned_refs, complemented
            ):
                coefficient = -1.0 if is_complement else 1.0
                constant = 1.0 if is_complement else 0.0
                rows.append(
                    (candidate_name, ((reference_name, coefficient),), constant)
                )
            exhaustive.add(tuple(sorted(rows)))

    assert complete is True
    assert generated == len(exhaustive) == 8
    assert {hypothesis.signature() for hypothesis in hypotheses} == exhaustive


def test_cegis_certifies_group_sum_relation():
    variables = {
        "x1": _continuous("x1", -float("inf"), float("inf")),
        "x2": _continuous("x2", -float("inf"), float("inf")),
    }
    reference = _ir("reference", variables, [
        CanonicalConstraint("sum_upper", {"x1": 1, "x2": 1}, -1, "<="),
        CanonicalConstraint("sum_lower", {"x1": -1, "x2": -1}, 0, "<="),
    ])
    candidate = _ir("candidate", {"total": _continuous("total", 0, 1)})

    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=FEASIBLE_SET,
        mapping_mode="graph_cegis",
    ).evaluate(reference, candidate, run_precheck=False)

    assert result.verdict == "certified"
    assert result.mapping["relation_classes"] == {"total": "group-sum"}
    assert result.var_match_score == 1.0


def test_cegis_certifies_split_variables_that_only_appear_through_their_sum():
    reference = _ir(
        "reference",
        {"z": CanonicalVariable("z", "integer", 0, 4)},
        objective={"z": 1},
    )
    candidate = _ir(
        "candidate",
        {
            "p": CanonicalVariable("p", "integer", 0, 4),
            "q": CanonicalVariable("q", "integer", 0, 4),
        },
        [CanonicalConstraint("sum_cap", {"p": 1, "q": 1}, -4, "<=")],
        {"p": 1, "q": 1},
    )

    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=OBJECTIVE_AFFINE,
        mapping_mode="graph_cegis",
        mapping_max_hypotheses=16,
    ).evaluate(reference, candidate, run_precheck=False)

    assert result.verdict == "certified"
    assert result.mapping["relation_class"] == "split-via-exchangeable-sum"
    assert list(result.mapping["raw_aggregate_relations"].values()) == [
        {"p": 1.0, "q": 1.0}
    ]
    assert result.mapping_certificate.reference_from_candidate == {
        "z": {"coeffs": {"p": "1", "q": "1"}, "constant": "0"}
    }


def test_exchangeable_sum_collapse_refuses_different_column_signatures():
    reference = _ir(
        "reference",
        {"z": CanonicalVariable("z", "integer", 0, 4)},
        objective={"z": 1},
    )
    candidate = _ir(
        "candidate",
        {
            "p": CanonicalVariable("p", "integer", 0, 4),
            "q": CanonicalVariable("q", "integer", 0, 4),
        },
        [CanonicalConstraint("different", {"p": 1, "q": 2}, -4, "<=")],
        {"p": 1, "q": 1},
    )
    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=OBJECTIVE_AFFINE,
        mapping_mode="graph_cegis",
        mapping_max_hypotheses=16,
    ).evaluate(reference, candidate, run_precheck=False)
    assert result.verdict == "unresolved"
    assert not result.mapping.get("raw_aggregate_relations")


def test_cegis_abstains_on_epigraph_without_full_candidate_image_proof():
    reference = _ir(
        "reference", {"x": _continuous("x", 0, 10)}, objective={"x": 1}
    )
    candidate = _ir(
        "candidate",
        {
            "y": _continuous("y", 0, 10),
            "t": _continuous("t", -float("inf"), float("inf")),
        },
        [CanonicalConstraint("envelope", {"y": 1, "t": -1}, 0, "<=")],
        {"t": 1},
    )
    evaluator = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=FEASIBLE_SET,
        mapping_mode="graph_cegis",
        mapping_max_hypotheses=24,
    )

    affine = evaluator.evaluate(reference, candidate, run_precheck=False)
    assert affine.verdict == "unresolved"
    assert not affine.mapping["is_verified"]

    piecewise = _ir(
        "piecewise",
        candidate.variables,
        candidate.constraints + [
            CanonicalConstraint("second_envelope", {"y": -1, "t": -1}, 5, "<=")
        ],
        {"t": 1},
    )
    abstained = evaluator.evaluate(reference, piecewise, run_precheck=False)
    assert abstained.verdict == "unresolved"
    assert not abstained.mapping["is_verified"]


def test_mapping_metrics_separate_selected_and_semantically_certified():
    diagnostics = [
        {
            "mapping": {"is_verified": True,
                        "mapping_status": "certified-by-two-way-verifier",
                        "relation_classes": {"x": "rename"}},
            "mapping_synthesis": {
                "status": "certified", "hypotheses_tested": 2,
                "counterexamples_found": 1,
                "counterexamples_learned": 1,
                "hypotheses_pruned_by_feedback": 1,
                "feedback_enabled": True,
            },
        },
        {
            "mapping": {"is_verified": True,
                        "mapping_status": "all-declared-mappings-refuted",
                        "relation_classes": {"z": "group-sum"}},
            "mapping_synthesis": {"status": "disproved", "hypotheses_tested": 3},
        },
        {
            "mapping": {"is_verified": False},
            "mapping_synthesis": {
                "status": "unresolved", "reason": "mapping-ambiguous-after-counterexamples",
                "hypotheses_tested": 4,
            },
        },
    ]

    metrics = mapping_synthesis_metrics(diagnostics)
    assert metrics["selected_mapping_coverage"]["value"] == 2 / 3
    assert metrics["semantically_certified_mapping_coverage"]["value"] == 1 / 3
    assert metrics["ambiguous_mapping_rate"]["value"] == 1 / 3
    assert metrics["mean_hypotheses_tested"] == 3
    assert metrics["mean_counterexamples_found"] == 1 / 3
    assert metrics["mean_counterexamples_learned"] == 1 / 3
    assert metrics["hypotheses_pruned_by_feedback"] == 1
    assert metrics["feedback_enabled_rate"]["value"] == 1 / 3
    assert metrics["relation_counts"] == {"rename": 1, "group-sum": 1}
