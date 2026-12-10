"""Tests for LLM-proposed mappings that remain subordinate to the verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR, CanonicalVariable
from src.equiceval.contracts import FEASIBLE_SET, OBJECTIVE_AFFINE
from src.equiceval.evaluator import EquiCEvalEvaluator
from src.equiceval.directed_query import DirectedDiscrepancyEvaluator
from src.equiceval.llm_mapping import (
    CachedMappingProposalProvider,
    DEFAULT_MAPPING_PROMPT,
    DEFAULT_PROPOSAL_SCHEMA,
    LLMMappingProposalProvider,
    MappingProposal,
    ProposalValidationError,
    compile_mapping_proposal,
    parse_mapping_response,
    verify_llm_mapping_proposals,
)
from src.equiceval.mapping_synthesis import collapse_exchangeable_candidate_sums
from src.equiceval.mapping_config import (
    DEFAULT_HYBRID_MAPPING_CONFIG,
    HybridMappingConfig,
)
from src.equiceval.metrics import llm_mapping_metrics
from src.equiceval.semantic_profile import MappingCertificate
from src.llm.base import LLMClient, LLMResponse
from src.utils.solver_wrapper import QueryBudget


def _var(name, kind="continuous"):
    return CanonicalVariable(name, kind, -float("inf"), float("inf"))


def _ir(name, variables, rows=(), objective=None):
    return CanonicalIR(
        problem_name=name,
        variables={var: _var(var) for var in variables},
        constraints=list(rows),
        objective_sense="minimize",
        objective_coeffs=dict(objective or {}),
    )


def _dense_pair(*, changed=False):
    reference = _ir(
        "reference",
        ("x", "y"),
        (
            CanonicalConstraint("x_hi", {"x": 1}, -2, "<="),
            CanonicalConstraint("x_lo", {"x": -1}, 0, "<="),
            CanonicalConstraint("y_hi", {"y": 1}, -1, "<="),
            CanonicalConstraint("y_lo", {"y": -1}, 0, "<="),
        ),
        {"x": 1, "y": 1},
    )
    candidate = _ir(
        "candidate",
        ("u", "v"),
        (
            CanonicalConstraint("x_hi", {"u": 1, "v": 1}, -2, "<="),
            CanonicalConstraint("x_lo", {"u": -1, "v": -1}, 0, "<="),
            CanonicalConstraint("y_hi", {"u": 1, "v": -1}, -1, "<="),
            CanonicalConstraint(
                "y_lo", {"u": -1, "v": 1}, -0.25 if changed else 0, "<="
            ),
        ),
        {"u": 2},
    )
    return reference, candidate


def _payload(*, relation_types=("aggregate", "split"), bad_variable=None):
    candidate_u = bad_variable or "u"
    return {
        "schema_version": "equiceval-llm-mapping-proposal-v2",
        "proposals": [{
            "rank": 1,
            "relation_types": list(relation_types),
            "reference_from_candidate": {
                "x": {"coeffs": {candidate_u: "1", "v": "1"}, "constant": "0"},
                "y": {"coeffs": {candidate_u: "1", "v": "-1"}, "constant": "0"},
            },
            "project_out": [],
        }],
    }


class _FakeClient(LLMClient):
    provider = "fake"
    model_name = "fake-mapper"

    def __init__(self, raw_text):
        self.raw_text = raw_text
        self.calls = 0
        self.temperature = 0.0
        self.max_tokens = 4096
        self.top_p = 0.95
        self.seed = 42

    def call(self, user_message: str) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            raw_text=self.raw_text,
            latency_s=0.1,
            input_tokens=100,
            output_tokens=40,
            model_name=self.model_name,
            provider=self.provider,
            request_parameters={"request_fingerprint_sha256": "request-hash"},
        )


class _FailingClient(_FakeClient):
    def call(self, user_message: str) -> LLMResponse:
        self.calls += 1
        raise ConnectionError("offline")


def _provider(client, tmp_path=None):
    return LLMMappingProposalProvider(
        client,
        provider_id="fake",
        model_revision="unit-test",
        cache_dir=(tmp_path / "cache") if tmp_path else None,
    )


def test_strict_parser_accepts_rationals_and_rejects_wrappers():
    parsed = parse_mapping_response(json.dumps(_payload()))
    assert parsed[0].reference_from_candidate["y"]["coeffs"]["v"] == "-1"
    with pytest.raises(ProposalValidationError, match="strict_json"):
        parse_mapping_response("```json\n{}\n```")


def test_parser_normalizes_exact_decimal_and_rejects_duplicate_rank():
    decimal = _payload()
    decimal["proposals"][0]["reference_from_candidate"]["x"]["coeffs"]["u"] = "0.5"
    parsed = parse_mapping_response(json.dumps(decimal))
    assert parsed[0].reference_from_candidate["x"]["coeffs"]["u"] == "1/2"

    duplicate = _payload()
    duplicate["proposals"].append(dict(duplicate["proposals"][0]))
    with pytest.raises(ProposalValidationError, match="duplicate_proposal_rank"):
        parse_mapping_response(json.dumps(duplicate))


def test_exact_dense_mapping_is_inverted_before_projection():
    reference, candidate = _dense_pair()
    proposal = parse_mapping_response(json.dumps(_payload()))[0]
    compiled = compile_mapping_proposal(proposal, reference, candidate)
    assert compiled.certificate.is_verified
    assert compiled.exact_candidate_from_reference == {
        "u": {"coeffs": {"x": "1/2", "y": "1/2"}, "constant": "0"},
        "v": {"coeffs": {"x": "1/2", "y": "-1/2"}, "constant": "0"},
    }


def test_unknown_variable_and_singular_map_are_rejected():
    reference, candidate = _dense_pair()
    unknown = parse_mapping_response(
        json.dumps(_payload(bad_variable="invented"))
    )[0]
    with pytest.raises(ProposalValidationError, match="unknown_candidate"):
        compile_mapping_proposal(unknown, reference, candidate)

    singular_payload = _payload()
    singular_payload["proposals"][0]["reference_from_candidate"]["y"] = {
        "coeffs": {"u": "2", "v": "2"}, "constant": "0"
    }
    singular = parse_mapping_response(json.dumps(singular_payload))[0]
    with pytest.raises(ProposalValidationError, match="singular"):
        compile_mapping_proposal(singular, reference, candidate)


def test_provider_cache_prevents_second_model_call(tmp_path):
    reference, candidate = _dense_pair()
    client = _FakeClient(json.dumps(_payload()))
    provider = _provider(client, tmp_path)
    first = provider.propose(reference, candidate)
    second = provider.propose(reference, candidate)
    assert client.calls == 1
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert first.raw_response_sha256 == second.raw_response_sha256


def test_v1_cache_key_stays_backward_compatible():
    reference, candidate = _dense_pair()
    provider = LLMMappingProposalProvider(
        _FakeClient(json.dumps(_payload()).replace("proposal-v2", "proposal-v1")),
        provider_id="fake",
        model_revision="unit-test",
        prompt_path=Path("prompts/equiceval_mapping_proposer_v1.txt"),
        schema_path=Path("schemas/llm_mapping_proposal_v1.schema.json"),
    )
    _, prompt_hash = provider._request(reference, candidate)
    assert prompt_hash == (
        "2dba72b389e810e76057089f37d9b47e3f445519e6040466e5dea016232284b9"
    )
    assert provider._cache_key(prompt_hash) == (
        "2a585685c9f541a6fa1f73fc2014af6f90f907e1112eaf1fbedfc702e00353ac"
    )


def test_llm_usage_metrics_do_not_bill_cache_hits_twice():
    first = {
        "provider_id": "qwen3_8b",
        "schema_status": "valid",
        "proposal_count": 1,
        "cache_key": "same-request",
        "cache_hit": False,
        "input_tokens": 100,
        "output_tokens": 40,
        "latency_seconds": 2.5,
        "cost_usd": 0.01,
    }
    cached = {**first, "cache_hit": True}
    diagnostics = [
        {"mapping_synthesis": {"llm_fallback": {
            "provider_attempts": [attempt],
            "proposals_returned": 1,
            "proposals_compiled": 0,
            "verified_rescues": 0,
            "trace": [],
        }}}
        for attempt in (first, cached)
    ]
    metrics = llm_mapping_metrics(diagnostics)
    assert metrics["provider_attempts"] == 2
    assert metrics["unique_requests"] == 1
    assert metrics["provider_calls_this_run"] == 1
    assert metrics["cache_hits"] == 1
    assert metrics["input_tokens"] == 100
    assert metrics["output_tokens"] == 40
    assert metrics["latency_seconds"] == 2.5
    assert metrics["cost_usd"] == 0.01


def test_cache_only_provider_never_calls_model_on_miss_or_hit(tmp_path):
    reference, candidate = _dense_pair()
    client = _FakeClient(json.dumps(_payload()))
    source = _provider(client, tmp_path)
    cached = CachedMappingProposalProvider(source)
    with pytest.raises(FileNotFoundError, match="cascade_cache_miss"):
        cached.propose(reference, candidate)
    assert client.calls == 0
    source.propose(reference, candidate)
    assert client.calls == 1
    batch = cached.propose(reference, candidate)
    assert client.calls == 1
    assert batch.cache_hit is True


def test_terminal_provider_failure_is_cached_and_not_called_again(tmp_path):
    reference, candidate = _dense_pair()
    client = _FailingClient("")
    provider = _provider(client, tmp_path)
    first = provider.propose(reference, candidate)
    second = provider.propose(reference, candidate)
    assert client.calls == 1
    assert first.schema_status == second.schema_status == "provider_failure"
    assert second.cache_hit is True


def test_invalid_content_is_not_retried_or_converted_to_fault(tmp_path):
    reference, candidate = _dense_pair()
    client = _FakeClient("not-json")
    provider = _provider(client, tmp_path)
    result = EquiCEvalEvaluator(
        solver_time_limit=2,
        contract=OBJECTIVE_AFFINE,
        mapping_mode="hybrid_llm",
        mapping_max_hypotheses=1,
        mapping_proposal_providers=[provider],
    ).evaluate(reference, candidate, run_precheck=False)
    assert client.calls == 1
    assert result.verdict == "unresolved"
    assert result.mapping_synthesis["llm_fallback"]["provider_attempts"][0][
        "schema_status"
    ] == "invalid"


def test_hybrid_rescues_only_a_formally_verified_dense_mapping(tmp_path):
    reference, candidate = _dense_pair()
    client = _FakeClient(json.dumps(_payload()))
    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=OBJECTIVE_AFFINE,
        mapping_mode="hybrid_llm",
        mapping_max_hypotheses=1,
        mapping_proposal_providers=[_provider(client, tmp_path)],
    ).evaluate(reference, candidate, run_precheck=False)
    assert result.verdict == "certified"
    assert result.mapping_synthesis["cascade_stage"] == "llm-fallback"
    assert result.mapping_certificate is not None
    assert result.mapping_certificate.proposal_provenance[
        "evidence_role"
    ] == "proposal_only_not_semantic_evidence"
    assert result.mapping_certificate.candidate_from_reference["u"]["coeffs"] == {
        "x": "1/2", "y": "1/2"
    }
    assert result.mapping_certificate.reference_from_candidate["x"]["coeffs"] == {
        "u": "1", "v": "1"
    }


def test_llm_cannot_certify_or_accuse_when_verifier_refutes_proposal(tmp_path):
    reference, candidate = _dense_pair(changed=True)
    client = _FakeClient(json.dumps(_payload()))
    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=FEASIBLE_SET,
        mapping_mode="hybrid_llm",
        mapping_max_hypotheses=1,
        mapping_proposal_providers=[_provider(client, tmp_path)],
    ).evaluate(reference, candidate, run_precheck=False)
    assert result.verdict == "unresolved"
    trace = result.mapping_synthesis["llm_fallback"]["trace"]
    assert trace[0]["status"] == "disproved"


def test_provider_is_not_called_when_core_already_certifies(tmp_path):
    reference, _ = _dense_pair()
    client = _FakeClient(json.dumps(_payload()))
    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=FEASIBLE_SET,
        mapping_mode="hybrid_llm",
        mapping_proposal_providers=[_provider(client, tmp_path)],
    ).evaluate(reference, reference, run_precheck=False)
    assert result.verdict == "certified"
    assert client.calls == 0
    assert result.mapping_synthesis["cascade_stage"] == "legacy"


def test_hybrid_mode_requires_provider():
    with pytest.raises(ValueError, match="requires at least one"):
        EquiCEvalEvaluator(mapping_mode="hybrid_llm")


def test_hybrid_config_locks_qwen_and_gpt_oss():
    config = HybridMappingConfig.load(DEFAULT_HYBRID_MAPPING_CONFIG)
    assert DEFAULT_MAPPING_PROMPT.name == "equiceval_mapping_proposer_v2.txt"
    assert DEFAULT_PROPOSAL_SCHEMA.name == "llm_mapping_proposal_v2.schema.json"
    assert DEFAULT_HYBRID_MAPPING_CONFIG.name == "mapping_hybrid_llm_v2.json"
    assert config.prompt_path.endswith("equiceval_mapping_proposer_v2.txt")
    assert config.proposal_schema_path.endswith("llm_mapping_proposal_v2.schema.json")
    assert config.cache_dir == "output/hybrid_mapping_cache_v2"
    assert config.mapping_mode == "hybrid_llm"
    assert config.cascade_order == ("qwen3_8b", "gpt_oss_120b")
    assert config.providers["qwen3_8b"].model_id == "Qwen/Qwen3-8B"
    assert config.providers["gpt_oss_120b"].model_id == "openai.gpt-oss-120b-1:0"
    assert len(config.digest()) == 64


def test_hybrid_config_rejects_malformed_provider_containers():
    with pytest.raises(ValueError, match="JSON object"):
        HybridMappingConfig.from_dict([])
    payload = json.loads(DEFAULT_HYBRID_MAPPING_CONFIG.read_text(encoding="utf-8"))
    payload["providers"] = []
    with pytest.raises(ValueError, match="providers must be a JSON object"):
        HybridMappingConfig.from_dict(payload)


@pytest.mark.parametrize(
    ("kind", "reference_kind", "candidate_kind", "coefficient", "constant"),
    [
        ("rename", "continuous", "continuous", "1", "0"),
        ("scale", "continuous", "continuous", "2", "0"),
        ("complement", "binary", "binary", "-1", "1"),
        ("objective_transform", "continuous", "continuous", "1", "0"),
    ],
)
def test_metaphoric_one_coordinate_relations_compile(
    kind, reference_kind, candidate_kind, coefficient, constant
):
    reference = CanonicalIR(
        "reference", {"x": _var("x", reference_kind)}, [], "minimize", {"x": 1}
    )
    candidate = CanonicalIR(
        "candidate", {"y": _var("y", candidate_kind)}, [], "minimize", {"y": 1}
    )
    proposal = MappingProposal(
        1,
        (kind,),
        {"x": {"coeffs": {"y": coefficient}, "constant": constant}},
        (),
    )
    assert compile_mapping_proposal(proposal, reference, candidate).certificate.is_verified


def test_slack_and_structural_split_proposals_compile():
    reference = _ir("reference", ("x",), objective={"x": 1})
    candidate_with_slack = CanonicalIR(
        "candidate",
        {"y": _var("y"), "s": _var("s")},
        [CanonicalConstraint("link", {"y": 1, "s": 1}, -1, "==")],
        "minimize",
        {"y": 1},
    )
    slack = MappingProposal(
        1, ("rename", "slack"),
        {"x": {"coeffs": {"y": "1"}, "constant": "0"}},
        ("s",),
    )
    compiled_slack = compile_mapping_proposal(slack, reference, candidate_with_slack)
    assert compiled_slack.certificate.is_verified
    assert set(compiled_slack.certificate.existential_variables) == {"s"}

    raw_split = CanonicalIR(
        "split",
        {
            "u": CanonicalVariable("u", "continuous", 0, 1),
            "v": CanonicalVariable("v", "continuous", 0, 1),
        },
        [CanonicalConstraint("cap", {"u": 1, "v": 1}, -1, "<=")],
        "minimize",
        {"u": 1, "v": 1},
    )
    collapsed, aggregates = collapse_exchangeable_candidate_sums(reference, raw_split)
    aggregate_name = next(iter(aggregates))
    split = MappingProposal(
        1, ("aggregate", "split"),
        {"x": {"coeffs": {aggregate_name: "1"}, "constant": "0"}},
        (),
    )
    assert compile_mapping_proposal(split, reference, collapsed).certificate.is_verified


def test_non_square_continuous_aggregate_projects_exactly():
    reference = CanonicalIR(
        "reference",
        {"x": CanonicalVariable("x", "continuous", 0, 2)},
        [],
        "minimize",
        {"x": 1},
    )
    candidate = CanonicalIR(
        "candidate",
        {
            "u": CanonicalVariable("u", "continuous", 0, 1),
            "v": CanonicalVariable("v", "continuous", 0, 1),
        },
        [],
        "minimize",
        {"u": 1, "v": 1},
    )
    proposal = MappingProposal(
        1,
        ("aggregate", "split"),
        {"x": {"coeffs": {"u": "1", "v": "1"}, "constant": "0"}},
        (),
    )
    compiled = compile_mapping_proposal(proposal, reference, candidate)
    assert compiled.certificate.is_verified
    assert compiled.exact_candidate_from_reference == {}
    projected = compiled.certificate.project_ir(candidate, reference)
    assert projected.objective_coeffs == {"x": 1.0}
    normalized = [row.normalize() for row in projected.constraints]
    assert any(row.coeffs == {"x": -1.0} and row.constant == 0 for row in normalized)
    assert any(
        row.coeffs.get("x", 0) > 0
        and (-row.constant / row.coeffs["x"]) == 2
        for row in projected.constraints
    )


def test_non_square_projection_rejects_discrete_or_fibre_dependent_objective():
    integer_reference = CanonicalIR(
        "reference",
        {"x": CanonicalVariable("x", "integer", 0, 2)},
        [],
        "minimize",
        {"x": 1},
    )
    binary_candidate = CanonicalIR(
        "candidate",
        {
            "u": CanonicalVariable("u", "binary", 0, 1),
            "v": CanonicalVariable("v", "binary", 0, 1),
        },
        [],
        "minimize",
        {"u": 1, "v": 1},
    )
    proposal = MappingProposal(
        1, ("aggregate",),
        {"x": {"coeffs": {"u": "1", "v": "1"}, "constant": "0"}},
        (),
    )
    with pytest.raises(ProposalValidationError, match="discrete_projection"):
        compile_mapping_proposal(proposal, integer_reference, binary_candidate)

    continuous_reference = _ir("reference", ("x",), objective={"x": 1})
    fibre_dependent = _ir("candidate", ("u", "v"), objective={"u": 1})
    with pytest.raises(ProposalValidationError, match="objective_not_constant"):
        compile_mapping_proposal(proposal, continuous_reference, fibre_dependent)


def test_hybrid_verifier_can_rescue_continuous_many_to_one_mapping(tmp_path):
    reference = CanonicalIR(
        "reference",
        {"x": CanonicalVariable("x", "continuous", 0, 2)},
        [],
        "minimize",
        {"x": 1},
    )
    candidate = CanonicalIR(
        "candidate",
        {
            "u": CanonicalVariable("u", "continuous", 0, 1),
            "v": CanonicalVariable("v", "continuous", 0, 1),
        },
        [],
        "minimize",
        {"u": 1, "v": 1},
    )
    payload = {
        "schema_version": "equiceval-llm-mapping-proposal-v2",
        "proposals": [{
            "rank": 1,
            "relation_types": ["aggregate", "split"],
            "reference_from_candidate": {
                "x": {"coeffs": {"u": "1", "v": "1"}, "constant": "0"}
            },
            "project_out": [],
        }],
    }
    result = verify_llm_mapping_proposals(
        [_provider(_FakeClient(json.dumps(payload)), tmp_path)],
        reference,
        candidate,
        DirectedDiscrepancyEvaluator(1e-5, 5, use_certificates=True),
        QueryBudget(5, None),
        tolerance=1e-5,
    )
    assert result.status == "certified"
    assert result.certificate is not None
    assert result.selected_provenance["reference_from_candidate"] == {
        "x": {"coeffs": {"u": "1", "v": "1"}, "constant": "0"}
    }
    assert result.exact_candidate_from_reference == {}
    portable = MappingCertificate.from_projection(
        result.certificate,
        proposal_provenance=result.selected_provenance,
        exact_candidate_from_reference=result.exact_candidate_from_reference,
        exact_reference_from_candidate=(
            result.selected_provenance["reference_from_candidate"]
        ),
    ).to_dict()
    assert portable["map_class"] == "affine_projection"
    assert portable["candidate_from_reference"] == {}
    assert portable["reference_from_candidate"] == {
        "x": {"coeffs": {"u": "1", "v": "1"}, "constant": "0"}
    }
    assert portable["objective_projection"] == {
        "coeffs": {"x": "1"}, "constant": "0"
    }


def test_many_to_one_proposal_cannot_override_verifier(tmp_path):
    reference = CanonicalIR(
        "reference",
        {"x": CanonicalVariable("x", "continuous", 0, 2)},
        [],
        "minimize",
        {"x": 1},
    )
    candidate = CanonicalIR(
        "candidate",
        {
            "u": CanonicalVariable("u", "continuous", 0, 1),
            "v": CanonicalVariable("v", "continuous", 0, 2),
        },
        [],
        "minimize",
        {"u": 1, "v": 1},
    )
    payload = {
        "schema_version": "equiceval-llm-mapping-proposal-v2",
        "proposals": [{
            "rank": 1,
            "relation_types": ["aggregate", "split"],
            "reference_from_candidate": {
                "x": {"coeffs": {"u": "1", "v": "1"}, "constant": "0"}
            },
            "project_out": [],
        }],
    }
    result = verify_llm_mapping_proposals(
        [_provider(_FakeClient(json.dumps(payload)), tmp_path)],
        reference,
        candidate,
        DirectedDiscrepancyEvaluator(1e-5, 5, use_certificates=True),
        QueryBudget(5, None),
        tolerance=1e-5,
    )
    assert result.status == "unresolved"
    assert result.certificate is None
    assert result.trace[0]["status"] == "disproved"


def test_affine_epigraph_proposal_is_compiled_deterministically():
    reference = _ir("reference", ("x",), objective={"x": 1})
    candidate = CanonicalIR(
        "candidate",
        {"y": _var("y"), "t": _var("t")},
        [CanonicalConstraint("envelope", {"y": 1, "t": -1}, 0, "<=")],
        "minimize",
        {"t": 1},
    )
    proposal = MappingProposal(
        1, ("rename", "epigraph"),
        {"x": {"coeffs": {"y": "1"}, "constant": "0"}},
        ("t",),
    )
    compiled = compile_mapping_proposal(proposal, reference, candidate)
    assert compiled.certificate.is_verified
    assert compiled.certificate.relation_classes["t"] == "epigraph"


def test_llm_epigraph_section_does_not_bypass_strict_verifier():
    reference = _ir("reference", ("x",), objective={"x": 1})
    candidate = _ir("candidate", ("y", "t"),
                    [CanonicalConstraint("envelope", {"y": 1, "t": -1}, 0, "<=")],
                    {"t": 1})
    raw = {"schema_version": "equiceval-llm-mapping-proposal-v2", "proposals": [{
        "rank": 1, "relation_types": ["rename", "epigraph"],
        "reference_from_candidate": {"x": {"coeffs": {"y": "1"}, "constant": "0"}},
        "project_out": ["t"],
    }]}
    client = _FakeClient(json.dumps(raw))
    result = verify_llm_mapping_proposals(
        [_provider(client)], reference, candidate,
        DirectedDiscrepancyEvaluator(), QueryBudget(5))
    assert client.calls == 1
    assert result.status == "unresolved"
    assert result.certificate is None
    assert result.trace[0]["reason"] == "candidate_image_coverage_not_certified"


def test_cascade_stops_after_first_verified_provider(tmp_path):
    reference, candidate = _dense_pair()
    first = _FakeClient(json.dumps(_payload()))
    second = _FakeClient(json.dumps(_payload()))
    result = EquiCEvalEvaluator(
        solver_time_limit=5,
        contract=OBJECTIVE_AFFINE,
        mapping_mode="hybrid_llm",
        mapping_max_hypotheses=1,
        mapping_proposal_providers=[
            _provider(first, tmp_path / "first"),
            _provider(second, tmp_path / "second"),
        ],
    ).evaluate(reference, candidate, run_precheck=False)
    assert result.verdict == "certified"
    assert first.calls == 1
    assert second.calls == 0


def test_structural_failure_never_calls_provider(tmp_path):
    reference, _ = _dense_pair()
    invalid = _ir(
        "invalid", ("u",),
        [CanonicalConstraint("bad", {"missing": 1}, 0, "<=")],
    )
    client = _FakeClient(json.dumps(_payload()))
    result = EquiCEvalEvaluator(
        mapping_mode="hybrid_llm",
        mapping_proposal_providers=[_provider(client, tmp_path)],
    ).evaluate(reference, invalid)
    assert result.verdict == "disproved"
    assert client.calls == 0
