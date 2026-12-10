"""Adapter for the EquiCEval engine (``src.equiceval``)."""
from __future__ import annotations

from time import perf_counter
from typing import Optional, Sequence

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.evaluator import EquiCEvalEvaluator
from src.equiceval.mapping_config import MappingConfig
from src.equiceval.llm_mapping import MappingProposalProvider

from src.experiment.adapters.common import Decision, Pair

VERDICT_TO_OUTCOME = {
    "certified": "equivalent",
    "within_tolerance": "tolerance",
    "within_scope": "equivalent",
    "disproved": "faulty",
    "unresolved": "unresolved",
    "unsupported": "unsupported",
}


class EquiCEvalAdapter:
    name = "equiceval"

    def __init__(self, seconds: float = 1.0, mode: str = "certificates",
                 mapping_mode: str = "legacy", mapping_max_hypotheses: int = 12,
                 mapping_config: Optional[MappingConfig] = None,
                 feasibility_prescreen: bool = False,
                 diagnostic_components: bool = True,
                 run_precheck: bool = True,
                 mapping_proposal_providers: Optional[
                     Sequence[MappingProposalProvider]
                 ] = None):
        if mode not in {"direct_only", "certificates", "early_stop"}:
            raise ValueError(f"unknown mode {mode!r}")
        if mapping_mode not in {"legacy", "graph_cegis", "hybrid_llm"}:
            raise ValueError(f"unknown mapping mode {mapping_mode!r}")
        self.seconds = seconds
        self.mode = mode
        self.mapping_config = mapping_config
        self.mapping_proposal_providers = tuple(mapping_proposal_providers or ())
        self.feasibility_prescreen = bool(feasibility_prescreen)
        self.diagnostic_components = bool(diagnostic_components)
        self.run_precheck = bool(run_precheck)
        if mapping_config is not None:
            mapping_config.validate()
            if mapping_mode not in ("legacy", "hybrid_llm", mapping_config.mapping_mode):
                raise ValueError("mapping_mode conflicts with mapping_config")
            self.mapping_mode = (
                "hybrid_llm" if mapping_mode == "hybrid_llm"
                else mapping_config.mapping_mode
            )
            self.seconds = mapping_config.solver_timeout_seconds
            self.mapping_max_hypotheses = mapping_config.max_hypotheses
        else:
            self.mapping_mode = mapping_mode
            self.mapping_max_hypotheses = mapping_max_hypotheses
        if self.mapping_mode == "hybrid_llm" and not self.mapping_proposal_providers:
            raise ValueError("hybrid_llm requires mapping proposal providers")

    def score(self, pair: Pair) -> Decision:
        reference = ir_from_dict(pair.reference_ir)
        candidate = ir_from_dict(pair.candidate_ir)
        started = perf_counter()
        evaluator_kwargs = {
            "solver_time_limit": self.seconds,
            "contract": pair.contract,
            "use_certificates": self.mode != "direct_only",
            "stop_on_witness": self.mode == "early_stop",
            "mapping_mode": self.mapping_mode,
            "mapping_max_hypotheses": self.mapping_max_hypotheses,
            "mapping_proposal_providers": self.mapping_proposal_providers,
            "feasibility_prescreen": self.feasibility_prescreen,
            "diagnostic_components": self.diagnostic_components,
        }
        if self.mapping_config is not None:
            evaluator_kwargs.update(self.mapping_config.evaluator_kwargs())
            evaluator_kwargs["mapping_mode"] = self.mapping_mode
            evaluator_kwargs["mapping_proposal_providers"] = (
                self.mapping_proposal_providers
            )
        result = EquiCEvalEvaluator(**evaluator_kwargs).evaluate(reference, candidate,
                   run_precheck=self.run_precheck,
                   provided_substitutions=pair.provided_substitutions or None)
        diagnostic = result.to_diagnostic_vector()
        diagnostic["proof"] = None
        if diagnostic["verdict"] in {"certified", "disproved"}:
            from src.equiceval.replay import make_proof, replay_decision
            from src.utils.solver_wrapper import QueryBudget
            proof_budget = QueryBudget(max(0.0, self.seconds - (perf_counter() - started)))
            try:
                proof = make_proof(pair, diagnostic, self.mapping_config, proof_budget)
                passed, reason = replay_decision(pair, proof)
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                proof, passed, reason = None, False, str(exc)
            diagnostic["proof"] = proof
            diagnostic["proof_check_passed"] = passed
            diagnostic["replay_status"] = "checked_in_process" if passed else "failed"
            diagnostic["proof_check_reason"] = reason
            diagnostic["proof_solver_calls"] = len(proof_budget.calls)
            if not passed:
                diagnostic["unreplayed_verdict"] = diagnostic["verdict"]
                from src.equiceval.semantic_profile import empty_profile
                profile = empty_profile("exact_evidence_not_replayed")
                diagnostic["semantic_profile"] = profile.to_dict()
                diagnostic["verdict"] = profile.derive_verdict(pair.contract)
                diagnostic["headline_verdict"] = "unresolved"
        mapping_synthesis = diagnostic.get("mapping_synthesis") or {}
        mapping = diagnostic.get("mapping") or {}
        elapsed = perf_counter() - started
        return Decision(
            pair_id=pair.pair_id,
            method=self.name,
            outcome=VERDICT_TO_OUTCOME[diagnostic["verdict"]],
            diagnostics={
                "verdict": diagnostic["verdict"],
                "decision_scope": diagnostic.get("decision_scope"),
                "replay_status": diagnostic.get("replay_status"),
                "proof": diagnostic.get("proof"),
                "proof_check_reason": diagnostic.get("proof_check_reason"),
                "unreplayed_verdict": diagnostic.get("unreplayed_verdict"),
                "reason": (
                    mapping_synthesis.get("reason")
                    or mapping.get("reason")
                    or diagnostic["verdict"]
                ),
                "feasibility_verdict": diagnostic.get("feasibility_verdict"),
                "objective_verdict": diagnostic.get("objective_verdict"),
                "Delta_right": diagnostic.get("Delta_right"),
                "Delta_left": diagnostic.get("Delta_left"),
                "MatchCoverage": diagnostic.get("MatchCoverage"),
                "NumericalMatchCoverage": diagnostic.get("NumericalMatchCoverage"),
                "MapCoverage": diagnostic.get("MapCoverage"),
                "mapping": mapping,
                "mapping_synthesis": mapping_synthesis,
                "mapping_certificate": diagnostic.get("mapping_certificate"),
                "semantic_profile": diagnostic.get("semantic_profile"),
                "notes": diagnostic.get("notes") or [],
                "right_evidence": diagnostic.get("right_evidence"),
                "left_evidence": diagnostic.get("left_evidence"),
            },
            cost={
                "elapsed_seconds": elapsed,
                "solver_calls": ((diagnostic.get("budget") or {}).get("solver_calls", 0)
                                 + diagnostic.get("proof_solver_calls", 0)),
                "llm_input_tokens": (
                    (mapping_synthesis.get("llm_fallback") or {}).get("input_tokens", 0)
                ),
                "llm_output_tokens": (
                    (mapping_synthesis.get("llm_fallback") or {}).get("output_tokens", 0)
                ),
                "llm_latency_seconds": (
                    (mapping_synthesis.get("llm_fallback") or {}).get("latency_seconds", 0)
                ),
                "llm_cost_usd": (
                    (mapping_synthesis.get("llm_fallback") or {}).get("cost_usd")
                ),
            },
        )
