"""Reference-based evaluation under an explicit semantic contract."""
from dataclasses import dataclass, field, replace
from math import isfinite
from fractions import Fraction
from typing import Optional, Any, List, Sequence
from src.equiceval.canonical_ir import CanonicalIR, CanonicalConstraint, build_projection_certificate, _exact_decimal_float
from src.equiceval.contracts import (
    ARGMIN,
    FEASIBLE_SET,
    OBJECTIVE_AFFINE,
    OBJECTIVE_VALUE,
    SUPPORTED_CONTRACTS,
)
from src.equiceval.matching import EquivalenceMatcher, ConstraintMatchResult
from src.equiceval.directed_query import DirectedDiscrepancyEvaluator, CounterexampleWitness
from src.equiceval.behavioral_discrepancy import BehavioralDiscrepancyEvaluator
from src.equiceval.objective_discrepancy import (
    ObjectiveDiscrepancyEvaluator,
    detect_positive_affine_alignment,
)
from src.equiceval.precheck import ModelPreChecker
from src.equiceval.mapping_synthesis import (
    CounterexampleGuidedMappingSynthesizer,
    collapse_exchangeable_candidate_sums,
)
from src.equiceval.llm_mapping import (
    MappingProposalProvider,
    verify_llm_mapping_proposals,
)
from src.equiceval.semantic_profile import (
    MappingCertificate,
    SemanticRelationProfile,
    StructuralWitness,
    empty_profile,
    relation_outcome,
)
from src.utils.solver_wrapper import QueryBudget
from src.equiceval.evidence import verified_point, find_infeasibility_certificate
from src.equiceval.affine_objective import AffineObjectiveOracle
from src.equiceval.mapping_image import find_candidate_image_certificate

DIAGNOSTIC_SCHEMA_VERSION = "3.1"


@dataclass
class EquiCEvalResult:
    problem_name: str
    var_match_score: float
    con_match_score: float
    d_sat: float
    d_margin: float
    delta_right: float
    delta_left: float
    delta_f: float
    optimality_gap: Optional[float]
    witness_right: CounterexampleWitness
    witness_left: CounterexampleWitness
    matched_details: List[ConstraintMatchResult]
    status: Optional[Any] = None
    verdict: str = "unresolved"
    contract: str = "feasible_set_and_objective_value"
    feasibility_verdict: str = "unresolved"
    objective_verdict: str = "unresolved"
    objective_evidence: Optional[Any] = None
    budget: dict = field(default_factory=dict)
    mapping: dict = field(default_factory=dict)
    mapping_synthesis: dict = field(default_factory=dict)
    reference_status: Optional[Any] = None
    notes: List[str] = field(default_factory=list)
    component_report: dict = field(default_factory=dict)
    sampling: dict = field(default_factory=dict)
    absolute_optimality_gap: Optional[float] = None
    objective_coefficients: dict = field(default_factory=dict)
    delta_value: Optional[float] = None
    cross_regret_ref_given_cand: Optional[float] = None
    cross_regret_cand_given_ref: Optional[float] = None
    objective5_status: str = "not_requested"
    optimizer_sets_equal: bool = False
    behavioral_solver_calls: int = 0
    objective5_result: Optional[Any] = None
    semantic_profile: SemanticRelationProfile = field(default_factory=empty_profile)
    mapping_certificate: Optional[MappingCertificate] = None
    structural_witness: Optional[StructuralWitness] = None
    ingestion_status: str = "unknown"
    ingestion_reason: str = "evaluation_not_started"
    headline_verdict: str = "unresolved"
    decision_scope: str = "declared_mapping_grammar"
    replay_status: str = "not_replayed"
    infeasibility_proof: Optional[dict] = None
    objective_alignment_evidence: Optional[dict] = None
    candidate_image_proof: Optional[dict] = None

    def to_diagnostic_vector(self):
        def safe(x):
            return float(x) if x is not None and isfinite(x) else None
        def clean(value):
            if isinstance(value, Fraction):
                return str(value)
            if isinstance(value, float) and not isfinite(value):
                return None
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [clean(v) for v in value]
            return value
        return clean({
            "schema_version": DIAGNOSTIC_SCHEMA_VERSION, "contract": self.contract, "verdict": self.verdict,
            "headline_verdict": self.headline_verdict,
            "decision_scope": self.decision_scope,
            "replay_status": self.replay_status,
            "infeasibility_proof": self.infeasibility_proof,
            "objective_alignment_evidence": self.objective_alignment_evidence,
            "candidate_image_proof": self.candidate_image_proof,
            "semantic_profile": self.semantic_profile.to_dict(),
            "mapping_certificate": (
                self.mapping_certificate.to_dict() if self.mapping_certificate else None
            ),
            "structural_witness": (
                self.structural_witness.to_dict() if self.structural_witness else None
            ),
            "feasibility_verdict": self.feasibility_verdict, "objective_verdict": self.objective_verdict,
            "VarMatch": safe(self.var_match_score), "ConMatch": safe(self.con_match_score),
            "MapCoverage": safe(self.var_match_score),
            "MatchCoverage": self.component_report.get("certified_coverage"),
            "NumericalMatchCoverage": self.component_report.get("accepted_coverage"),
            "D_sat": safe(self.d_sat), "D_margin": safe(self.d_margin),
            "Delta_right": safe(self.delta_right), "Delta_left": safe(self.delta_left),
            "Delta_f": safe(self.delta_f), "Delta_value": safe(self.delta_value),
            "OptimalityGap": safe(self.optimality_gap),
            "Gap_abs": safe(self.absolute_optimality_gap), "Gap_sym": safe(self.optimality_gap),
            "ObjectiveStatus": self.objective5_status,
            "R_ref_given_cand": safe(self.cross_regret_ref_given_cand),
            "R_cand_given_ref": safe(self.cross_regret_cand_given_ref),
            "optimizer_sets_equal": self.optimizer_sets_equal,
            "cross_regret": {"status": self.objective5_status,
                             "reference_from_candidate": safe(self.cross_regret_ref_given_cand),
                             "candidate_from_reference": safe(self.cross_regret_cand_given_ref)},
            "SolverCalls": self.budget.get("solver_calls"),
            "BehavioralSolverCalls": self.behavioral_solver_calls,
            "Status": self.status.to_dict() if self.status else None,
            "ReferenceStatus": self.reference_status.to_dict() if self.reference_status else None,
            "right_evidence": self.witness_right.to_dict(),
            "left_evidence": self.witness_left.to_dict(),
            "objective_evidence": self.objective_evidence.to_dict() if self.objective_evidence else None,
            "budget": self.budget, "mapping": self.mapping,
            "mapping_synthesis": self.mapping_synthesis, "notes": self.notes,
            "components": self.component_report, "sampling": self.sampling,
            "objective_coefficients": self.objective_coefficients,
            "capabilities": {
                "affine_mapping": "legacy_graph_cegis_or_verified_llm_proposal",
                "context_matching": "bounded_search",
                "group_matching": "optional_one_vs_two_residual_rows",
                "objective_unit_conversion": "via_projection_affine_substitutions",
                "positive_affine_objective_contract": "reference = a*candidate+b; a>0",
                "argmin_contract": "level_set_proportionality"},
        })


def combine_directions(right, left):
    if "disproved" in (right.status, left.status):
        return "disproved"
    if right.status == left.status == "certified":
        return "certified"
    if all(x.status in ("certified", "within_tolerance") for x in (right, left)):
        return "within_tolerance"
    return "unresolved"


class EquiCEvalEvaluator:
    def __init__(self, solver_tolerance=1e-5, solver_time_limit=30.0,
                 safety_box_bound=None, max_solver_calls=None,
                 use_certificates=True, stop_on_witness=False,
                 contract="feasible_set_and_objective_value", context_matching=True,
                 group_matching=False, max_context_pairs=32, max_group_trials=16,
                 mapping_mode="legacy", mapping_max_hypotheses=256,
                 mapping_beam_width=0, mapping_max_group_size=3,
                 mapping_ambiguity_margin=0.0, mapping_graph_iterations=3,
                 mapping_max_candidates_per_variable=0,
                 mapping_counterexample_feedback=True,
                 mapping_proposal_providers: Optional[
                     Sequence[MappingProposalProvider]
                 ] = None,
                 feasibility_prescreen: bool = False,
                 diagnostic_components: bool = True):
        if contract not in SUPPORTED_CONTRACTS:
            raise ValueError(f"Supported contracts: {', '.join(SUPPORTED_CONTRACTS)}")
        self.tolerance = solver_tolerance
        self.solver_time_limit = solver_time_limit
        self.safety_box_bound = safety_box_bound
        self.max_solver_calls = max_solver_calls
        self.contract = contract
        self.diagnostic_components = bool(diagnostic_components)
        # One-sided emptiness is a semantic verdict that needs no mapping.  It
        # is opt-in so the historical numbers stay reproducible; see
        # docs/projection_techniques_research.md §7.1.
        self.feasibility_prescreen = bool(feasibility_prescreen)
        if mapping_mode not in {"legacy", "graph_cegis", "hybrid_llm"}:
            raise ValueError(
                "mapping_mode must be 'legacy', 'graph_cegis', or 'hybrid_llm'"
            )
        self.mapping_mode = mapping_mode
        self.mapping_proposal_providers = tuple(mapping_proposal_providers or ())
        if mapping_mode == "hybrid_llm" and not self.mapping_proposal_providers:
            raise ValueError("hybrid_llm requires at least one mapping proposal provider")
        if mapping_mode != "hybrid_llm" and self.mapping_proposal_providers:
            raise ValueError(
                "mapping proposal providers are accepted only in hybrid_llm mode"
            )
        for limit in (max_context_pairs, max_group_trials):
            if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
                raise ValueError("Component search limits must be nonnegative integers")
        self.component_options = dict(context_matching=context_matching, group_matching=group_matching,
                                      max_context_pairs=max_context_pairs, max_group_trials=max_group_trials)
        self.matcher = EquivalenceMatcher(solver_tolerance)
        self.directed_evaluator = DirectedDiscrepancyEvaluator(
            solver_tolerance, solver_time_limit, use_certificates, stop_on_witness)
        self.mapping_synthesizer = (
            CounterexampleGuidedMappingSynthesizer(
                graph_iterations=mapping_graph_iterations,
                max_candidates_per_variable=mapping_max_candidates_per_variable,
                max_group_size=mapping_max_group_size,
                beam_width=mapping_beam_width,
                max_hypotheses=mapping_max_hypotheses,
                ambiguity_margin=mapping_ambiguity_margin,
                tolerance=solver_tolerance,
                counterexample_feedback=mapping_counterexample_feedback,
            )
            if mapping_mode in {"graph_cegis", "hybrid_llm"} else None
        )

    @staticmethod
    def _blank(direction):
        return CounterexampleWitness(direction, float("nan"), {}, [])

    @staticmethod
    def _witness_id(witness):
        if witness is None or witness.status not in {"disproved", "certified", "within_tolerance"}:
            return None
        import hashlib
        import json
        payload = json.dumps(
            witness.to_dict(), sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        prefix = {"disproved": "witness:", "certified": "containment:",
                  "within_tolerance": "numerical:"}[witness.status]
        return prefix + hashlib.sha256(payload).hexdigest()[:20]

    @staticmethod
    def _relation_from_verdict(verdict, *, evidence_ids=(), missing_reason):
        if verdict == "certified":
            return relation_outcome("true", evidence_ids=evidence_ids,
                                    verifier_status="exact_certificate")
        if verdict == "within_tolerance":
            return relation_outcome("true", "numerical_within_tolerance", evidence_ids,
                                    "numerical_tolerance")
        if verdict == "disproved":
            return relation_outcome("false", evidence_ids=evidence_ids,
                                    verifier_status="witness_not_yet_replayed")
        if verdict in {"not_requested", "not_checked", "not_applicable"}:
            return relation_outcome("not_applicable", verdict)
        if verdict == "unsupported":
            return relation_outcome("unsupported", missing_reason)
        return relation_outcome("unknown", missing_reason)

    def _finalize_profile(self, out, gt_ir, cand_ir):
        pre_profile_verdict = out.verdict
        if out.ingestion_status == "true":
            ingestion_evidence = ()
            ingestion = relation_outcome("true", evidence_ids=ingestion_evidence,
                                         verifier_status="structural_validation")
        elif out.ingestion_status == "false":
            evidence = ((out.structural_witness.evidence_id,)
                        if out.structural_witness else ())
            ingestion = relation_outcome("false", out.ingestion_reason, evidence,
                                         "structural_validation")
        elif out.ingestion_status == "unsupported":
            ingestion = relation_outcome("unsupported", out.ingestion_reason)
        else:
            ingestion = relation_outcome("unknown", out.ingestion_reason)

        mapping_evidence = ()
        if out.mapping_certificate is not None:
            mapping_evidence = (out.mapping_certificate.map_id,)
            alignment = relation_outcome(
                "true", evidence_ids=mapping_evidence, verifier_status="verified_map"
            )
        elif ingestion.status != "true":
            alignment = relation_outcome("absent", "ingestion_not_established")
        elif out.mapping_synthesis.get("status") == "unsupported":
            alignment = relation_outcome("unsupported", "mapping_structure_unsupported")
        else:
            alignment = relation_outcome(
                "unknown",
                out.mapping_synthesis.get("reason") or "mapping_not_established",
            )

        witness_ids = tuple(filter(None, (
            self._witness_id(out.witness_right), self._witness_id(out.witness_left)
        )))
        if out.infeasibility_proof:
            from src.equiceval.semantic_profile import _digest
            witness_ids += ("infeasibility:" + _digest(out.infeasibility_proof),)
        projected = self._relation_from_verdict(
            out.feasibility_verdict,
            evidence_ids=witness_ids + mapping_evidence,
            missing_reason="projected_feasible_set_not_decided",
        )
        if pre_profile_verdict == "unsupported" and projected.status == "unknown":
            projected = relation_outcome(
                "unsupported",
                (out.notes[-1] if out.notes else "projection_structure_unsupported"),
            )
        mapping_is_identity = bool((out.mapping or {}).get("is_identity"))
        if mapping_is_identity:
            same_space = projected
        elif alignment.status == "true":
            same_space = relation_outcome("not_applicable", "non_identity_alignment")
        elif alignment.status in {"unknown", "unsupported", "absent"}:
            same_space = relation_outcome("absent", "alignment_not_established")
        else:
            same_space = relation_outcome("unknown", "same_space_not_decided")

        objective_ids = mapping_evidence
        if out.objective_alignment_evidence:
            from src.equiceval.semantic_profile import _digest
            objective_ids += ("objective:" + _digest(out.objective_alignment_evidence),)
        objective_order = self._relation_from_verdict(
            out.objective_verdict if self.contract == OBJECTIVE_AFFINE else "not_requested",
            evidence_ids=objective_ids,
            missing_reason="objective_order_not_decided",
        )

        if self.contract == OBJECTIVE_VALUE:
            optimal_value = self._relation_from_verdict(
                out.objective_verdict,
                evidence_ids=tuple(filter(None, (self._witness_id(out.objective_evidence),))),
                missing_reason="optimal_value_not_decided",
            )
        elif (self.contract == OBJECTIVE_AFFINE and out.feasibility_verdict == "certified"
              and out.objective_verdict == "certified" and out.objective_alignment_evidence
              and Fraction(out.objective_alignment_evidence["a"]) == 1
              and Fraction(out.objective_alignment_evidence["b"]) == 0):
            optimal_value = relation_outcome("true", evidence_ids=objective_ids + witness_ids,
                                             verifier_status="pointwise_identity_and_equal_feasible_sets")
        elif out.delta_value is not None and out.objective5_status not in {
            "not_requested", "not_applicable", "skipped_early_stop"
        }:
            optimal_value = relation_outcome(
                "unknown", "numerical_optimal_value_diagnostic",
                evidence_ids=mapping_evidence,
                verifier_status="numerical_tolerance",
            )
        else:
            optimal_value = relation_outcome("not_applicable", "not_requested")

        if self.contract == ARGMIN:
            optimizer_verdict = out.objective_verdict
            optimizer_set = self._relation_from_verdict(
                optimizer_verdict,
                evidence_ids=mapping_evidence,
                missing_reason="optimizer_set_not_decided",
            )
        elif (self.contract == OBJECTIVE_AFFINE and out.feasibility_verdict == "certified"
              and out.objective_verdict == "certified"):
            optimizer_set = relation_outcome("true", evidence_ids=objective_ids + witness_ids,
                                             verifier_status="positive_affine_identity_and_equal_feasible_sets")
        elif out.objective5_status not in {
            "not_requested", "not_applicable", "skipped_early_stop"
        }:
            optimizer_set = relation_outcome(
                "unknown", "numerical_optimizer_set_diagnostic",
                mapping_evidence,
                "numerical_tolerance",
            )
        else:
            optimizer_set = relation_outcome("not_applicable", "not_requested")

        out.semantic_profile = SemanticRelationProfile(
            ingestion=ingestion,
            alignment=alignment,
            feasible_same_space=same_space,
            feasible_projected=projected,
            objective_order=objective_order,
            optimal_value=optimal_value,
            optimizer_set=optimizer_set,
        )
        derived = out.semantic_profile.derive_verdict(self.contract)
        # Preserve the two explicit legacy scope qualifiers while deriving the
        # actual decision from the relation profile.
        if derived == "certified" and out.verdict in {"within_tolerance", "within_scope"}:
            derived = out.verdict
        out.verdict = derived
        out.headline_verdict = {
            "certified": "equivalent",
            "within_tolerance": "equivalent",
            "within_scope": "equivalent",
            "disproved": "faulty",
        }.get(derived, "unresolved")

    @staticmethod
    def _structural_issue(ir):
        if ir is None:
            return "missing_ir", {"message": "Missing input representation."}, "unknown"
        unsupported = ir.unsupported_scope_features()
        if unsupported:
            return "unsupported_scope", {"features": list(unsupported)}, "unsupported"
        for name, variable in ir.variables.items():
            if (variable.lower_bound != variable.lower_bound or
                    variable.upper_bound != variable.upper_bound or
                    variable.lower_bound == float("inf") or
                    variable.upper_bound == -float("inf")):
                return "invalid_variable_bound", {"variable": name}, "false"
            if variable.var_type.lower() not in (
                "continuous", "cont", "real", "integer", "int", "binary", "bin"
            ):
                return "unknown_variable_type", {
                    "variable": name, "variable_type": variable.var_type
                }, "unsupported"
        names = set(ir.variables)
        expressions = [("objective", ir.objective_coeffs, ir.objective_constant)] + [
            (constraint.name, constraint.coeffs, constraint.constant)
            for constraint in ir.constraints
        ]
        if ir.objective_sense not in ("minimize", "maximize"):
            return "invalid_objective_sense", {"sense": ir.objective_sense}, "false"
        for expression_name, coefficients, constant in expressions:
            unknown = sorted(set(coefficients) - names)
            if unknown:
                return "undeclared_variable", {
                    "expression": expression_name, "variables": unknown
                }, "false"
            if not isfinite(constant) or any(not isfinite(value) for value in coefficients.values()):
                return "nonfinite_coefficient", {"expression": expression_name}, "false"
        return None

    def _run_objective5(self, out, gt_ir, projected, gt_optimal_val,
                        cand_optimal_val, budget):
        """Module 5: Δ_value + bidirectional cross-regret over P* ∩ P̂.

        Descriptive/diagnostic here; the argmin contract reads its
        ``optimizer_sets_equal`` flag. Never flips a timeout into zero.
        """
        evaluator = ObjectiveDiscrepancyEvaluator(
            self.tolerance, self.solver_time_limit, budget=budget)
        res = evaluator.evaluate(gt_ir, projected, gt_optimal_val, cand_optimal_val)
        out.objective5_result = res
        out.objective5_status = res.status
        def finite_or_none(x):
            return float(x) if x is not None and isfinite(x) else None
        out.delta_value = finite_or_none(res.delta_value)
        out.cross_regret_ref_given_cand = finite_or_none(res.cross_regret_ref_given_cand)
        out.cross_regret_cand_given_ref = finite_or_none(res.cross_regret_cand_given_ref)
        out.optimizer_sets_equal = bool(res.optimizer_sets_equal)
        return res

    def _argmin_verdict_from_module(self, o5, fallback):
        """Prefer solver-certified cross-regrets; fall back to the symbolic test."""
        r1, r2 = o5.cross_regret_ref_given_cand, o5.cross_regret_cand_given_ref
        if all(x is not None and isfinite(x) for x in (r1, r2)):
            if r1 <= self.tolerance and r2 <= self.tolerance:
                return "certified"
            if r1 > self.tolerance or r2 > self.tolerance:
                return "disproved"
        return fallback

    @staticmethod
    def _argmin_verdict(gt_ir, projected):
        """Same optimal decision set: signed objective vectors are positive multiples.

        Additive constants do not change the argmin, so they are ignored. On a
        bounded common feasible set, proportional gradients coincide; otherwise
        the objective directions differ and the argmin is reported as disproved.
        """
        ref_sign = 1 if gt_ir.objective_sense == "minimize" else -1
        cand_sign = 1 if projected.objective_sense == "minimize" else -1
        names = set(gt_ir.objective_coeffs) | set(projected.objective_coeffs)
        ratio = None
        for v in names:
            ar = ref_sign * Fraction(str(gt_ir.objective_coeffs.get(v, 0)))
            ac = cand_sign * Fraction(str(projected.objective_coeffs.get(v, 0)))
            if ar == 0 and ac == 0:
                continue
            if ar == 0 or ac == 0:
                return "disproved"
            current = ar / ac
            if current <= 0:
                return "disproved"
            if ratio is None:
                ratio = current
            elif current != ratio:
                return "disproved"
        return "certified"

    @staticmethod
    def _feasibility_status(ir, budget, *, relax, phase):
        """Solve one feasibility problem and return ``(status, values)``.

        ``relax=True`` turns every variable continuous.  Relaxing integrality
        can only enlarge the feasible set, so an infeasible relaxation proves
        that the original (possibly integer) model is infeasible.  This is the
        Farkas alternative for linear systems (Schrijver, *Theory of Linear and
        Integer Programming*, 1986, §7).
        """
        target = ir
        if relax:
            target = replace(
                ir,
                variables={
                    name: replace(variable, var_type="continuous")
                    for name, variable in ir.variables.items()
                },
            )
        merged = target.merge_bounds_into_constraints()
        specs = {
            name: (variable.var_type, variable.lower_bound, variable.upper_bound)
            for name, variable in merged.variables.items()
        }
        constraints = [
            (row.coeffs, row.sense, -row.constant) for row in merged.constraints
        ]
        result = budget.solve(
            phase, var_specs=specs, objective_coeffs={},
            objective_sense="minimize", constraints_list=constraints,
        )
        return result.status, dict(result.variable_values or {})

    def _one_sided_infeasible(self, reference, candidate, budget):
        """Return ``(side, side_status, relaxation, other_status)`` or ``None``.

        Exactly one side must be empty and the other non-empty.  Emptiness is
        accepted only when the *LP relaxation* is infeasible; the non-empty
        side must have an explicit feasible point from the solver.
        """
        reference_status, reference_values = self._feasibility_status(
            reference, budget, relax=False, phase="prescreen_reference"
        )
        candidate_status, candidate_values = self._feasibility_status(
            candidate, budget, relax=False, phase="prescreen_candidate"
        )
        pairs = (
            ("reference", reference, reference_status, candidate_status),
            ("candidate", candidate, candidate_status, reference_status),
        )
        for side, empty_ir, empty_status, other_status in pairs:
            if empty_status != "Infeasible" or other_status != "Optimal":
                continue
            relaxed_status, _ = self._feasibility_status(
                empty_ir, budget, relax=True, phase=f"prescreen_{side}_relaxed"
            )
            if relaxed_status == "Infeasible":
                other_ir = candidate if side == "reference" else reference
                point = verified_point(other_ir, candidate_values if side == "reference" else reference_values)
                certificate = find_infeasibility_certificate(empty_ir, budget)
                if certificate is not None and point is not None:
                    return side, empty_status, relaxed_status, other_status, {
                        "kind": "one_sided_infeasibility", "infeasible_side": side,
                        "farkas": certificate,
                        "feasible_point": {n: str(v) for n, v in point.items()},
                    }
        return None

    def evaluate(self, gt_ir, cand_ir, gt_optimal_val=None, cand_optimal_val=None,
                 num_samples=100, random_seed=42, run_precheck=True,
                 provided_substitutions=None):
        budget = QueryBudget(self.solver_time_limit, self.max_solver_calls)
        out = EquiCEvalResult(
            getattr(gt_ir, "problem_name", "unknown"), float("nan"), float("nan"),
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), None,
            self._blank("under_constraining"), self._blank("over_constraining"), [],
            contract=self.contract)
        out.decision_scope = "provided_mapping" if provided_substitutions else "declared_mapping_grammar"
        projected, explain = None, False

        def finish():
            # M2/M3 may explain a result but must not starve decisive M4/M5.
            if explain and self.diagnostic_components:
                self._describe_components(out, gt_ir, projected, budget, num_samples, random_seed)
            out.budget = budget.to_dict()
            self._finalize_profile(out, gt_ir, cand_ir)
            return out

        reference_issue = self._structural_issue(gt_ir)
        if reference_issue is not None:
            code, details, _ = reference_issue
            out.ingestion_status = "unknown"
            out.ingestion_reason = "invalid_reference_" + code
            out.notes.append("Invalid reference; no candidate correctness conclusion.")
            return finish()
        candidate_issue = self._structural_issue(cand_ir)
        if candidate_issue is not None:
            code, details, status = candidate_issue
            out.ingestion_status = status
            out.ingestion_reason = code
            if status == "false":
                out.structural_witness = StructuralWitness("candidate", code, details)
                out.notes.append("Candidate failed deterministic structural validation.")
            else:
                out.notes.append("Candidate uses an unsupported input feature.")
            return finish()
        out.ingestion_status = "true"
        out.ingestion_reason = "structurally_valid"
        if self.feasibility_prescreen:
            emptiness = self._one_sided_infeasible(gt_ir, cand_ir, budget)
            if emptiness is not None:
                side, side_status, relaxed_status, other_status, proof = emptiness
                out.infeasibility_proof = proof
                out.decision_scope = "mapping_independent"
                # Both orders of the same fact: the projected feasible sets
                # cannot be equal because one of them is empty and the other is
                # not.  No mapping is required, so no proposal is credited.
                out.feasibility_verdict = "disproved"
                out.mapping = {
                    "is_verified": False,
                    "reason": "one-sided-infeasibility",
                    "mapping_status": "not_required",
                    "diagnostic_coordinate_space": "none",
                }
                out.mapping_synthesis = {
                    "status": "disproved",
                    "reason": "one-sided-infeasibility",
                    "infeasible_side": side,
                    "infeasible_status": side_status,
                    "lp_relaxation_status": relaxed_status,
                    "other_side_status": other_status,
                    "hypotheses_tested": 0,
                    "selected_relations": {},
                    "feedback_enabled": bool(
                        self.mapping_synthesizer
                        and self.mapping_synthesizer.counterexample_feedback
                    ),
                    "search_complete": True,
                    "evidence": (
                        "LP relaxation infeasible, so the integer feasible set is "
                        "empty; the other side has an explicit feasible point "
                        "(Farkas alternative)."
                    ),
                }
                out.notes.append(
                    "One-sided infeasibility: the "
                    f"{side} model has an empty feasible set."
                )
                return finish()
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 0:
            raise ValueError("num_samples must be a nonnegative integer")
        cached_right = cached_left = None
        mapping_candidate_ir = cand_ir
        raw_aggregate_relations = {}
        mapping_proposal_provenance = None
        exact_candidate_from_reference = None
        objective_oracle = AffineObjectiveOracle(gt_ir, budget)
        def mapping_contract_check(projected_candidate):
            if self.contract != OBJECTIVE_AFFINE:
                return True, "mapping-feasible-set-check-only"
            evidence = objective_oracle.evaluate(projected_candidate)
            status = evidence["status"]
            return ({"certified": True, "disproved": False}.get(status),
                    "objective-affine-contract-" + status)
        if self.mapping_synthesizer is not None and not provided_substitutions:
            # The graph grammar is an extension, not a replacement.  Reuse a
            # legacy mapping whenever it already passes the same two-way
            # semantic check; invoke graph search only when that mapping is
            # invalid, inconclusive, or contradicted.  This cascade prevents a
            # new ranking heuristic from regressing previously solved pairs.
            legacy_cert = build_projection_certificate(gt_ir, cand_ir, tolerance=0)
            legacy_right = legacy_left = None
            legacy_status = "invalid"
            legacy_contract_ok = False
            if legacy_cert.is_verified:
                try:
                    legacy_projected = legacy_cert.project_ir(cand_ir, gt_ir)
                except ValueError:
                    legacy_status = "invalid"
                else:
                    legacy_right = self.directed_evaluator.evaluate_delta_right(
                        gt_ir, legacy_projected, self.safety_box_bound, budget
                    )
                    legacy_left = self.directed_evaluator.evaluate_delta_left(
                        gt_ir, legacy_projected, self.safety_box_bound, budget
                    )
                    legacy_status = combine_directions(legacy_right, legacy_left)
                    legacy_contract_ok, _ = mapping_contract_check(legacy_projected)

            if legacy_cert.is_verified and legacy_status in ("certified", "within_tolerance"):
                if find_candidate_image_certificate(gt_ir, cand_ir, legacy_cert, budget) is None:
                    legacy_status = "unresolved"
                    legacy_contract_ok = False

            if (legacy_status in ("certified", "within_tolerance")
                    and legacy_contract_ok):
                cert = legacy_cert
                cached_right, cached_left = legacy_right, legacy_left
                out.mapping_synthesis = {
                    "status": legacy_status,
                    "reason": "legacy-mapping-passed-two-way-verifier",
                    "cascade_stage": "legacy",
                    "graph_search_invoked": False,
                    "hypotheses_tested": 0,
                    "selected_relations": dict(legacy_cert.relation_classes),
                    "feedback_enabled": self.mapping_synthesizer.counterexample_feedback,
                    "counterexamples_found": 0,
                    "counterexamples_learned": 0,
                    "hypotheses_pruned_by_feedback": 0,
                }
            else:
                mapping_candidate_ir, raw_aggregate_relations = (
                    collapse_exchangeable_candidate_sums(gt_ir, cand_ir)
                )
                synthesis = self.mapping_synthesizer.synthesize(
                    gt_ir, mapping_candidate_ir, self.directed_evaluator, budget,
                    self.safety_box_bound,
                    contract_check=mapping_contract_check,
                )
                out.mapping_synthesis = synthesis.to_dict()
                out.mapping_synthesis["objective_points"] = objective_oracle.encoded_points()
                out.mapping_synthesis.update({
                    "cascade_stage": "graph",
                    "graph_search_invoked": True,
                    "legacy_mapping_verified": legacy_cert.is_verified,
                    "legacy_semantic_status": legacy_status,
                    "legacy_contract_ok": legacy_contract_ok,
                    "raw_aggregate_relations": raw_aggregate_relations,
                })
                cert = synthesis.certificate
                cached_right, cached_left = synthesis.right, synthesis.left
                legacy_was_decisive = (
                    legacy_status == "disproved"
                    or (
                        legacy_status in ("certified", "within_tolerance")
                        and not legacy_contract_ok
                    )
                )
                if cert is None:
                    if self.mapping_mode == "hybrid_llm":
                        llm_result = verify_llm_mapping_proposals(
                            self.mapping_proposal_providers,
                            gt_ir,
                            mapping_candidate_ir,
                            self.directed_evaluator,
                            budget,
                            safety_box_bound=self.safety_box_bound,
                            tolerance=self.tolerance,
                            contract_check=mapping_contract_check,
                        )
                        out.mapping_synthesis["llm_fallback"] = llm_result.to_dict()
                        if llm_result.certificate is not None:
                            cert = llm_result.certificate
                            cached_right, cached_left = llm_result.right, llm_result.left
                            mapping_proposal_provenance = llm_result.selected_provenance
                            exact_candidate_from_reference = (
                                llm_result.exact_candidate_from_reference
                            )
                            out.mapping_synthesis.update({
                                "status": llm_result.status,
                                "reason": llm_result.reason,
                                "cascade_stage": "llm-fallback",
                                "selected_relations": dict(cert.relation_classes),
                            })
                        else:
                            out.mapping = {
                                "is_verified": False,
                                "reason": llm_result.reason,
                                "mapping_status": "unresolved",
                                "diagnostic_coordinate_space": "reference",
                            }
                            out.verdict = "unresolved"
                            out.notes.extend([synthesis.reason, llm_result.reason])
                            return finish()
                    else:
                        out.mapping = {
                            "is_verified": False,
                            "reason": synthesis.reason,
                            "mapping_status": synthesis.status,
                            "diagnostic_coordinate_space": "reference",
                        }
                        out.verdict = "unresolved"
                        out.notes.append(synthesis.reason)
                        return finish()
        else:
            cert = build_projection_certificate(
                gt_ir, cand_ir, provided_substitutions, tolerance=0,
                allow_relational=(self.mapping_mode in {"graph_cegis", "hybrid_llm"}),
            )
            out.mapping_synthesis = {
                "status": ("not_run_explicit_mapping" if provided_substitutions
                           else "not_run_legacy_mode"),
                "reason": ("caller supplied mapping" if provided_substitutions
                           else "mapping_mode=legacy"),
                "hypotheses_tested": 0,
                "selected_relations": {},
            }
        out.mapping = cert.to_dict()
        if cert.is_verified:
            out.mapping_certificate = MappingCertificate.from_projection(
                cert,
                search_universe_digest=out.mapping_synthesis.get("search_universe_digest"),
                search_complete=bool(out.mapping_synthesis.get("search_complete")),
                raw_aggregate_relations=raw_aggregate_relations,
                proposal_provenance=mapping_proposal_provenance,
                exact_candidate_from_reference=exact_candidate_from_reference,
                exact_reference_from_candidate=(
                    mapping_proposal_provenance.get("reference_from_candidate")
                    if mapping_proposal_provenance is not None else None
                ),
            )
        if raw_aggregate_relations:
            out.mapping["raw_aggregate_relations"] = raw_aggregate_relations
            out.mapping["relation_class"] = "split-via-exchangeable-sum"
        # Every witness emitted after projection is expressed in reference
        # coordinates.  External validators must lift it back to the raw
        # candidate coordinates before checking the original candidate model.
        out.mapping["diagnostic_coordinate_space"] = "reference"
        out.mapping["coverage_semantics"] = "locally verified pairs retained before failure; partial coverage is a lower bound"
        # Coverage counts mapped reference variables AND reference variables
        # recovered by verified elimination (e.g. z_ji = 1 - z_ij); both are
        # covered in the projected space.
        covered = set(cert.ref_eliminations)
        for expression in cert.affine_substitutions.values():
            covered.update(expression.coeffs)
        out.var_match_score = (len(covered) / len(gt_ir.variables)
                               if gt_ir.variables else float("nan"))
        if not cert.is_verified:
            out.verdict = "unsupported" if cert.unsupported_features else "unresolved"
            out.notes.append(cert.reason)
            return finish()
        try:
            projected = cert.project_ir(mapping_candidate_ir, gt_ir)
        except ValueError as exc:
            out.verdict = "unsupported"
            out.notes.append(str(exc))
            return finish()
        out.candidate_image_proof = find_candidate_image_certificate(
            gt_ir, mapping_candidate_ir, cert, budget)
        if out.candidate_image_proof is None:
            out.mapping_certificate = None
            out.mapping.update(is_verified=False, mapping_status="unresolved",
                               reason="candidate_image_coverage_not_certified")
            out.mapping_synthesis.update(status="unresolved",
                                         reason="candidate_image_coverage_not_certified")
            out.verdict = "unresolved"
            out.notes.append("Affine section may omit candidate points; strict image coverage unproved.")
            return finish()
        out.notes.extend(cert.warnings)
        ref_sign = 1 if gt_ir.objective_sense == "minimize" else -1
        cand_sign = 1 if projected.objective_sense == "minimize" else -1
        exact_objective = (
            all(ref_sign*Fraction(str(gt_ir.objective_coeffs.get(v, 0))) ==
                cand_sign*Fraction(str(projected.objective_coeffs.get(v, 0)))
                for v in gt_ir.variables)
            and ref_sign*Fraction(str(gt_ir.objective_constant)) ==
            cand_sign*Fraction(str(projected.objective_constant)))
        positive_affine = detect_positive_affine_alignment(
            gt_ir, projected, tolerance=max(1e-12, self.tolerance * 1e-3))
        out.objective_coefficients = {
            "status": "exact" if exact_objective else "different",
            "positive_affine_alignment": positive_affine.to_dict(),
            "reference": {"signed_coeffs": {v: ref_sign*a for v, a in gt_ir.objective_coeffs.items()},
                          "signed_constant": ref_sign*gt_ir.objective_constant},
            "candidate": {"signed_coeffs": {v: cand_sign*a for v, a in projected.objective_coeffs.items()},
                          "signed_constant": cand_sign*projected.objective_constant},
            "unit_conversion": "none; only recorded input units are accepted"}
        if run_precheck:
            checker = ModelPreChecker(solver_time_limit=self.solver_time_limit, budget=budget)
            ref_status, cand_status = checker.run(
                gt_ir, mapping_candidate_ir,
                provided_substitutions=provided_substitutions,
                projection_certificate=cert,
            )
            out.status, out.reference_status = cand_status, ref_status
            # Invalid references are dataset errors, not generator mistakes.
            if ref_status.s_feas.value == "infeasible" or ref_status.scope_issues:
                out.notes.append("Invalid reference; no correctness conclusion.")
                return finish()
        right = cached_right or self.directed_evaluator.evaluate_delta_right(
            gt_ir, projected, self.safety_box_bound, budget)
        left = cached_left or self.directed_evaluator.evaluate_delta_left(
            gt_ir, projected, self.safety_box_bound, budget)
        # Apply the same post-hoc semantic status to legacy and synthesized
        # mappings.  This keeps the mapping ablation fair: legacy mappings are
        # not assigned zero certified coverage merely because their proposal
        # stage predates CEGIS.
        mapping_check = combine_directions(right, left)
        if cert.mapping_status == "verified":
            if mapping_check == "certified":
                cert.mapping_status = "certified-by-two-way-verifier"
            elif mapping_check == "within_tolerance":
                cert.mapping_status = "numerically-accepted-by-two-way-verifier"
            elif mapping_check == "disproved":
                cert.mapping_status = "selected-mapping-disproved"
            out.mapping.update(cert.to_dict())
        out.witness_right, out.witness_left = right, left
        out.delta_right, out.delta_left = right.discrepancy_value, left.discrepancy_value
        if left.source_status == "Infeasible":
            emptiness = self._one_sided_infeasible(gt_ir, cand_ir, budget)
            if emptiness is not None:
                out.infeasibility_proof = emptiness[-1]
                out.decision_scope = "mapping_independent"
                out.feasibility_verdict = "disproved"
            else:
                out.notes.append("Reference emptiness lacks an exact two-sided proof.")
            return finish()
        explain = True
        out.feasibility_verdict = combine_directions(right, left)
        if right.source_status == "Infeasible" and left.is_feasible_candidate:
            emptiness = self._one_sided_infeasible(gt_ir, cand_ir, budget)
            out.feasibility_verdict = "disproved" if emptiness is not None else "unresolved"
            if emptiness is not None:
                out.infeasibility_proof = emptiness[-1]
                out.decision_scope = "mapping_independent"
            else:
                out.notes.append("Numerical infeasibility alone is not exact evidence.")

        if self.contract == FEASIBLE_SET:
            out.objective_verdict = "not_requested"
            out.verdict = out.feasibility_verdict
        elif self.contract == ARGMIN:
            # Module 5 decision fidelity: two solver-certified cross-regrets.
            o5 = self._run_objective5(out, gt_ir, projected, gt_optimal_val,
                                      cand_optimal_val, budget)
            arg_verdict = self._argmin_verdict_from_module(
                o5, self._argmin_verdict(gt_ir, projected))
            out.objective_verdict = arg_verdict
            if out.feasibility_verdict == "disproved" or arg_verdict == "disproved":
                out.verdict = "disproved"
            elif out.feasibility_verdict == arg_verdict == "certified":
                out.verdict = "certified"
            else:
                out.verdict = "unresolved"
        elif self.contract == OBJECTIVE_AFFINE:
            if (out.feasibility_verdict == "disproved"
                    and self.directed_evaluator.stop_on_witness):
                out.verdict = "disproved"
                out.objective_verdict = "not_checked"
                out.objective5_status = "skipped_early_stop"
                out.notes.append(
                    "Positive-affine objective check skipped after a feasible-set witness.")
            else:
                out.objective_alignment_evidence = objective_oracle.evaluate(projected)
                out.objective_verdict = out.objective_alignment_evidence["status"]
                if (out.feasibility_verdict == "disproved"
                        or out.objective_verdict == "disproved"):
                    out.verdict = "disproved"
                elif (out.feasibility_verdict == "certified"
                      and out.objective_verdict == "certified"):
                    out.verdict = "certified"
                elif (out.feasibility_verdict == "within_tolerance"
                      and out.objective_verdict == "certified"):
                    out.verdict = "within_tolerance"
                else:
                    out.verdict = "unresolved"
                out.notes.append(
                    "Objective affine check: " + positive_affine.reason)
                # Decision/value diagnostics remain descriptive; they cannot
                # override the algebraic contract verdict.
                self._run_objective5(out, gt_ir, projected, gt_optimal_val,
                                     cand_optimal_val, budget)
        elif out.feasibility_verdict == "disproved" and self.directed_evaluator.stop_on_witness:
            out.verdict = "disproved"
            out.objective5_status = "skipped_early_stop"
            out.notes.append("Objective check skipped after a decisive feasible-set counterexample.")
        elif self.contract == OBJECTIVE_VALUE:
            # Check numerical objective agreement on the intersection, not sampled maxima.
            intersection = replace(
                gt_ir, constraints=list(gt_ir.constraints) + list(projected.constraints))
            scale = max(1, sum(abs(v) for v in gt_ir.objective_coeffs.values()), abs(gt_ir.objective_constant))
            try:
                def difference(a, b):
                    return _exact_decimal_float(ref_sign*Fraction(str(a)) - cand_sign*Fraction(str(b)))
                diff = CanonicalConstraint("objective_difference", {
                    v: difference(gt_ir.objective_coeffs.get(v, 0), projected.objective_coeffs.get(v, 0))
                    for v in gt_ir.variables},
                    difference(gt_ir.objective_constant, projected.objective_constant), "==")
            except ValueError as exc:
                out.objective_verdict = "unsupported"
                out.verdict = "disproved" if out.feasibility_verdict == "disproved" else "unsupported"
                out.notes.append(str(exc))
                return finish()
            objective_target = replace(intersection, constraints=[diff])
            obj = self.directed_evaluator._solve_max_violation(
                intersection, objective_target, "objective_value", self.safety_box_bound, budget,
                normalization_scales={"objective_difference": scale}, phase="objective")
            out.objective_evidence = obj
            out.delta_f = obj.discrepancy_value
            out.objective_verdict = "not_applicable" if obj.status == "source_infeasible" else obj.status
            if out.feasibility_verdict == "disproved" or obj.status == "disproved":
                out.verdict = "disproved"
            elif out.feasibility_verdict == obj.status == "certified":
                out.verdict = "certified"
            elif out.feasibility_verdict in ("certified", "within_tolerance") and obj.status in ("certified", "within_tolerance"):
                out.verdict = "within_tolerance"
            # Module 5 diagnostics only for the value contract (verdict already
            # decided above): Delta_value + bidirectional cross-regret.
            self._run_objective5(out, gt_ir, projected, gt_optimal_val,
                                 cand_optimal_val, budget)
        if self.safety_box_bound is not None and out.verdict in ("certified", "within_tolerance"):
            out.verdict = "within_scope"
            out.notes.append("This conclusion applies only inside the declared box, not the whole instance.")
        # Caller-provided optima are descriptive only; never affect the verdict.
        if gt_optimal_val is not None and cand_optimal_val is not None and all(isfinite(x) for x in (gt_optimal_val, cand_optimal_val)):
            denominator = abs(gt_optimal_val) + abs(cand_optimal_val)
            out.absolute_optimality_gap = abs(gt_optimal_val-cand_optimal_val)
            out.optimality_gap = 2*abs(gt_optimal_val-cand_optimal_val)/denominator if denominator else 0.0
            out.notes.append("OptimalityGap uses caller-supplied values; provenance must be verified separately.")
        return finish()

    def _describe_components(self, out, reference, candidate, budget, num_samples, random_seed):
        ref_rows = reference.merge_bounds_into_constraints()
        cand_rows = candidate.merge_bounds_into_constraints()
        report = self.matcher.evaluate_components(
            ref_rows, cand_rows, budget=budget, directed=self.directed_evaluator,
            safety_box_bound=self.safety_box_bound, **self.component_options)
        out.matched_details = report.pop("matches")
        report["matches"] = [m.to_dict() for m in out.matched_details]
        report["trials"] = [m.to_dict() for m in report["trials"]]
        nr = report["reference_row_count"]
        report["certified_coverage"] = report["certified_reference_rows"] / nr if nr else None
        report["accepted_coverage"] = report["matched_reference_rows"] / nr if nr else None
        report["coverage_scope"] = "declared_box" if self.safety_box_bound is not None else "whole_instance"
        report["unmatched_rows"] = {
            "reference": [{"index": i, "name": ref_rows.constraints[i].name,
                           "label": "unresolved", "reason": "No selected certified/numerical correspondence"}
                          for i in report["unmatched_reference_indices"]],
            "candidate": [{"index": j, "name": cand_rows.constraints[j].name,
                           "label": "unresolved", "reason": "No selected certified/numerical correspondence"}
                          for j in report["unmatched_candidate_indices"]]}
        out.component_report = report
        out.con_match_score = report["accepted_coverage"] if nr else float("nan")
        # M3 — targeted behavioral discrepancy on the selected one-to-one pairs
        # (feasible / boundary / thin-margin / parameter-perturbed strata), per
        # the manuscript. Descriptive only; never a certificate.
        pairs = [m for m in out.matched_details if len(m.gt_indices or (m.gt_index,)) ==
                 len(m.candidate_indices or (m.candidate_index,)) == 1]
        behavioral = BehavioralDiscrepancyEvaluator(
            solver_tolerance=self.tolerance, solver_time_limit=self.solver_time_limit,
            budget=budget)
        bres = behavioral.evaluate(ref_rows, cand_rows, pairs, random_seed=random_seed)
        out.behavioral_solver_calls = bres.num_solver_calls
        out.d_sat, out.d_margin = bres.d_sat, bres.d_margin
        out.sampling = {
            "status": "computed" if bres.total_samples else "not_applicable",
            "reason": None if bres.total_samples else
                      "No usable target samples or selected one-to-one pairs",
            "requested_samples": num_samples,
            "pair_count": len(pairs), "total_samples": bres.total_samples,
            "sample_counts": dict(bres.sample_counts),
            "unmatched_reference_rows": len(report["unmatched_reference_indices"]),
            "unmatched_candidate_rows": len(report["unmatched_candidate_indices"]),
            "group_matches_excluded": sum(m.label.value == "group-equivalent" for m in out.matched_details),
            "seed": random_seed, "tolerance": self.tolerance,
            "targeting": "feasible/boundary/thin-margin/perturbed strata",
            "interpretation": "descriptive only; targeted solver samples, not a certificate"}
