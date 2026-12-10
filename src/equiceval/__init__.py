"""
EquiCEval Core Framework Package.
Equivalence-Aware and Counterexample-Guided Evaluation for Optimization Formulations.
"""

from src.equiceval.canonical_ir import (
    AffineExpression,
    CanonicalIR,
    CanonicalConstraint,
    CanonicalVariable,
    ProjectionCertificate,
    build_projection_certificate,
    check_affine_substitution,
)
from src.equiceval.matching import (
    EquivalenceMatcher,
    MatchingLabel,
    ConstraintMatchResult,
)
from src.equiceval.directed_query import (
    DirectedDiscrepancyEvaluator,
    CounterexampleWitness,
)
from src.equiceval.behavioral_discrepancy import (
    BehavioralDiscrepancyEvaluator,
    BehavioralDiscrepancyResult,
    PairDiscrepancy,
)
from src.equiceval.objective_discrepancy import (
    ObjectiveDiscrepancyEvaluator,
    ObjectiveDiscrepancyResult,
    ObjectiveAlignment,
)
from src.equiceval.mapping_synthesis import (
    CounterexampleGuidedMappingSynthesizer,
    GraphCandidate,
    GraphCandidateGenerator,
    MappingHypothesis,
    MappingSynthesisResult,
    RelationalMappingGrammar,
)
from src.equiceval.mapping_config import (
    HybridMappingConfig,
    HybridProviderConfig,
    MappingConfig,
)
from src.equiceval.llm_mapping import (
    CachedMappingProposalProvider,
    LLMMappingProposalProvider,
    MappingProposal,
    MappingProposalBatch,
    MappingProposalProvider,
    ProposalValidationError,
    compile_mapping_proposal,
    parse_mapping_response,
    verify_llm_mapping_proposals,
)
from src.equiceval.semantic_profile import (
    MappingCertificate,
    RelationOutcome,
    SemanticRelationProfile,
    StructuralWitness,
)
from src.equiceval.evaluator import EquiCEvalEvaluator, EquiCEvalResult
from src.equiceval.precheck import (
    ModelPreChecker,
    EvaluatorStatus,
    ParseStatus,
    MapStatus,
    FeasStatus,
    BoundStatus,
    SolveStatus,
    quick_precheck,
)

__all__ = [
    # Canonical IR
    "CanonicalIR",
    "CanonicalConstraint",
    "CanonicalVariable",
    "AffineExpression",
    "ProjectionCertificate",
    "build_projection_certificate",
    "check_affine_substitution",
    # Matching
    "EquivalenceMatcher",
    "MatchingLabel",
    "ConstraintMatchResult",
    # Directed queries
    "DirectedDiscrepancyEvaluator",
    "CounterexampleWitness",
    # Module 3 — Behavioral discrepancy
    "BehavioralDiscrepancyEvaluator",
    "BehavioralDiscrepancyResult",
    "PairDiscrepancy",
    # Module 5 — Objective discrepancy
    "ObjectiveDiscrepancyEvaluator",
    "ObjectiveDiscrepancyResult",
    "ObjectiveAlignment",
    # Graph-guided relational mapping + counterexample refinement
    "GraphCandidate",
    "GraphCandidateGenerator",
    "MappingHypothesis",
    "MappingSynthesisResult",
    "RelationalMappingGrammar",
    "CounterexampleGuidedMappingSynthesizer",
    "MappingConfig",
    "HybridMappingConfig",
    "HybridProviderConfig",
    "CachedMappingProposalProvider",
    "LLMMappingProposalProvider",
    "MappingProposal",
    "MappingProposalBatch",
    "MappingProposalProvider",
    "ProposalValidationError",
    "compile_mapping_proposal",
    "parse_mapping_response",
    "verify_llm_mapping_proposals",
    "MappingCertificate",
    "RelationOutcome",
    "SemanticRelationProfile",
    "StructuralWitness",
    # Evaluator
    "EquiCEvalEvaluator",
    "EquiCEvalResult",
    # Module 0 — Pre-check & State Machine
    "ModelPreChecker",
    "EvaluatorStatus",
    "ParseStatus",
    "MapStatus",
    "FeasStatus",
    "BoundStatus",
    "SolveStatus",
    "quick_precheck",
]
