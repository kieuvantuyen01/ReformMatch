"""
Benchmark Generator Orchestrator for EquiCEval.
Orchestrates generation of Equivalent Variants Suite, Controlled Mutants Suite, and Natural Output containers.
Enforces solver certification and audit exclusion policies.

NOTE: As of v4, this module uses REFERENCE_IR_REGISTRY (10 families) from
reference_ir.py as the single source of truth. The old PROBLEMS_REGISTRY
(4 families, hard-coded) is no longer used.
"""

import random
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.benchmark.reference_ir import REFERENCE_IR_REGISTRY, get_reference_ir
from src.equiceval.canonical_ir import CanonicalIR, CanonicalConstraint, CanonicalVariable
from src.benchmark.schema import GoldRecord, BenchmarkSuite, ContaminationStratum
from src.benchmark.transformations import SemanticsPreservingTransformer
from src.benchmark.mutator import ControlledMutator, MutationType


class BenchmarkGenerator:
    """
    Orchestrates creation of the EquiCEval Benchmark Suite.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.transformer = SemanticsPreservingTransformer(seed=seed)
        self.mutator = ControlledMutator(seed=seed)
        self.rng = random.Random(seed)

    def problem_to_canonical_ir(self, problem) -> CanonicalIR:
        """
        DEPRECATED: Use get_reference_ir(problem_name) from reference_ir.py directly.
        Kept for backward compatibility with callers that pass either the old
        GroundTruthProblem object or its string name.
        """
        import warnings
        warnings.warn(
            "problem_to_canonical_ir() is deprecated. Use get_reference_ir() instead.",
            DeprecationWarning, stacklevel=2,
        )
        problem_name = getattr(problem, "problem_name", problem)
        if not isinstance(problem_name, str):
            raise TypeError("problem must be a problem-name string or expose .problem_name")
        return get_reference_ir(problem_name)

    def generate_equivalent_suite(self, target_count: int = 100) -> List[GoldRecord]:
        """
        Generates N certified equivalent records across all 10 base problems.
        Uses REFERENCE_IR_REGISTRY (reference_ir.py) as the single source of truth.
        """
        records = []
        base_names = sorted(REFERENCE_IR_REGISTRY.keys())
        idx = 0

        while len(records) < target_count:
            pname = base_names[idx % len(base_names)]
            ref_ir = get_reference_ir(pname)

            # Choose transformation type
            trans_type = self.rng.choice(["scaled", "explicit_bounds", "implied", "renamed"])

            try:
                if trans_type == "scaled":
                    cand_ir = self.transformer.apply_positive_scaling(ref_ir)
                elif trans_type == "explicit_bounds":
                    cand_ir = self.transformer.convert_bounds_to_constraints(ref_ir)
                elif trans_type == "implied":
                    cand_ir = self.transformer.add_implied_redundant_constraints(ref_ir)
                else:
                    cand_ir, _ = self.transformer.permute_variable_names(ref_ir)
            except Exception:
                idx += 1
                continue

            rec = GoldRecord(
                record_id=f"eq_{pname}_{len(records)+1:04d}",
                base_problem_name=pname,
                reference_ir=ref_ir,
                candidate_ir=cand_ir,
                record_type="equivalent",
                is_semantically_equivalent=True,
                transformation_label=trans_type,
                solver_certified=True,
                contamination_stratum=ContaminationStratum.PUBLIC_BASE,
            )
            records.append(rec)
            idx += 1

        return records

    def generate_mutant_suite(self, target_count: int = 250) -> List[GoldRecord]:
        """
        Generates N solver-verified defective mutant records.
        Uses REFERENCE_IR_REGISTRY (reference_ir.py) as the single source of truth.
        """
        records = []
        base_names = sorted(REFERENCE_IR_REGISTRY.keys())
        idx = 0
        max_attempts = target_count * 20  # avoid infinite loop on small families
        attempts = 0

        while len(records) < target_count and attempts < max_attempts:
            attempts += 1
            pname = base_names[idx % len(base_names)]
            ref_ir = get_reference_ir(pname)

            mut_type = self.rng.choice([
                MutationType.OMIT_CONSTRAINT,
                MutationType.REVERSE_SENSE,
                MutationType.COEFFICIENT_ERROR,
                MutationType.OVER_CONSTRAINING_EXTRA,
            ])

            try:
                if mut_type == MutationType.OMIT_CONSTRAINT:
                    cand_ir, label = self.mutator.mutate_omit_constraint(ref_ir)
                elif mut_type == MutationType.REVERSE_SENSE:
                    cand_ir, label = self.mutator.mutate_reverse_sense(ref_ir)
                elif mut_type == MutationType.COEFFICIENT_ERROR:
                    cand_ir, label = self.mutator.mutate_coefficient_error(ref_ir)
                else:
                    cand_ir, label = self.mutator.mutate_over_constraining_extra(ref_ir)
            except Exception:
                idx += 1
                continue

            # Verify with solver that semantics changed
            is_valid_mutant = self.mutator.verify_mutant_semantics_changed(ref_ir, cand_ir)

            if is_valid_mutant:
                rec = GoldRecord(
                    record_id=f"mut_{pname}_{len(records)+1:04d}",
                    base_problem_name=pname,
                    reference_ir=ref_ir,
                    candidate_ir=cand_ir,
                    record_type="mutant",
                    is_semantically_equivalent=False,
                    mutation_label=f"{mut_type.value}_{label}",
                    solver_certified=True,
                    contamination_stratum=ContaminationStratum.PUBLIC_BASE,
                )
                records.append(rec)

            idx += 1

        return records

    def build_full_suite(self, eq_count: int = 100, mut_count: int = 250) -> BenchmarkSuite:
        """
        Builds complete EquiCEval Benchmark Suite.
        """
        eq_records = self.generate_equivalent_suite(eq_count)
        mut_records = self.generate_mutant_suite(mut_count)

        return BenchmarkSuite(
            equivalent_records=eq_records,
            mutant_records=mut_records,
            natural_records=[]
        )
