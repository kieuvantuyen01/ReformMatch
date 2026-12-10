"""Generate a balanced benchmark from multiple base instances in all 10 families.

The split unit is the base instance, never an individual reformulation.  Thus no
variant of a test problem can leak into train or validation.  This script only
stores construction labels; ``experiments.certify_benchmark`` must independently
verify them before any paper metric is computed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark.equivalent_transformations import (
    canonical_serialization_sha256,
    equivalent_variants,
    reference_variants,
)
from src.benchmark.mutator import ControlledMutator
from src.benchmark.parametric_instances import (
    FAMILIES,
    make_parametric_instance,
    validate_known_feasible_point,
)
from src.benchmark.verified_evaluation import ir_to_dict
from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR


def _git_metadata() -> Dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}


def _hash_ir(ir: CanonicalIR) -> str:
    payload = json.dumps(ir_to_dict(ir), sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _exclude_witness(reference: CanonicalIR, variable_name: str) -> CanonicalIR:
    """Add one row that excludes the stored feasible point."""
    witness = reference.metadata["known_feasible_point"]
    variable = reference.variables[variable_name]
    value = float(witness[variable_name])
    if variable.var_type.lower() in ("binary", "bin", "integer", "int"):
        threshold = value - 1.0
    else:
        threshold = (float(variable.lower_bound) + value) / 2.0
    constraint = CanonicalConstraint(
        name=f"exclude_known_witness_{variable_name}",
        coeffs={variable_name: 1.0},
        constant=-threshold,
        sense="<=",
    )
    metadata = dict(reference.metadata)
    metadata["controlled_fault"] = {
        "kind": "exclude_verified_reference_point",
        "variable": variable_name,
        "threshold": threshold,
    }
    return CanonicalIR(
        f"{reference.problem_name}_exclude_{variable_name}",
        dict(reference.variables), list(reference.constraints) + [constraint],
        reference.objective_sense, dict(reference.objective_coeffs),
        reference.objective_constant, metadata,
    )


def _positive_witness_variables(reference: CanonicalIR) -> List[str]:
    point = reference.metadata["known_feasible_point"]
    eligible = [
        name for name, variable in reference.variables.items()
        if float(point[name]) > float(variable.lower_bound)
    ]
    if len(eligible) < 2:
        raise RuntimeError(
            f"{reference.problem_name} needs two positive witness variables; got {eligible}"
        )
    return sorted(eligible)


def _split(instance_index: int, instances_per_family: int) -> str:
    """60/20/20 split by base instance, with deterministic integer boundaries."""
    train_end = int(0.60 * instances_per_family)
    val_end = int(0.80 * instances_per_family)
    if instance_index < train_end:
        return "train"
    if instance_index < val_end:
        return "val"
    return "test"


def _record(record_id: str, family: str, base_instance_id: str, split: str,
            kind: str, operation: str, reference: CanonicalIR, candidate: CanonicalIR,
            label: bool, proposed_counterexample=None, fault_family=None) -> Dict:
    row = {
        "record_id": record_id,
        "family": family,
        "base_instance_id": base_instance_id,
        "split": split,
        "type": kind,
        "operation": operation,
        "reference_ir": ir_to_dict(reference),
        "candidate_ir": ir_to_dict(candidate),
        "reference_representation_sha256": _hash_ir(reference),
        "candidate_representation_sha256": _hash_ir(candidate),
        "canonical_sha256": canonical_serialization_sha256(candidate),
        "label": label,
        "label_verified": False,
    }
    if fault_family is not None:
        row["fault_family"] = fault_family
    if proposed_counterexample is not None:
        row["proposed_counterexample"] = proposed_counterexample
    return row


# Documented fault families (equiceval_v3.tex §8.2) and the operators that
# realize them.  The generator rotates through this table so every family is
# represented without emitting every operator for every base instance.
FAULT_OPERATIONS = (
    ("constraint_structure", "omit_constraint",
     lambda m, r: m.mutate_omit_constraint(r)),
    ("constraint_structure", "reverse_sense",
     lambda m, r: m.mutate_reverse_sense(r)),
    ("constraint_structure", "over_constraining_extra",
     lambda m, r: m.mutate_over_constraining_extra(r)),
    ("coefficient_constant_unit_index_bigM", "coefficient_error",
     lambda m, r: m.mutate_coefficient_error(r)),
    ("coefficient_constant_unit_index_bigM", "constant_error",
     lambda m, r: m.mutate_constant_error(r)),
    ("coefficient_constant_unit_index_bigM", "unit_error",
     lambda m, r: m.mutate_unit_error(r)),
    ("coefficient_constant_unit_index_bigM", "missing_index_range",
     lambda m, r: m.mutate_missing_index_range(r)),
    ("coefficient_constant_unit_index_bigM", "broken_big_m",
     lambda m, r: m.mutate_broken_big_m(r, big_m_threshold=1.0)),
    ("variable_type_bound", "wrong_domain",
     lambda m, r: m.mutate_wrong_domain(r)),
    ("variable_type_bound", "wrong_bound",
     lambda m, r: m.mutate_wrong_bound(r)),
    ("objective_same_optimum", "objective_same_optimum",
     lambda m, r: m.mutate_objective_same_optimum(r)),
    ("feasible_set_same_optimum_value", "feasible_set_same_optimum",
     lambda m, r: m.mutate_feasible_set_same_optimum(r)),
    ("thin_discrepancy", "thin_discrepancy",
     lambda m, r: m.mutate_thin_discrepancy(r)),
    ("multiple_faults", "multi_error",
     lambda m, r: m.compose_multi_fault(r)),
)
_FAULTS_PER_BASE = 3


def build_benchmark(seed: int, instances_per_family: int, profile: str = "v1") -> Dict:
    if profile not in ("v1", "extended"):
        raise ValueError("profile must be 'v1' or 'extended'")
    if instances_per_family < 5:
        raise ValueError("instances_per_family must be at least 5 for train/val/test")
    equivalent_records: List[Dict] = []
    mutant_records: List[Dict] = []
    reference_hashes = set()
    candidate_hashes = set()
    split_base_ids = defaultdict(set)

    for family_index, family in enumerate(FAMILIES):
        for instance_index in range(instances_per_family):
            reference = make_parametric_instance(family, instance_index, seed)
            valid, reason = validate_known_feasible_point(reference)
            if not valid:
                raise RuntimeError(f"Invalid base instance {reference.problem_name}: {reason}")
            reference_hash = _hash_ir(reference)
            if reference_hash in reference_hashes:
                raise RuntimeError(f"Duplicate base instance representation: {reference.problem_name}")
            reference_hashes.add(reference_hash)
            split = _split(instance_index, instances_per_family)
            split_base_ids[split].add(reference.problem_name)
            local_seed = seed + family_index * 100_000 + instance_index
            rng = random.Random(local_seed)

            # v1 profile reproduces the artifact named by the target document:
            # two correct variants per base.  The optional extended profile emits
            # every documented rewrite that applies (coverage study, appendix).
            if profile == "v1":
                equivalent_candidates = reference_variants(reference, rng)
            else:
                equivalent_candidates = equivalent_variants(reference, rng)
            for operation, candidate in equivalent_candidates:
                record_id = f"eq_{reference.problem_name}_{operation}"
                equivalent_records.append(_record(
                    record_id, family, reference.problem_name, split, "equivalent",
                    operation, reference, candidate, True,
                ))

            positive = _positive_witness_variables(reference)
            point = dict(reference.metadata["known_feasible_point"])
            for position, variable_name in enumerate(positive[:2], 1):
                operation = f"exclude_witness_{variable_name}"
                candidate = _exclude_witness(reference, variable_name)
                record_id = f"mut_{reference.problem_name}_{operation}"
                mutant_records.append(_record(
                    record_id, family, reference.problem_name, split, "mutant",
                    operation, reference, candidate, False, point,
                    fault_family="constraint_structure",
                ))

            mutator = ControlledMutator(seed=local_seed)
            if profile == "v1":
                candidate, label = mutator.mutate_coefficient_error(reference)
                operation = f"coefficient_error_{label}"
                mutant_records.append(_record(
                    f"mut_{reference.problem_name}_{operation}", family,
                    reference.problem_name, split, "mutant", operation,
                    reference, candidate, False,
                    fault_family="coefficient_constant_unit_index_bigM",
                ))
            else:
                global_index = family_index * instances_per_family + instance_index
                for offset in range(_FAULTS_PER_BASE):
                    position = (global_index * _FAULTS_PER_BASE + offset) % len(FAULT_OPERATIONS)
                    fault_family, op_name, apply = FAULT_OPERATIONS[position]
                    candidate, label = apply(mutator, reference)
                    if label == "none":
                        continue
                    operation = f"{op_name}_{label}"
                    mutant_records.append(_record(
                        f"mut_{reference.problem_name}_{operation}", family,
                        reference.problem_name, split, "mutant", operation,
                        reference, candidate, False, fault_family=fault_family,
                    ))

    for record in equivalent_records + mutant_records:
        candidate_hash = record["candidate_representation_sha256"]
        if candidate_hash in candidate_hashes:
            raise RuntimeError(f"Duplicate candidate representation: {record['record_id']}")
        candidate_hashes.add(candidate_hash)

    leakage = (
        split_base_ids["train"] & split_base_ids["val"]
        or split_base_ids["train"] & split_base_ids["test"]
        or split_base_ids["val"] & split_base_ids["test"]
    )
    if leakage:
        raise RuntimeError(f"Base-instance leakage across splits: {sorted(leakage)}")

    rows = equivalent_records + mutant_records
    counts = Counter((row["split"], row["family"], row["type"]) for row in rows)
    return {
        "version": "multi-instance-generated-v1" if profile == "v1"
                   else "multi-instance-generated-v2",
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "instances_per_family": instances_per_family,
            "profile": profile,
            "split_unit": "base_instance_id",
            "split_policy": "first_60_percent_train_next_20_percent_val_rest_test",
            "label_status": "construction_only_not_for_paper_metrics",
            "candidate_selection_uses_equiceval": False,
            "generator": "src.benchmark.parametric_instances",
            "equivalent_transformations": "src.benchmark.equivalent_transformations",
            **_git_metadata(),
        },
        "families": list(FAMILIES),
        "n_families": len(FAMILIES),
        "n_base_instances": len(reference_hashes),
        "n_equivalent": len(equivalent_records),
        "n_mutant": len(mutant_records),
        "n_unique_reference_representations": len(reference_hashes),
        "n_unique_candidate_representations": len(candidate_hashes),
        "split_family_type_counts": {
            f"{split}:{family}:{kind}": count
            for (split, family, kind), count in sorted(counts.items())
        },
        "equivalent_records": equivalent_records,
        "mutant_records": mutant_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--instances-per-family", type=int, default=12)
    parser.add_argument("--profile", choices=["v1", "extended"], default="v1",
                        help="v1 = artifact named by the target document (2 correct + "
                             "3 faults per base); extended = optional coverage study")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path to preserve the audit trail")
    payload = build_benchmark(args.seed, args.instances_per_family, args.profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(
        f"Wrote {args.output}: {payload['n_base_instances']} base instances, "
        f"{payload['n_equivalent']} equivalent candidates, "
        f"{payload['n_mutant']} mutation candidates"
    )


if __name__ == "__main__":
    main()
