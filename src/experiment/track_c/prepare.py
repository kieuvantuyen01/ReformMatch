#!/usr/bin/env python3
"""Validate Track C generations and freeze evaluator inputs without model calls.

The output keeps every expected generation in ``outcomes``.  Parse failures,
missing files, and invalid artifacts are therefore never silently dropped from
the experiment denominator.  Only successfully canonicalized candidates are
copied to ``records`` for the verified evaluator.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from src.benchmark.llm_generation import (
    formulation_diagnostics,
    result_path,
    validate_result_file,
)
from src.benchmark.llm_ir import parsed_to_canonical_ir
from src.benchmark.output_parser import FormulationParser
from src.benchmark.verified_evaluation import ir_to_dict
from src.experiment.track_c.assignment import (
    DEFAULT_PROFILE,
    audit_issues,
    load_profile,
)
from src.experiment.track_c.generation import build_track_c_plan


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GENERATIONS = ROOT / "output" / "track_c_generation"


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _students_for_pool(profile: dict[str, Any], pool: str) -> tuple[str, ...]:
    if pool == "pilot":
        return tuple(profile["design"]["pilot_students"])
    return tuple(profile["assignments"])


def expected_plan(
    profile: dict[str, Any],
    profile_sha256: str,
    dataset,
    pool: str,
    students: Iterable[str],
):
    design = profile["design"]
    items = []
    for student in students:
        assignment = profile["assignments"][student]
        items.extend(
            build_track_c_plan(
                dataset=dataset,
                pool=pool,
                source_ids=None,
                models=(assignment["model"],),
                prompts=design["prompts"],
                generation_seeds=design["generation_seeds"],
                temperature=design["temperature"],
                max_output_tokens=design["max_output_tokens"],
                model_revision=assignment.get("huggingface_revision"),
                top_p=design["top_p"],
                assignment_id=f"{profile['profile_id']}@{profile_sha256}",
                operator_id=student,
            )
        )
    return tuple(items)


def prepare(
    profile_path: Path,
    generation_root: Path,
    pool: str,
    students: Iterable[str] | None = None,
    *,
    require_audit: bool = True,
) -> dict[str, Any]:
    profile, profile_sha256, dataset = load_profile(profile_path)
    issues = audit_issues(profile, dataset)
    if require_audit and issues:
        raise ValueError(
            "Track C input audit is not approved; evaluation preparation blocked ("
            + ", ".join(issues[:5])
            + ")"
        )
    selected_students = tuple(students or _students_for_pool(profile, pool))
    unknown_students = sorted(set(selected_students) - set(profile["assignments"]))
    if unknown_students:
        raise ValueError(f"Unknown students: {unknown_students}")
    allowed_students = set(_students_for_pool(profile, pool))
    if not set(selected_students) <= allowed_students:
        raise ValueError(f"Pool {pool} is not assigned to all selected students")

    plan = expected_plan(profile, profile_sha256, dataset, pool, selected_students)
    outcomes: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for item in plan:
        path = result_path(generation_root, item)
        blind_id = "trackc_" + hashlib.sha256(
            f"{dataset.file_sha256}|{item.run_key}".encode("utf-8")
        ).hexdigest()[:24]
        outcome = {
            "output_id": blind_id,
            "run_key": item.run_key,
            "problem_id": item.problem.problem_id,
            "base_instance_id": item.problem.base_instance_id,
            "family": item.problem.family,
            "student": item.operator_id,
            "model": item.model,
            "model_revision": item.model_revision,
            "prompt": item.prompt,
            "generation_seed": item.generation_seed,
            "artifact_path": str(path),
            "artifact_sha256": None,
            "status": "missing",
            "issues": [],
        }
        if not path.exists():
            outcomes.append(outcome)
            continue
        outcome["artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        artifact_issues = validate_result_file(path, item, dataset)
        if artifact_issues:
            outcome["status"] = "invalid_artifact"
            outcome["issues"] = artifact_issues
            outcomes.append(outcome)
            continue
        artifact = json.loads(path.read_text(encoding="utf-8"))
        formulation = FormulationParser.parse(
            artifact["response"]["raw_text"], warn_on_failure=False
        )
        if formulation is None:
            outcome["status"] = "parse_failure"
            outcome["issues"] = ["no_required_json_formulation"]
            outcomes.append(outcome)
            continue
        # P1(i): repair coefficient keys serialized as "8*e1". Keep both tiers:
        # the normalized formulation drives the engine, the raw one is retained
        # for reporting (v3 §8.3: parse/schema tier reported separately).
        normalized_formulation = formulation.normalized()
        normalization_applied = normalized_formulation._raw != formulation._raw
        raw_candidate = parsed_to_canonical_ir(formulation, item.problem.problem_id)
        candidate = parsed_to_canonical_ir(normalized_formulation, item.problem.problem_id)
        if candidate is None:
            outcome["status"] = "canonicalization_failure"
            outcome["issues"] = ["parsed_formulation_cannot_be_canonicalized"]
            outcomes.append(outcome)
            continue
        candidate_ir = ir_to_dict(candidate)
        outcome["status"] = "ready"
        outcome["candidate_ir_sha256"] = _sha256_json(candidate_ir)
        outcome["normalization_applied"] = normalization_applied
        outcome["structurally_valid_generation"] = artifact["candidate_diagnostics"][
            "structurally_valid"
        ]
        outcome["structurally_valid_raw"] = formulation_diagnostics(formulation)[
            "structurally_valid"
        ]
        outcome["structurally_valid"] = formulation_diagnostics(normalized_formulation)[
            "structurally_valid"
        ]
        record = {
            "record_id": blind_id,
            "family": item.problem.family,
            "base_instance_id": item.problem.base_instance_id,
            "provenance": "track_c_frozen_natural_llm_output",
            "split": pool,
            "reference_ir": item.problem.reference_ir,
            "candidate_ir": candidate_ir,
            "is_semantically_equivalent": None,
            "track_c_metadata": {
                "problem_id": item.problem.problem_id,
                "question": item.problem.question,
                "question_sha256": item.problem.question_sha256,
                "reference_ir_sha256": item.problem.reference_ir_sha256,
                "artifact_sha256": outcome["artifact_sha256"],
                "student": item.operator_id,
                "model": item.model,
                "model_revision": item.model_revision,
                "prompt": item.prompt,
                "generation_seed": item.generation_seed,
                "normalization_applied": normalization_applied,
            },
        }
        if normalization_applied and raw_candidate is not None:
            record["track_c_metadata"]["candidate_ir_raw"] = ir_to_dict(raw_candidate)
        records.append(record)
        outcomes.append(outcome)

    counts = Counter(outcome["status"] for outcome in outcomes)
    return {
        "schema_version": "equiceval-track-c-evaluator-input-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": {
            "path": str(profile_path.resolve()),
            "sha256": profile_sha256,
            "profile_id": profile["profile_id"],
        },
        "dataset": {
            "path": str(dataset.path),
            "sha256": dataset.file_sha256,
        },
        "pool": pool,
        "students": list(selected_students),
        "independent_unit": "base_instance_id",
        "repeated_measurement_factors": ["model", "prompt", "generation_seed"],
        "summary": {
            "expected": len(plan),
            "ready": counts["ready"],
            "missing": counts["missing"],
            "invalid_artifact": counts["invalid_artifact"],
            "parse_failure": counts["parse_failure"],
            "canonicalization_failure": counts["canonicalization_failure"],
            "all_artifacts_valid": not counts["missing"]
            and not counts["invalid_artifact"],
            "all_candidates_ready": counts["ready"] == len(plan),
        },
        "outcomes": outcomes,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--generations", type=Path, default=DEFAULT_GENERATIONS)
    parser.add_argument("--pool", choices=("pilot", "test"), required=True)
    parser.add_argument("--student", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--skip-input-audit",
        action="store_true",
        help="Pilot-trial escape hatch: freeze inputs without the dataset audit "
             "(the dataset audit is not a paper §8.3/§12 requirement).",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write a diagnostic export even when expected generations are absent.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    payload = prepare(
        args.profile, args.generations, args.pool, args.student,
        require_audit=not args.skip_input_audit,
    )
    if not payload["summary"]["all_artifacts_valid"] and not args.allow_incomplete:
        parser.error(
            "Generation set is incomplete or has failures: "
            + json.dumps(payload["summary"], ensure_ascii=False)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
