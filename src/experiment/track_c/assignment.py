#!/usr/bin/env python3
"""Run one locked Track C assignment.

Raw LLM generation may start while the independent input audit is still in
progress.  Evaluation preparation remains blocked until that audit is approved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

from src.benchmark.track_c_dataset import TrackCDataset
from src.experiment.track_c.audit import validate_audit


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILE = ROOT / "configs" / "track_c_four_models_v1.json"
EXPECTED_SCHEMA = "equiceval-track-c-assignment-v1"
STUDENTS = ("cuong", "hoang", "thanh", "son")
PHASES = ("smoke", "pilot", "test")

# Design fields that must be identical across every Track C profile (paper §8.3).
INVARIANT_DESIGN = {
    "track": "track_c_natural_llm_output",
    "prompts": ["P1", "P2", "P3", "P4", "P5", "P6"],
    "temperature": 0.1,
    "top_p": 0.95,
    "generation_seeds": [42, 314159],
    "max_output_tokens": 8192,
    "qwen3_thinking": False,
    "independent_unit": "base_instance_id",
    "evaluation_contract": "feasible_set_and_objective_affine",
}


def load_profile(path: Path) -> tuple[dict[str, Any], str, TrackCDataset]:
    payload = path.resolve().read_bytes()
    profile = json.loads(payload)
    if profile.get("schema_version") != EXPECTED_SCHEMA:
        raise ValueError("Unsupported Track C assignment profile")
    dataset = TrackCDataset.load(ROOT / profile["dataset"]["path"])
    expected_dataset = profile["dataset"]
    if expected_dataset.get("sha256") != dataset.file_sha256:
        raise ValueError("Track C dataset SHA-256 differs from the locked profile")
    if len(dataset.select(pools=("pilot",))) != expected_dataset["pilot_problem_count"]:
        raise ValueError("Track C pilot count differs from the locked profile")
    if len(dataset.select(pools=("test",))) != expected_dataset["test_problem_count"]:
        raise ValueError("Track C test count differs from the locked profile")

    design = profile.get("design", {})
    for key, expected in INVARIANT_DESIGN.items():
        if design.get(key) != expected:
            raise ValueError(
                f"Track C design field {key!r} differs from the locked configuration"
            )
    assignments = profile.get("assignments")
    if not isinstance(assignments, dict) or not assignments:
        raise ValueError("Track C profile must define at least one assignment")

    pilot_students = design.get("pilot_students")
    if not isinstance(pilot_students, list) or not pilot_students:
        raise ValueError("Track C profile must declare a non-empty pilot_students list")
    unknown = sorted(set(pilot_students) - set(assignments))
    if unknown:
        raise ValueError(f"pilot_students not present in assignments: {unknown}")

    review_assignments = profile.get("review_assignments")
    if review_assignments is not None:
        if not isinstance(review_assignments, dict) or set(review_assignments) != set(assignments):
            raise ValueError("Track C profile must assign review for every model operator")
        review_load = {name: 0 for name in assignments}
        for operator, review in review_assignments.items():
            reviewers = review.get("reviewers") if isinstance(review, dict) else None
            adjudicator = review.get("adjudicator") if isinstance(review, dict) else None
            if (not isinstance(reviewers, list) or len(reviewers) != 2
                    or len(set(reviewers)) != 2):
                raise ValueError(f"{operator}: exactly two distinct reviewers are required")
            if operator in reviewers or operator == adjudicator:
                raise ValueError(f"{operator}: operators cannot review/adjudicate their own model")
            if any(name not in assignments for name in reviewers + [adjudicator]):
                raise ValueError(f"{operator}: unknown reviewer or adjudicator")
            if adjudicator in reviewers:
                raise ValueError(f"{operator}: adjudicator must be a third person")
            for reviewer in reviewers:
                review_load[reviewer] += 1
        if set(review_load.values()) != {2}:
            raise ValueError("Each student must review exactly two model-output sets")

    n_prompts = len(design["prompts"])
    n_seeds = len(design["generation_seeds"])
    expected_pilot = len(dataset.select(pools=("pilot",))) * n_prompts * n_seeds
    expected_test = len(dataset.select(pools=("test",))) * n_prompts * n_seeds
    if design.get("expected_pilot_runs_per_selected_model") != expected_pilot:
        raise ValueError("Track C expected_pilot_runs_per_selected_model is inconsistent")
    if design.get("expected_test_runs_per_model") != expected_test:
        raise ValueError("Track C expected_test_runs_per_model is inconsistent")
    if design.get("expected_full_test_runs") != len(assignments) * expected_test:
        raise ValueError("Track C expected_full_test_runs is inconsistent")
    return profile, hashlib.sha256(payload).hexdigest(), dataset


def audit_issues(profile: dict, dataset: TrackCDataset) -> list[str]:
    return validate_audit(ROOT / profile["human_audit"]["path"], dataset)


def build_command(
    args: argparse.Namespace,
) -> tuple[list[str], dict[str, Any], str, list[str]]:
    profile, profile_sha256, dataset = load_profile(args.profile)
    if args.student not in profile["assignments"]:
        raise ValueError(f"Unknown student {args.student!r} for this profile")
    assignment = profile["assignments"][args.student]
    design = profile["design"]
    if args.phase == "pilot" and args.student not in design["pilot_students"]:
        raise ValueError(
            "Pilot is locked to the profile's pilot_students: "
            + ", ".join(design["pilot_students"])
        )
    pool = "pilot" if args.phase in ("smoke", "pilot") else "test"
    seeds = [design["generation_seeds"][0]] if args.phase == "smoke" else design[
        "generation_seeds"
    ]
    command = [
        sys.executable,
        "-m",
        "src.experiment.track_c.generation",
        "--dataset",
        str(ROOT / profile["dataset"]["path"]),
        "--pool",
        pool,
        "--model",
        assignment["model"],
        "--prompt",
        *design["prompts"],
        "--seed",
        *(str(seed) for seed in seeds),
        "--temperature",
        str(design["temperature"]),
        "--top-p",
        str(design["top_p"]),
        "--max-output-tokens",
        str(design["max_output_tokens"]),
        "--assignment-id",
        f"{profile['profile_id']}@{profile_sha256}",
        "--operator-id",
        args.student,
        "--output",
        str(args.output),
    ]
    if assignment.get("huggingface_revision"):
        command.extend(["--model-revision", assignment["huggingface_revision"]])
    if args.phase == "smoke":
        first_pilot_id = dataset.select(pools=("pilot",))[0].source_id
        command.extend(["--source-id", str(first_pilot_id)])
    issues = audit_issues(profile, dataset)
    if args.execute:
        if issues and not args.allow_pending_input_audit:
            raise ValueError(
                "Track C human audit is not approved; execution blocked ("
                + ", ".join(issues[:5])
                + "). Use --allow-pending-input-audit only for raw generation; "
                "evaluation is still blocked until approval."
            )
        command.extend(["--execute", "--allow-network-model"])
        if args.phase != "smoke":
            if not args.allow_full_run:
                raise ValueError("Pilot/test execution requires --allow-full-run")
            command.append("--allow-large-run")
    if args.check_results:
        command.append("--check-results")
    if args.require_complete:
        command.append("--require-complete")
    if args.continue_on_error:
        command.append("--continue-on-error")
    return command, assignment, profile_sha256, issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True)
    parser.add_argument("--phase", required=True, choices=PHASES)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output" / "track_c_generation"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-full-run", action="store_true")
    parser.add_argument(
        "--allow-pending-input-audit",
        action="store_true",
        help=(
            "Allow raw LLM generation while the independent input audit is "
            "pending. This does not bypass the audit required by prepare/evaluation."
        ),
    )
    parser.add_argument("--check-results", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.execute and args.check_results:
        raise ValueError("Choose either --execute or --check-results")
    if args.require_complete and not args.check_results:
        raise ValueError("--require-complete requires --check-results")
    if args.allow_full_run and not args.execute:
        raise ValueError("--allow-full-run is only meaningful with --execute")
    if args.allow_pending_input_audit and not args.execute:
        raise ValueError(
            "--allow-pending-input-audit is only meaningful with --execute"
        )
    command, assignment, profile_sha256, issues = build_command(args)
    print(
        json.dumps(
            {
                "student": assignment["student_name"],
                "model": assignment["model_label"],
                "phase": args.phase,
                "profile_sha256": profile_sha256,
                "human_audit": (
                    "APPROVED"
                    if not issues
                    else "PENDING_RAW_GENERATION_ALLOWED"
                    if args.allow_pending_input_audit
                    else "PENDING"
                ),
                "command": shlex.join(command),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
