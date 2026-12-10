"""Validation for the frozen two-reviewer Track C audit manifest."""

from __future__ import annotations

import json
from pathlib import Path

from src.benchmark.track_c_dataset import TrackCDataset


REQUIRED_CHECKS = (
    "question_is_self_contained",
    "question_matches_reference_ir",
    "notation_is_unambiguous",
    "no_solution_or_prompt_leakage",
)


def validate_audit(path: Path | str, dataset: TrackCDataset) -> list[str]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"unreadable_audit:{type(exc).__name__}"]
    issues: list[str] = []
    if payload.get("schema_version") != "equiceval-track-c-human-audit-v1":
        issues.append("wrong_schema_version")
    if payload.get("dataset_sha256") != dataset.file_sha256:
        issues.append("wrong_dataset_sha256")
    if payload.get("status") != "approved":
        issues.append("audit_not_approved")
    records = payload.get("records")
    if not isinstance(records, list):
        return issues + ["records_not_a_list"]
    by_id = {
        record.get("problem_id"): record
        for record in records
        if isinstance(record, dict)
    }
    if set(by_id) != {problem.problem_id for problem in dataset.problems}:
        issues.append("audit_problem_set_mismatch")
    for problem in dataset.problems:
        record = by_id.get(problem.problem_id, {})
        if record.get("question_sha256") != problem.question_sha256:
            issues.append(f"{problem.problem_id}:wrong_question_sha256")
        if record.get("reference_ir_sha256") != problem.reference_ir_sha256:
            issues.append(f"{problem.problem_id}:wrong_reference_ir_sha256")
        if record.get("decision") != "approved":
            issues.append(f"{problem.problem_id}:not_approved")
        reviewers = []
        for key in ("reviewer_1", "reviewer_2"):
            review = record.get(key)
            if not isinstance(review, dict):
                issues.append(f"{problem.problem_id}:{key}_missing")
                continue
            reviewer_id = str(review.get("reviewer_id", "")).strip()
            if not reviewer_id:
                issues.append(f"{problem.problem_id}:{key}_id_missing")
            reviewers.append(reviewer_id)
            checks = review.get("checks")
            if not isinstance(checks, dict) or any(
                checks.get(check) is not True for check in REQUIRED_CHECKS
            ):
                issues.append(f"{problem.problem_id}:{key}_checks_incomplete")
        if len(reviewers) == 2 and reviewers[0] == reviewers[1]:
            issues.append(f"{problem.problem_id}:reviewers_not_independent")
    return issues
