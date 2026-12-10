"""Two-reviewer gold-label protocol for frozen Track C LLM outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


LABELS = ("equivalent", "not_equivalent", "out_of_scope")
REQUIRED_CHECKS = (
    "candidate_matches_problem_statement",
    "variables_domains_complete",
    "constraints_complete",
    "objective_complete",
)


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_output_review_manifest(
    prepared: dict[str, Any],
    review_assignments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if prepared.get("schema_version") != "equiceval-track-c-evaluator-input-v1":
        raise ValueError("Unsupported Track C evaluator-input schema")
    packets = []
    records = []
    for record in prepared.get("records", []):
        metadata = record["track_c_metadata"]
        candidate_sha256 = _sha256_json(record["candidate_ir"])
        packets.append(
            {
                "output_id": record["record_id"],
                "family": record["family"],
                "question": metadata["question"],
                "reference_ir": record["reference_ir"],
                "candidate_ir": record["candidate_ir"],
            }
        )
        review_record = {
                "output_id": record["record_id"],
                "reference_ir_sha256": metadata["reference_ir_sha256"],
                "candidate_ir_sha256": candidate_sha256,
                "reviewer_1": None,
                "reviewer_2": None,
                "adjudication": None,
                "final_label": None,
                "notes": "",
            }
        if review_assignments is not None:
            operator = metadata.get("student")
            if operator not in review_assignments:
                raise ValueError(f"No review assignment for model operator {operator!r}")
            assignment = review_assignments[operator]
            reviewers = assignment.get("reviewers")
            adjudicator = assignment.get("adjudicator")
            if (not isinstance(reviewers, list) or len(reviewers) != 2
                    or len(set(reviewers)) != 2 or operator in reviewers
                    or adjudicator in reviewers or adjudicator == operator):
                raise ValueError(f"Invalid review assignment for {operator!r}")
            review_record.update({
                "model_operator_id": operator,
                "expected_reviewer_1": reviewers[0],
                "expected_reviewer_2": reviewers[1],
                "expected_adjudicator": adjudicator,
            })
        records.append(review_record)
    return {
        "schema_version": "equiceval-track-c-output-review-v1",
        "status": "pending",
        "prepared_input_sha256": _sha256_json(prepared),
        "blinding": (
            "review packets omit model, prompt, seed, and student; keep the "
            "identity key unavailable to reviewers until labels are frozen"
        ),
        "policy": {
            "required_independent_reviewers": 2,
            "labels": list(LABELS),
            "required_checks": list(REQUIRED_CHECKS),
            "adjudication": (
                "reviewers label independently; a third named adjudicator resolves "
                "disagreement after both initial labels are frozen"
            ),
            "ai_policy": (
                "AI or EquiCEval may provide a separate diagnostic but cannot serve "
                "as either human gold-label reviewer"
            ),
            "assignment_policy": (
                "each operator is excluded from their own model; each student "
                "reviews exactly two 480-output model sets"
                if review_assignments is not None else "not_locked_in_this_manifest"
            ),
        },
        "review_packets": packets,
        "records": records,
    }


def validate_output_review(path: Path | str, prepared: dict[str, Any]) -> list[str]:
    try:
        review = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"unreadable_review:{type(exc).__name__}"]
    issues: list[str] = []
    if review.get("schema_version") != "equiceval-track-c-output-review-v1":
        issues.append("wrong_schema_version")
    if review.get("prepared_input_sha256") != _sha256_json(prepared):
        issues.append("wrong_prepared_input_sha256")
    expected_manifest = build_output_review_manifest(prepared)
    if review.get("review_packets") != expected_manifest["review_packets"]:
        issues.append("review_packets_changed")
    if review.get("status") != "approved":
        issues.append("review_not_approved")
    expected = {record["record_id"] for record in prepared.get("records", [])}
    records = review.get("records")
    if not isinstance(records, list):
        return issues + ["records_not_a_list"]
    by_id = {
        record.get("output_id"): record
        for record in records
        if isinstance(record, dict)
    }
    if set(by_id) != expected:
        issues.append("review_output_set_mismatch")
    for output_id in expected:
        record = by_id.get(output_id, {})
        expected_record = next(
            item for item in expected_manifest["records"] if item["output_id"] == output_id
        )
        for hash_key in ("reference_ir_sha256", "candidate_ir_sha256"):
            if record.get(hash_key) != expected_record[hash_key]:
                issues.append(f"{output_id}:wrong_{hash_key}")
        reviews = []
        for key in ("reviewer_1", "reviewer_2"):
            item = record.get(key)
            if not isinstance(item, dict):
                issues.append(f"{output_id}:{key}_missing")
                continue
            reviewer_id = str(item.get("reviewer_id", "")).strip()
            label = item.get("label")
            checks = item.get("checks")
            if not reviewer_id:
                issues.append(f"{output_id}:{key}_id_missing")
            if label not in LABELS:
                issues.append(f"{output_id}:{key}_invalid_label")
            if not isinstance(checks, dict) or any(
                check not in checks or type(checks[check]) is not bool
                for check in REQUIRED_CHECKS
            ):
                issues.append(f"{output_id}:{key}_checks_incomplete")
            reviews.append((reviewer_id, label))
        if len(reviews) != 2:
            continue
        if reviews[0][0] == reviews[1][0]:
            issues.append(f"{output_id}:reviewers_not_independent")
        expected_reviewers = (
            record.get("expected_reviewer_1"), record.get("expected_reviewer_2")
        )
        if any(expected_reviewers):
            if tuple(item[0] for item in reviews) != expected_reviewers:
                issues.append(f"{output_id}:reviewers_do_not_match_locked_assignment")
            if record.get("model_operator_id") in {item[0] for item in reviews}:
                issues.append(f"{output_id}:operator_reviewed_own_model")
        final_label = record.get("final_label")
        if reviews[0][1] == reviews[1][1]:
            if final_label != reviews[0][1]:
                issues.append(f"{output_id}:wrong_consensus_label")
        else:
            adjudication = record.get("adjudication")
            if not isinstance(adjudication, dict):
                issues.append(f"{output_id}:adjudication_missing")
            else:
                adjudicator_id = str(adjudication.get("adjudicator_id", "")).strip()
                if not adjudicator_id or adjudicator_id in {
                    reviews[0][0],
                    reviews[1][0],
                }:
                    issues.append(f"{output_id}:invalid_adjudicator")
                if (record.get("expected_adjudicator")
                        and adjudicator_id != record["expected_adjudicator"]):
                    issues.append(f"{output_id}:adjudicator_does_not_match_locked_assignment")
                if adjudication.get("label") not in LABELS:
                    issues.append(f"{output_id}:invalid_adjudication_label")
                if final_label != adjudication.get("label"):
                    issues.append(f"{output_id}:wrong_adjudicated_label")
    return issues
