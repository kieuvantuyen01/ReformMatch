#!/usr/bin/env python3
"""Validate the logical release gates for EquiCEval-Bench v1.

This validator checks both the record JSON Schema and the cross-record rules
that JSON Schema cannot express: split leakage, contrast twins, evidence replay,
annotation independence, and relation-label minimums.  It has no solver
dependency.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


PROFILE_FIELDS: Tuple[str, ...] = (
    "ingestion",
    "alignment",
    "feasible_same_space",
    "feasible_projected",
    "objective_order",
    "optimal_value",
    "optimizer_set",
)
OUTCOMES = {"true", "false", "unknown", "unsupported", "not_applicable", "absent"}
VERDICTS = {"equivalent", "faulty", "unresolved"}
SPLITS = {"train", "validation", "test"}
SHA256 = re.compile(r"^[a-f0-9]{64}$")


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_records(path: Path) -> List[Dict[str, Any]]:
    payload = _load_json(path)
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("records"), list):
        records = payload["records"]
    else:
        raise ValueError("Dataset must be a JSON list or an object containing a 'records' list")
    if not all(isinstance(row, dict) for row in records):
        raise ValueError("Every dataset record must be a JSON object")
    return records


def validate_json_schema(
    records: Sequence[Mapping[str, Any]], schema: Mapping[str, Any]
) -> List[str]:
    """Return stable, human-readable Draft 2020-12 validation errors."""
    try:
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError as exc:  # pragma: no cover - fresh installs use requirements.txt
        raise RuntimeError(
            "jsonschema is required for the dataset release gate; install requirements.txt"
        ) from exc
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors: List[str] = []
    for index, record in enumerate(records):
        rid = record.get("record_id", f"<record-{index}>")
        for issue in sorted(validator.iter_errors(record), key=lambda item: list(item.path)):
            pointer = ".".join(str(part) for part in issue.path) or "<record>"
            errors.append(f"{rid}: schema {pointer}: {issue.message}")
    return errors


def _require_mapping(record: Mapping[str, Any], key: str, errors: List[str]) -> Mapping[str, Any]:
    value = record.get(key)
    if not isinstance(value, dict):
        errors.append(f"{record.get('record_id', '<missing-id>')}: '{key}' must be an object")
        return {}
    return value


def _profile_status(profile: Mapping[str, Any], field: str) -> Any:
    outcome = profile.get(field)
    return outcome.get("status") if isinstance(outcome, dict) else None


def _validate_headline_contract(
    record: Mapping[str, Any], profile: Mapping[str, Any], errors: List[str]
) -> None:
    """Reject records whose Boolean headline contradicts the seven-field profile.

    The headline contract is projected feasible-set equality plus preservation
    of objective order.  Alignment failure alone is not evidence that two
    formulations differ; it must remain unresolved.
    """
    rid = record.get("record_id", "<missing-id>")
    verdict = record.get("headline_verdict")
    required = {
        "ingestion": _profile_status(profile, "ingestion"),
        "alignment": _profile_status(profile, "alignment"),
        "feasible_projected": _profile_status(profile, "feasible_projected"),
        "objective_order": _profile_status(profile, "objective_order"),
    }
    if verdict == "equivalent":
        bad = sorted(name for name, status in required.items() if status != "true")
        if bad:
            errors.append(
                f"{rid}: equivalent headline requires true profile states for {bad}"
            )
    elif verdict == "faulty":
        decisive = (
            required["ingestion"] == "false"
            or required["feasible_projected"] == "false"
            or required["objective_order"] == "false"
        )
        if not decisive:
            errors.append(
                f"{rid}: faulty headline needs a false ingestion, projected-feasibility, "
                "or objective-order relation"
            )
    elif verdict == "unresolved":
        if all(status == "true" for status in required.values()):
            errors.append(
                f"{rid}: unresolved headline contradicts a fully true headline profile"
            )


def validate_records(
    records: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    release: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    record_ids: set[str] = set()
    candidate_hashes: set[str] = set()
    ancestor_splits: Dict[str, set[str]] = defaultdict(set)
    contrast_sets: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    relation_label_counts: Counter[Tuple[str, str]] = Counter()
    boundary_counts: Counter[str] = Counter()
    layer_counts: Counter[str] = Counter()
    layer_base_ids: Dict[str, set[str]] = defaultdict(set)
    base_reference_hashes: Dict[str, set[str]] = defaultdict(set)
    natural_grid: set[Tuple[str, str, str, str]] = set()
    relation_ids = {row["id"] for row in protocol["relation_families"]}
    paired_relations = {
        row["id"] for row in protocol["relation_families"]
        if row.get("evaluation_stratum") == "paired_headline"
    }
    boundary_relations = {
        row["id"] for row in protocol["relation_families"]
        if row.get("evaluation_stratum") == "profiled_boundary"
    }

    required = {
        "record_id", "dataset_version", "layer", "base_problem_id",
        "generation_ancestor_id", "family", "split", "relation_family",
        "contrast_set_id", "construction_intent", "reference", "candidate",
        "semantic_profile", "headline_verdict", "mapping_oracle", "evidence",
        "annotations", "provenance",
    }

    for index, record in enumerate(records):
        rid = record.get("record_id", f"<record-{index}>")
        missing = sorted(required - set(record))
        if missing:
            errors.append(f"{rid}: missing required fields {missing}")
            continue

        if not isinstance(rid, str) or not rid:
            errors.append(f"record {index}: invalid record_id")
        elif rid in record_ids:
            errors.append(f"{rid}: duplicate record_id")
        else:
            record_ids.add(rid)

        if record["dataset_version"] != "1.0":
            errors.append(f"{rid}: dataset_version must be '1.0'")
        if record["split"] not in SPLITS:
            errors.append(f"{rid}: invalid split {record['split']!r}")
        if record["headline_verdict"] not in VERDICTS:
            errors.append(f"{rid}: invalid headline_verdict {record['headline_verdict']!r}")
        layer_counts[str(record["layer"])] += 1
        layer_base_ids[str(record["layer"])].add(str(record["base_problem_id"]))

        ancestor = record["generation_ancestor_id"]
        ancestor_splits[str(ancestor)].add(record["split"])

        candidate = _require_mapping(record, "candidate", errors)
        candidate_hash = candidate.get("representation_sha256")
        if not isinstance(candidate_hash, str) or not SHA256.fullmatch(candidate_hash):
            errors.append(f"{rid}: candidate representation_sha256 is invalid")
        elif candidate_hash in candidate_hashes:
            errors.append(f"{rid}: duplicate candidate representation_sha256")
        else:
            candidate_hashes.add(candidate_hash)

        reference = _require_mapping(record, "reference", errors)
        reference_hash = reference.get("representation_sha256")
        if not isinstance(reference_hash, str) or not SHA256.fullmatch(reference_hash):
            errors.append(f"{rid}: reference representation_sha256 is invalid")
        else:
            base_reference_hashes[str(record["base_problem_id"])].add(reference_hash)

        profile = _require_mapping(record, "semantic_profile", errors)
        for field in PROFILE_FIELDS:
            outcome = profile.get(field)
            if not isinstance(outcome, dict):
                errors.append(f"{rid}: semantic_profile.{field} must be an object")
                continue
            status = outcome.get("status")
            if status not in OUTCOMES:
                errors.append(f"{rid}: invalid status for semantic_profile.{field}")
            if status in {"unknown", "unsupported", "absent"} and not outcome.get("reason_code"):
                errors.append(f"{rid}: semantic_profile.{field} needs a reason_code for {status}")
            if not isinstance(outcome.get("evidence_ids"), list):
                errors.append(f"{rid}: semantic_profile.{field}.evidence_ids must be a list")
        _validate_headline_contract(record, profile, errors)

        evidence = _require_mapping(record, "evidence", errors)
        certificates = evidence.get("certificate_ids")
        witnesses = evidence.get("witness_ids")
        replay = evidence.get("independent_replay")
        if not isinstance(certificates, list) or not isinstance(witnesses, list):
            errors.append(f"{rid}: evidence IDs must be lists")
            certificates, witnesses = [], []
        if record["headline_verdict"] == "equivalent":
            if replay != "passed" or not certificates:
                errors.append(f"{rid}: equivalent verdict needs a replayed positive certificate")
        elif record["headline_verdict"] == "faulty":
            if replay != "passed" or not (witnesses or certificates):
                errors.append(f"{rid}: faulty verdict needs replayed negative evidence")
        elif replay == "failed":
            errors.append(f"{rid}: unresolved evidence replay cannot be marked failed")

        if record["layer"] == "controlled_relation_twins":
            if record["relation_family"] not in relation_ids:
                errors.append(f"{rid}: relation_family is not declared in the protocol")
            if record["relation_family"] not in paired_relations:
                errors.append(f"{rid}: relation is not declared as paired_headline")
            contrast_id = record.get("contrast_set_id")
            if not isinstance(contrast_id, str) or not contrast_id:
                errors.append(f"{rid}: controlled record needs contrast_set_id")
            else:
                contrast_sets[contrast_id].append(record)
            if record["headline_verdict"] in {"equivalent", "faulty"}:
                relation_label_counts[(record["relation_family"], record["headline_verdict"])] += 1
        elif record["layer"] == "profiled_semantic_boundaries":
            if record["relation_family"] not in relation_ids:
                errors.append(f"{rid}: relation_family is not declared in the protocol")
            if record["relation_family"] not in boundary_relations:
                errors.append(f"{rid}: relation is not declared as profiled_boundary")
            if record.get("contrast_set_id") is not None:
                errors.append(f"{rid}: profiled boundary must not use contrast_set_id")
            if record.get("construction_intent") != "profiled_boundary":
                errors.append(f"{rid}: profiled boundary needs construction_intent=profiled_boundary")
            boundary_counts[record["relation_family"]] += 1
        elif record["layer"] == "natural_llm_holdout":
            expected_relation = protocol["layers"]["natural_llm_holdout"].get(
                "relation_family_id", "natural_llm_output"
            )
            if record["relation_family"] != expected_relation:
                errors.append(
                    f"{rid}: natural holdout relation_family must be {expected_relation!r}"
                )
            provenance = _require_mapping(record, "provenance", errors)
            for field in ("model_id", "model_revision", "prompt_id", "repeat_id", "raw_response_sha256"):
                if field not in provenance or provenance[field] in (None, ""):
                    errors.append(f"{rid}: natural holdout provenance needs {field}")
            annotations = _require_mapping(record, "annotations", errors)
            independent = annotations.get("independent", [])
            annotator_ids = {
                item.get("annotator_id") for item in independent if isinstance(item, dict)
            }
            required_annotators = protocol["layers"]["natural_llm_holdout"][
                "required_independent_annotators"
            ]
            if len(annotator_ids - {None, ""}) < required_annotators:
                errors.append(f"{rid}: natural holdout needs {required_annotators} independent annotators")
            if annotations.get("adjudication_status") != "resolved":
                errors.append(f"{rid}: natural holdout adjudication is not resolved")
            if provenance.get("generator_operator_id") in annotator_ids:
                errors.append(f"{rid}: model operator must not annotate their own output")
            profile_hashes = {
                item.get("profile_sha256") for item in independent if isinstance(item, dict)
            }
            if len(profile_hashes - {None, ""}) > 1 and not annotations.get("adjudicator_id"):
                errors.append(f"{rid}: annotation disagreement needs a third adjudicator")
            grid_key = (
                str(record["base_problem_id"]), str(provenance.get("model_id")),
                str(provenance.get("prompt_id")), str(provenance.get("repeat_id")),
            )
            if grid_key in natural_grid:
                errors.append(f"{rid}: duplicate natural holdout base/model/prompt/repeat cell")
            natural_grid.add(grid_key)
        else:
            errors.append(f"{rid}: invalid layer {record['layer']!r}")

    for ancestor, splits in sorted(ancestor_splits.items()):
        if len(splits) > 1:
            errors.append(f"generation ancestor {ancestor!r} crosses splits: {sorted(splits)}")
    for base_id, hashes in sorted(base_reference_hashes.items()):
        if len(hashes) > 1:
            errors.append(
                f"base problem {base_id!r} points to {len(hashes)} different references"
            )

    expected_twins = {"equivalent_twin", "non_equivalent_twin"}
    for contrast_id, members in sorted(contrast_sets.items()):
        intents = [row.get("construction_intent") for row in members]
        if len(members) != 2 or set(intents) != expected_twins:
            errors.append(
                f"contrast set {contrast_id!r} must contain exactly one equivalent_twin "
                "and one non_equivalent_twin"
            )
        if len({row.get("generation_ancestor_id") for row in members}) != 1:
            errors.append(f"contrast set {contrast_id!r} mixes generation ancestors")
        if len({row.get("relation_family") for row in members}) != 1:
            errors.append(f"contrast set {contrast_id!r} mixes relation families")

    if release:
        controlled_spec = protocol["layers"]["controlled_relation_twins"]
        if layer_counts["controlled_relation_twins"] != controlled_spec["target_verified_pairs"]:
            errors.append(
                "release count not met: controlled_relation_twins has "
                f"{layer_counts['controlled_relation_twins']}, needs "
                f"{controlled_spec['target_verified_pairs']}"
            )
        if len(layer_base_ids["controlled_relation_twins"]) != controlled_spec["target_base_problem_count"]:
            errors.append(
                "release base count not met: controlled_relation_twins has "
                f"{len(layer_base_ids['controlled_relation_twins'])}, needs "
                f"{controlled_spec['target_base_problem_count']}"
            )
        minimum = protocol["layers"]["controlled_relation_twins"][
            "minimum_verified_pairs_per_relation_per_gold_label"
        ]
        for relation in sorted(paired_relations):
            for verdict in ("equivalent", "faulty"):
                count = relation_label_counts[(relation, verdict)]
                if count < minimum:
                    errors.append(
                        f"release minimum not met: {relation}/{verdict} has {count}, needs {minimum}"
                    )
        boundary_minimum = protocol["layers"]["profiled_semantic_boundaries"][
            "minimum_profiled_records_per_relation"
        ]
        for relation in sorted(boundary_relations):
            count = boundary_counts[relation]
            if count < boundary_minimum:
                errors.append(
                    f"release minimum not met: {relation}/profiled has {count}, "
                    f"needs {boundary_minimum}"
                )
        natural_spec = protocol["layers"]["natural_llm_holdout"]
        if layer_counts["natural_llm_holdout"] != natural_spec["target_raw_outputs"]:
            errors.append(
                "release count not met: natural_llm_holdout has "
                f"{layer_counts['natural_llm_holdout']}, needs {natural_spec['target_raw_outputs']}"
            )
        if len(layer_base_ids["natural_llm_holdout"]) != natural_spec["target_base_problem_count"]:
            errors.append(
                "release base count not met: natural_llm_holdout has "
                f"{len(layer_base_ids['natural_llm_holdout'])}, needs "
                f"{natural_spec['target_base_problem_count']}"
            )
        if protocol.get("status") != "release_candidate":
            warnings.append("protocol status is not 'release_candidate'")

    return {
        "valid": not errors,
        "release_mode": release,
        "record_count": len(records),
        "controlled_contrast_set_count": len(contrast_sets),
        "layer_counts": dict(sorted(layer_counts.items())),
        "layer_base_problem_counts": {
            layer: len(values) for layer, values in sorted(layer_base_ids.items())
        },
        "relation_label_counts": {
            f"{relation}:{verdict}": count
            for (relation, verdict), count in sorted(relation_label_counts.items())
        },
        "profiled_boundary_counts": dict(sorted(boundary_counts.items())),
        "errors": errors,
        "warnings": warnings,
    }


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSON list or object with a records list")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/equiceval_bench_v1_protocol.json"),
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("schemas/equiceval_bench_v1_record.schema.json"),
    )
    parser.add_argument("--release", action="store_true", help="also enforce release-size gates")
    parser.add_argument("--report", type=Path, help="optional path for the JSON report")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        records = load_records(args.dataset)
        protocol = _load_json(args.protocol)
        report = validate_records(records, protocol, release=args.release)
        schema_errors = validate_json_schema(records, _load_json(args.schema))
        if schema_errors:
            report["errors"] = schema_errors + report["errors"]
            report["valid"] = False
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError, KeyError) as exc:
        report = {"valid": False, "errors": [str(exc)], "warnings": []}

    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report.get("valid") else 1


if __name__ == "__main__":
    sys.exit(main())
