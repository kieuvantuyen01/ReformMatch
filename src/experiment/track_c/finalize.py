#!/usr/bin/env python3
"""Attach approved blinded human labels to frozen Track C evaluator records."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from src.experiment.track_c.output_review import validate_output_review


LABEL_TO_VALUE = {
    "equivalent": True,
    "not_equivalent": False,
    "out_of_scope": None,
}


def finalize(prepared: dict, review_path: Path) -> dict:
    issues = validate_output_review(review_path, prepared)
    if issues:
        raise ValueError(
            "Track C output review is not approved or is inconsistent ("
            + ", ".join(issues[:10])
            + ")"
        )
    review_bytes = review_path.read_bytes()
    review = json.loads(review_bytes)
    labels = {item["output_id"]: item["final_label"] for item in review["records"]}
    records = []
    for source in prepared["records"]:
        record = dict(source)
        label = labels[record["record_id"]]
        record["is_semantically_equivalent"] = LABEL_TO_VALUE[label]
        record["gold_label_provenance"] = {
            "protocol": "two_independent_human_reviewers_with_adjudication_v1",
            "blinded": True,
            "label": label,
            "review_manifest_sha256": hashlib.sha256(review_bytes).hexdigest(),
        }
        records.append(record)
    counts = Counter(labels.values())
    return {
        "schema_version": "equiceval-track-c-human-labeled-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prepared_input_sha256": review["prepared_input_sha256"],
        "review_manifest": {
            "path": str(review_path.resolve()),
            "sha256": hashlib.sha256(review_bytes).hexdigest(),
        },
        "generation_summary": prepared["summary"],
        "label_summary": {
            "equivalent": counts["equivalent"],
            "not_equivalent": counts["not_equivalent"],
            "out_of_scope": counts["out_of_scope"],
        },
        "records": records,
        "outcomes": prepared["outcomes"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    prepared = json.loads(args.prepared.read_text(encoding="utf-8"))
    payload = finalize(prepared, args.review)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(payload["label_summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
