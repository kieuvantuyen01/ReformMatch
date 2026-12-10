#!/usr/bin/env python3
"""Attach approved human labels to a freshly prepared Track C evaluator input.

Unlike ``finalize.py`` -- which re-validates the frozen review manifest against
``prepared_input_sha256`` and every per-record ``candidate_ir_sha256`` -- this
joins labels by the stable blind ``record_id``.  After the P1(i) coefficient-key
normalization the candidate IR of some records changes, so the frozen review
manifest no longer hashes-matches; but the human label describes the candidate's
*correctness*, not its serialization, so joining by blind id is the correct and
reproducible operation.

Usage::

    PYTHONPATH=. .venv/bin/python -m src.experiment.track_c.merge_labels \
      --prepared output/prepared.json \
      --labels output/track_c_test_human_labeled.json \
      --output output/merged.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


def merge_labels(prepared: dict[str, Any], labels_document: dict[str, Any]) -> dict[str, Any]:
    """Return ``prepared`` with human labels attached to each record by id.

    ``outcomes`` (and every other field of the prepared input) are carried over
    unchanged, so the pipeline / structurally-valid partitions still work.  A
    prepared record whose label or provenance is absent raises ``ValueError``
    instead of silently producing an unlabelled (unscorable) record.
    """
    prepared_records = prepared.get("records")
    if not isinstance(prepared_records, list):
        raise ValueError("prepared input has no records list")
    label_records = labels_document.get("records")
    if not isinstance(label_records, list):
        raise ValueError("labels document has no records list")

    by_id: dict[str, tuple[Any, Any]] = {}
    for record in label_records:
        record_id = record.get("record_id")
        if record_id is None:
            continue
        by_id[record_id] = (
            record.get("is_semantically_equivalent", record.get("label")),
            record.get("gold_label_provenance"),
        )

    merged_records: list[dict[str, Any]] = []
    missing: list[str] = []
    counts: Counter[str] = Counter()
    for source in prepared_records:
        record_id = source.get("record_id")
        if record_id not in by_id:
            missing.append(str(record_id))
            continue
        label, provenance = by_id[record_id]
        if provenance is None:
            missing.append(str(record_id))
            continue
        record = dict(source)
        record["is_semantically_equivalent"] = label
        record["gold_label_provenance"] = provenance
        merged_records.append(record)
        if label is True:
            counts["equivalent"] += 1
        elif label is False:
            counts["not_equivalent"] += 1
        else:
            counts["out_of_scope"] += 1

    if missing:
        raise ValueError(
            "labels missing for prepared record(s): " + ", ".join(missing[:10])
        )

    payload = dict(prepared)
    payload["records"] = merged_records
    payload["label_merge"] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "labels_source": None,
        "records": len(merged_records),
    }
    payload["label_summary"] = {
        "equivalent": counts["equivalent"],
        "not_equivalent": counts["not_equivalent"],
        "out_of_scope": counts["out_of_scope"],
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    prepared = json.loads(args.prepared.read_text(encoding="utf-8"))
    labels_document = json.loads(args.labels.read_text(encoding="utf-8"))
    payload = merge_labels(prepared, labels_document)
    payload["label_merge"]["labels_source"] = str(args.labels)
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
