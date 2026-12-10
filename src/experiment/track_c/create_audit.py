#!/usr/bin/env python3
"""Create the two-reviewer audit manifest that must be completed before Track C."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.benchmark.track_c_dataset import TrackCDataset


ROOT = Path(__file__).resolve().parents[3]


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def build_manifest(dataset: TrackCDataset) -> dict:
    return {
        "schema_version": "equiceval-track-c-human-audit-v1",
        "status": "pending",
        "dataset_path": _portable_path(dataset.path),
        "dataset_sha256": dataset.file_sha256,
        "policy": {
            "required_independent_reviewers": 2,
            "checks": [
                "question_is_self_contained",
                "question_matches_reference_ir",
                "notation_is_unambiguous",
                "no_solution_or_prompt_leakage",
            ],
            "approval_rule": (
                "both reviewers approve every check; disagreements require a named "
                "adjudicator and a documented resolution"
            ),
        },
        "records": [
            {
                "problem_id": problem.problem_id,
                "pool": problem.pool,
                "family": problem.family,
                "question_sha256": problem.question_sha256,
                "reference_ir_sha256": problem.reference_ir_sha256,
                "reviewer_1": None,
                "reviewer_2": None,
                "adjudication": None,
                "decision": "pending",
                "notes": "",
            }
            for problem in dataset.problems
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    payload = build_manifest(TrackCDataset.load(args.dataset))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote pending audit for {len(payload['records'])} problems: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
