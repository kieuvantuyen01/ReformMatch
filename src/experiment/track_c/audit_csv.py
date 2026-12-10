"""CSV round-trip for the frozen two-reviewer Track C input audit.

The JSON manifest produced by :mod:`src.experiment.track_c.create_audit` is the
source of truth.  That manifest stores only hashes, so this module joins it with
the locked dataset to emit a human-readable packet (question + reference IR)
that reviewers can fill in a spreadsheet.  It never invents approvals: a record
is approved only when two independent reviewers pass all four checks.

Subcommands:
    csv-export  write a per-reviewer CSV sheet from the audit manifest;
    csv-import  merge annotated CSVs back into the manifest.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

from src.benchmark.track_c_dataset import TrackCDataset
from src.experiment.track_c.audit import REQUIRED_CHECKS, validate_audit
from src.experiment.track_c.review_csv import format_ir


ROOT = Path(__file__).resolve().parents[3]

CSV_COLUMNS = (
    "problem_id", "pool", "family", "question", "reference", "slot",
    "reviewer_id",
    "check_question_is_self_contained",
    "check_question_matches_reference_ir",
    "check_notation_is_unambiguous",
    "check_no_solution_or_prompt_leakage",
    "notes",
)
_TRUE = {"true", "t", "1", "yes", "y"}
_SLOTS = ("reviewer_1", "reviewer_2")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dataset_for(manifest: dict[str, Any]) -> TrackCDataset:
    raw = manifest.get("dataset_path")
    if not raw:
        raise ValueError("audit manifest has no dataset_path")
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / path
    dataset = TrackCDataset.load(path)
    if dataset.file_sha256 != manifest.get("dataset_sha256"):
        raise ValueError("audit dataset hash differs from the manifest")
    return dataset


def _rows(manifest: dict[str, Any], dataset: TrackCDataset, slot: str) -> str:
    by_id = {problem.problem_id: problem for problem in dataset.problems}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for record in manifest.get("records", []):
        problem = by_id.get(record["problem_id"])
        if problem is None:
            raise ValueError(f"problem {record['problem_id']} missing from dataset")
        writer.writerow({
            "problem_id": record["problem_id"],
            "pool": record.get("pool") or problem.pool,
            "family": record.get("family") or problem.family,
            "question": problem.question,
            "reference": format_ir(problem.reference_ir),
            "slot": slot,
            "reviewer_id": "",
            "check_question_is_self_contained": "",
            "check_question_matches_reference_ir": "",
            "check_notation_is_unambiguous": "",
            "check_no_solution_or_prompt_leakage": "",
            "notes": "",
        })
    return buffer.getvalue()


def export_audit_csv(
    manifest: dict[str, Any], dataset: TrackCDataset, output: Path, slot: str = ""
) -> int:
    output.write_text(_rows(manifest, dataset, slot), encoding="utf-8")
    return len(manifest.get("records", []))


def _parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text == "":
        return None
    return text in _TRUE


def import_audit_csv(
    manifest: dict[str, Any], csv_paths: list[Path]
) -> dict[str, Any]:
    """Fill reviewer_1/reviewer_2 and decisions from annotated CSV row sets."""
    by_problem: dict[str, dict[str, dict[str, Any]]] = {}
    for path in csv_paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                slot = (row.get("slot") or "").strip()
                if slot not in _SLOTS:
                    continue
                problem_id = (row.get("problem_id") or "").strip()
                reviewer_id = (row.get("reviewer_id") or "").strip()
                if not problem_id or not reviewer_id:
                    continue
                by_problem.setdefault(problem_id, {})[slot] = {
                    "reviewer_id": reviewer_id,
                    "checks": {
                        check: _parse_bool(row.get(f"check_{check}"))
                        for check in REQUIRED_CHECKS
                    },
                    "notes": (row.get("notes") or "").strip(),
                }

    updated = []
    all_approved = True
    for record in manifest.get("records", []):
        new_record = dict(record)
        entry = by_problem.get(record["problem_id"], {})
        for slot in _SLOTS:
            if slot in entry:
                new_record[slot] = {
                    "reviewer_id": entry[slot]["reviewer_id"],
                    "checks": entry[slot]["checks"],
                }
        first = new_record.get("reviewer_1") or {}
        second = new_record.get("reviewer_2") or {}
        approved = (
            bool(first)
            and bool(second)
            and first.get("reviewer_id") != second.get("reviewer_id")
            and all(first.get("checks", {}).get(c) is True for c in REQUIRED_CHECKS)
            and all(second.get("checks", {}).get(c) is True for c in REQUIRED_CHECKS)
        )
        new_record["decision"] = "approved" if approved else "pending"
        if not approved:
            all_approved = False
        notes = "; ".join(
            f"{slot}:{entry[slot]['notes']}"
            for slot in _SLOTS
            if slot in entry and entry[slot]["notes"]
        )
        if notes:
            new_record["notes"] = notes
        updated.append(new_record)

    merged = dict(manifest)
    merged["records"] = updated
    merged["status"] = "approved" if all_approved else "pending"
    return merged


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("csv-export", help="write a reviewer CSV sheet")
    export.add_argument("--audit", type=Path, required=True)
    export.add_argument("--slot", choices=list(_SLOTS), default="")
    export.add_argument("--output", type=Path, required=True)

    import_cmd = sub.add_parser("csv-import", help="merge annotated CSVs")
    import_cmd.add_argument("--audit", type=Path, required=True)
    import_cmd.add_argument("--csv", type=Path, nargs="+", required=True)
    import_cmd.add_argument("--approve", action="store_true")
    import_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    if args.command == "csv-export":
        manifest = _load(args.audit)
        dataset = _dataset_for(manifest)
        count = export_audit_csv(manifest, dataset, args.output, args.slot)
        print(f"Wrote {count} rows -> {args.output}")
        return 0

    manifest = _load(args.audit)
    dataset = _dataset_for(manifest)
    merged = import_audit_csv(manifest, args.csv)
    _write(args.output, merged)
    issues = validate_audit(args.output, dataset)
    if issues:
        if args.approve:
            parser.error("Audit is not approvable: " + ", ".join(issues[:5]))
        print(f"Merged with {len(issues)} issue(s); status=pending -> {args.output}")
        return 1
    print(f"Merged approved audit -> {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
