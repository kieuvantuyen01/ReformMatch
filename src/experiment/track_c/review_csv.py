"""CSV round-trip for the blinded two-reviewer Track C output review.

The JSON manifest produced by :mod:`src.experiment.track_c.create_output_review`
is the source of truth.  This module only moves labels in and out of CSV so
human reviewers can work in a spreadsheet; it never invents labels and never
reveals model, prompt, seed or student (the ``output_id`` is already the blind
hash emitted by :func:`build_output_review_manifest`).

Subcommands:
    csv-export  write a per-reviewer CSV sheet from a review manifest;
    csv-import  merge annotated CSVs back into the manifest.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any

from src.experiment.track_c.output_review import (
    LABELS,
    REQUIRED_CHECKS,
    validate_output_review,
)


CSV_COLUMNS = (
    "output_id", "family", "question", "reference", "candidate", "slot",
    "reviewer_id", "label",
    "check_candidate_matches_problem_statement",
    "check_variables_domains_complete",
    "check_constraints_complete",
    "check_objective_complete",
    "notes",
)
_TRUE = {"true", "t", "1", "yes", "y"}


def _linear_expr(coeffs: dict[str, Any]) -> str:
    return " + ".join(f"{coeff}*{name}" for name, coeff in coeffs.items()) or "0"


def format_ir(ir: dict[str, Any]) -> str:
    """One-line human-readable rendering of a CanonicalIR dict for review."""
    variables = ir.get("variables", {})
    var_txt = "; ".join(
        f"{name}:{spec.get('var_type', 'continuous')}"
        f"[{spec.get('lower_bound')},{spec.get('upper_bound')}]"
        for name, spec in variables.items()
    )
    objective = (
        f"{ir.get('objective_sense', 'minimize')} "
        f"{_linear_expr(ir.get('objective_coeffs', {}))}"
    )
    constant = ir.get("objective_constant") or 0
    if constant:
        objective += f" + {constant}"
    constraints = []
    for constraint in ir.get("constraints", []):
        rhs = -float(constraint.get("constant", 0.0))
        constraints.append(
            f"{constraint.get('name', '?')}: "
            f"{_linear_expr(constraint.get('coeffs', {}))} "
            f"{constraint.get('sense', '<=')} {rhs}"
        )
    return f"VARS: {var_txt} | OBJ: {objective} | CONS: " + " ; ".join(constraints)


def _packet_rows(packets, slot: str = "") -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for packet in packets:
        writer.writerow({
            "output_id": packet["output_id"],
            "family": packet.get("family") or "",
            "question": packet.get("question") or "",
            "reference": format_ir(packet["reference_ir"]),
            "candidate": format_ir(packet["candidate_ir"]),
            "slot": slot,
            "reviewer_id": "",
            "label": "",
            "check_candidate_matches_problem_statement": "",
            "check_variables_domains_complete": "",
            "check_constraints_complete": "",
            "check_objective_complete": "",
            "notes": "",
        })
    return buffer.getvalue()


def _packets_by_id(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {packet["output_id"]: packet for packet in manifest.get("review_packets", [])}


def export_review_csv(manifest: dict[str, Any], output: Path, slot: str = "") -> int:
    packets = [packet for packet in manifest.get("review_packets", [])]
    output.write_text(_packet_rows(packets, slot), encoding="utf-8")
    return len(packets)


def export_adjudication_csv(manifest: dict[str, Any], output: Path) -> int:
    """Rows only for pairs where the two reviewers disagree."""
    wanted = set()
    for record in manifest.get("records", []):
        first = record.get("reviewer_1") or {}
        second = record.get("reviewer_2") or {}
        if not first.get("label") or not second.get("label"):
            continue
        if first["label"] == second["label"]:
            continue
        wanted.add(record["output_id"])
    packets = [
        packet
        for packet in manifest.get("review_packets", [])
        if packet["output_id"] in wanted
    ]
    output.write_text(_packet_rows(packets, "adjudication"), encoding="utf-8")
    return len(packets)


def export_assigned_review_csv(
    manifest: dict[str, Any], reviewer_id: str, output: Path, *, adjudication: bool = False
) -> int:
    """Export only the blinded rows assigned to one named student."""
    packet_by_id = _packets_by_id(manifest)
    assigned = []
    for record in manifest.get("records", []):
        if adjudication:
            first, second = record.get("reviewer_1") or {}, record.get("reviewer_2") or {}
            if (record.get("expected_adjudicator") == reviewer_id
                    and first.get("label") and second.get("label")
                    and first["label"] != second["label"]):
                assigned.append((packet_by_id[record["output_id"]], "adjudication"))
            continue
        for slot in ("reviewer_1", "reviewer_2"):
            if record.get(f"expected_{slot}") == reviewer_id:
                assigned.append((packet_by_id[record["output_id"]], slot))
    rows = []
    for packet, slot in assigned:
        rendered = list(csv.DictReader(io.StringIO(_packet_rows([packet], slot))))
        rows.extend(rendered)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    output.write_text(buffer.getvalue(), encoding="utf-8")
    return len(rows)


def _parse_bool(value: Any) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text == "":
        return None
    return text in _TRUE


def import_review_csv(manifest: dict[str, Any], csv_paths: list[Path]) -> dict[str, Any]:
    """Fill reviewer_1/reviewer_2/adjudication from annotated CSV row sets."""
    by_output: dict[str, dict[str, Any]] = {}
    for path in csv_paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                slot = (row.get("slot") or "").strip()
                if slot not in ("reviewer_1", "reviewer_2", "adjudication"):
                    continue
                output_id = (row.get("output_id") or "").strip()
                label = (row.get("label") or "").strip()
                reviewer_id = (row.get("reviewer_id") or "").strip()
                if not output_id or not label:
                    continue
                if label not in LABELS:
                    raise ValueError(f"{output_id}: invalid label {label!r}")
                checks = {
                    check: _parse_bool(row.get(f"check_{check}"))
                    for check in REQUIRED_CHECKS
                }
                by_output.setdefault(output_id, {})[slot] = {
                    "reviewer_id": reviewer_id,
                    "label": label,
                    "checks": checks,
                    "notes": row.get("notes", ""),
                }

    updated = []
    for record in manifest.get("records", []):
        entry = by_output.get(record["output_id"], {})
        new_record = dict(record)
        for slot in ("reviewer_1", "reviewer_2"):
            if slot in entry:
                new_record[slot] = {
                    "reviewer_id": entry[slot]["reviewer_id"],
                    "label": entry[slot]["label"],
                    "checks": entry[slot]["checks"],
                }
        if "adjudication" in entry:
            new_record["adjudication"] = {
                "adjudicator_id": entry["adjudication"]["reviewer_id"],
                "label": entry["adjudication"]["label"],
            }
        first = new_record.get("reviewer_1") or {}
        second = new_record.get("reviewer_2") or {}
        if first.get("label") and first.get("label") == second.get("label"):
            new_record["final_label"] = first["label"]
        elif "adjudication" in entry:
            new_record["final_label"] = entry["adjudication"]["label"]
        updated.append(new_record)

    merged = dict(manifest)
    merged["records"] = updated
    merged["status"] = "approved"
    return merged


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("csv-export", help="write reviewer CSV sheets")
    export.add_argument("--review", type=Path, required=True)
    export.add_argument("--slot", choices=["reviewer_1", "reviewer_2", "adjudication"],
                        default="")
    export.add_argument("--reviewer-id",
                        help="export only rows locked to this reviewer/adjudicator")
    export.add_argument("--output", type=Path, required=True)

    import_cmd = sub.add_parser("csv-import", help="merge annotated CSVs")
    import_cmd.add_argument("--review", type=Path, required=True)
    import_cmd.add_argument("--prepared", type=Path, required=True,
                            help="Frozen evaluator-input JSON the review was built from")
    import_cmd.add_argument("--csv", type=Path, nargs="+", required=True)
    import_cmd.add_argument("--approve", action="store_true")
    import_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    if args.command == "csv-export":
        manifest = _load(args.review)
        if args.reviewer_id:
            count = export_assigned_review_csv(
                manifest, args.reviewer_id, args.output,
                adjudication=args.slot == "adjudication",
            )
        elif args.slot == "adjudication":
            count = export_adjudication_csv(manifest, args.output)
        else:
            count = export_review_csv(manifest, args.output, args.slot)
        print(f"Wrote {count} rows -> {args.output}")
        return 0

    prepared = _load(args.prepared)
    manifest = import_review_csv(_load(args.review), args.csv)
    issues = validate_output_review(_write_temp(manifest, args.output), prepared)
    if issues:
        manifest["status"] = "pending"
        args.output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if args.approve:
            parser.error("Review is not approvable: " + ", ".join(issues[:5]))
        print(f"Merged with {len(issues)} issue(s); status=pending -> {args.output}")
        return 1
    print(f"Merged approved review -> {args.output}")
    return 0


def _write_temp(manifest: dict[str, Any], output: Path) -> Path:
    """Materialize the manifest so ``validate_output_review`` can read it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    raise SystemExit(main())
