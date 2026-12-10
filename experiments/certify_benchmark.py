"""Attach independent oracle labels and evidence to a generated benchmark.

This stage is intentionally separate from benchmark generation and from
EquiCEval.  It calls ``src.benchmark.independent_oracle.independent_label`` and
preserves unknown labels instead of manufacturing binary answers.  A disproved
semantics-preserving transformation fails the run by default; ineffective
mutation attempts are transparently regrouped as equivalent.

Example::

    PYTHONPATH=. .venv/bin/python -m experiments.certify_benchmark \
        --input data/generated_benchmark_v5.json \
        --output data/certified_benchmark_v5_independent.json \
        --contract feasible_set_and_objective_affine

.. warning::
    ``data/certified_multi_instance_v1.json`` is **frozen**: it is the artifact
    named by ``paper_brainstorm/equiceval_v3.tex`` (255 equivalent / 334 faulty /
    11 unknown; test 63/83/4). The independent oracle has since been extended, so
    recertifying v1 with this script yields different labels (262/338/0). Do not
    overwrite v1. The frozen contract is pinned by
    ``tests/test_contract_v1_artifact.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark.independent_oracle import (
    independent_label,
    replay_feasible_set_counterexample,
)
from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.contracts import SUPPORTED_CONTRACTS


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode()
    return _sha256_bytes(payload)


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> Optional[bool]:
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def certify_record(record: Dict[str, Any], contract: str) -> Dict[str, Any]:
    reference = ir_from_dict(record["reference_ir"])
    candidate = ir_from_dict(record["candidate_ir"])
    construction_label = record.get("label")
    label = None
    evidence = None
    proposed = record.get("proposed_counterexample")
    if proposed is not None:
        label, evidence = replay_feasible_set_counterexample(
            reference, candidate, proposed
        )
    if label is None:
        label, evidence = independent_label(reference, candidate, contract)
    return {
        **record,
        "construction_label": construction_label,
        "label": label,
        "label_verified": isinstance(label, bool),
        "oracle_evidence": evidence,
        "reference_sha256": _sha256_json(record["reference_ir"]),
        "candidate_sha256": _sha256_json(record["candidate_ir"]),
    }


def build_certified(raw: Dict[str, Any], contract: str,
                    allow_conflicts: bool = False) -> Dict[str, Any]:
    source_groups = {
        "equivalent_records": list(raw.get("equivalent_records", [])),
        "mutant_records": list(raw.get("mutant_records", [])),
    }
    certified_groups: Dict[str, list] = {
        "equivalent_records": [],
        "mutant_records": [],
        "unknown_records": [],
    }
    status_counts = Counter()
    method_counts = Counter()
    family_counts = defaultdict(Counter)
    conflicts = []
    invalid_equivalent_transforms = []

    for group, records in source_groups.items():
        for index, record in enumerate(records, 1):
            certified = certify_record(record, contract)
            certified["source_group"] = group
            construction = certified.get("construction_label")
            label = certified.get("label")
            status = "unknown" if label is None else "verified"
            if isinstance(label, bool) and isinstance(construction, bool) and label != construction:
                status = ("ineffective_mutation" if group == "mutant_records"
                          else "invalid_equivalent_transform")
                conflicts.append(certified["record_id"])
                if group == "equivalent_records":
                    invalid_equivalent_transforms.append(certified["record_id"])
            status_counts[(group, status)] += 1
            evidence = certified.get("oracle_evidence") or {}
            method_counts[(group, evidence.get("method", "unavailable"))] += 1
            family_counts[(group, certified.get("family", "unknown"))][status] += 1
            if label is True:
                certified_groups["equivalent_records"].append(certified)
            elif label is False:
                certified_groups["mutant_records"].append(certified)
            else:
                certified_groups["unknown_records"].append(certified)
            if index % 100 == 0 or index == len(records):
                print(f"  {group}: {index}/{len(records)}")
    if invalid_equivalent_transforms and not allow_conflicts:
        raise RuntimeError(
            "Independent oracle disproved semantics-preserving transformations: "
            f"{invalid_equivalent_transforms[:10]}"
        )

    summary = {
        "by_group_status": {
            f"{group}:{status}": count
            for (group, status), count in sorted(status_counts.items())
        },
        "by_group_oracle": {
            f"{group}:{method}": count
            for (group, method), count in sorted(method_counts.items())
        },
        "by_group_family": {
            f"{group}:{family}": dict(sorted(counts.items()))
            for (group, family), counts in sorted(family_counts.items())
        },
        "conflict_record_ids": conflicts,
        "invalid_equivalent_transform_ids": invalid_equivalent_transforms,
    }
    source_version = raw.get("version")
    if isinstance(source_version, str) and source_version.startswith("multi-instance-generated-"):
        certified_version = source_version.replace("generated", "certified")
    else:
        certified_version = "certified-v5"
    return {
        "version": certified_version,
        "meta": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_version": source_version,
            "contract": contract,
            "labeler": "src.benchmark.independent_oracle.independent_label",
            "unknown_policy": "preserve_as_none",
            "git_commit": _git_commit(),
            "git_dirty": _git_dirty(),
        },
        "families": raw.get("families", []),
        "n_families": raw.get("n_families"),
        "n_base_instances": raw.get("n_base_instances"),
        "split_unit": (raw.get("meta") or {}).get("split_unit"),
        "split_policy": (raw.get("meta") or {}).get("split_policy"),
        "n_equivalent_source": len(source_groups["equivalent_records"]),
        "n_mutant_source": len(source_groups["mutant_records"]),
        "n_equivalent_verified": len(certified_groups["equivalent_records"]),
        "n_mutant_verified": len(certified_groups["mutant_records"]),
        "n_unknown": len(certified_groups["unknown_records"]),
        "n_ineffective_mutations": sum(
            count for (group, status), count in status_counts.items()
            if group == "mutant_records" and status == "ineffective_mutation"
        ),
        "certification_summary": summary,
        **certified_groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract", choices=SUPPORTED_CONTRACTS,
                        default="feasible_set_and_objective_affine")
    parser.add_argument("--allow-conflicts", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        parser.error(f"Input not found: {args.input}")
    if args.output.exists():
        parser.error("Output already exists; choose a new path to preserve the audit trail")

    source_bytes = args.input.read_bytes()
    raw = json.loads(source_bytes)
    certified = build_certified(raw, args.contract, args.allow_conflicts)
    certified["meta"]["source_path"] = str(args.input)
    certified["meta"]["source_sha256"] = _sha256_bytes(source_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certified, indent=2, ensure_ascii=False))
    print(
        f"Wrote {args.output}: equivalent_verified={certified['n_equivalent_verified']}, "
        f"mutant_verified={certified['n_mutant_verified']}, "
        f"unknown={certified['n_unknown']}"
    )


if __name__ == "__main__":
    main()
