r"""Xuất EquivaFormulation sang schema dataset ``data/equiceval_*.json``.

Mục đích: đưa EquivaFormulation về **cùng định dạng** với benchmark tự sinh để
có thể chấm bằng đúng runner ``experiments.evaluate_equiceval`` (ô A/B). Nhờ vậy
hai tế bào EquivaFormulation chỉ khác các ô A/B ở ``--dataset``.

- Reference = bản gốc O (``<reference-root>/<id>/model.lp``).
- Candidate = các biến thể ``_c…_l`` trong archive.
- Nhãn = ``relabeled_label`` từ file relabel độc lập, đúng contract đã chốt.
- Ánh xạ biến công bố được nhúng sẵn vào ``provided_substitutions`` + ``reference_ir``
  đã chiếu, nhưng ``raw_reference_ir``/``raw_candidate_ir`` vẫn được giữ nên điều
  kiện ``--mapping provided`` / ``--mapping discover`` (paper §9.1 D1) chọn được
  lúc chấm, không bị nướng cứng vào dataset.

Chạy::

    PYTHONPATH=. .venv/bin/python -m experiments.export_equivaformulation_benchmark \
        --data-root external/EquivaFormulation/sample-data-easy \
        --reference-root output/root_lp \
        --relabeled-labels data/equiva_affine_labels_v1_safe.json \
        --contract feasible_set_and_objective_affine \
        --output data/equivaformulation_affine_benchmark.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from experiments.run_equivaformulation import (
    _source_hash_mismatches,
    filter_records_by_reference,
)
from src.benchmark.equivaformulation import SOURCE, build_records, file_sha256, summary
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT, SUPPORTED_CONTRACTS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "external" / "EquivaFormulation" / "sample-data-easy"
DEFAULT_REFERENCE_ROOT = ROOT / "output" / "root_lp"
LABEL_SCHEMA = "equivaformulation-relabel-2.0-safe"


def attach_labels(records: List[Dict[str, Any]], payload: Dict[str, Any],
                  contract: str) -> Counter:
    """Gán ``is_semantically_equivalent`` từ relabeled_label; trả Counter nguồn nhãn.

    Không có nhãn hoặc nguồn không khớp hash → giữ ``None`` (không ép, §1153).
    """
    by_id = {e["record_id"]: e for e in (payload.get("entries") or [])}
    if len(by_id) != len(payload.get("entries") or []):
        raise ValueError("file relabel có record_id trùng nhau")
    counts: Counter = Counter()
    for record in records:
        entry = by_id.get(record["record_id"])
        if entry is None:
            record["is_semantically_equivalent"] = None
            record["relabeled_label_source"] = "missing"
            counts["missing"] += 1
            continue
        if entry.get("contract") != contract:
            raise ValueError(f"contract của nhãn {record['record_id']} không khớp")
        mismatches = _source_hash_mismatches(record, entry)
        if mismatches:
            raise ValueError(
                f"LP/mapping hiện tại không khớp artifact relabel ({record['record_id']}): "
                f"{mismatches}. Hãy relabel lại.")
        label = entry["relabeled_label"]
        record["is_semantically_equivalent"] = label
        record["published_label"] = entry.get("published_label")
        record["relabeled_label_source"] = entry.get("label_source")
        counts[str(label)] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--relabeled-labels", type=Path, required=True)
    parser.add_argument("--contract", choices=SUPPORTED_CONTRACTS,
                        default=PRIMARY_EQUIVAFORMULATION_CONTRACT)
    parser.add_argument("--instances", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"--output đã tồn tại: {args.output}")
    if not args.reference_root.is_dir():
        parser.error(f"reference root không tồn tại: {args.reference_root}")
    if not args.relabeled_labels.is_file():
        parser.error(f"file relabel không tồn tại: {args.relabeled_labels}")

    payload = json.loads(args.relabeled_labels.read_text(encoding="utf-8"))
    if payload.get("label_schema") != LABEL_SCHEMA:
        parser.error(f"file relabel thiếu schema {LABEL_SCHEMA}")
    if payload.get("contract") != args.contract:
        parser.error("contract của file relabel không khớp: "
                     f"{payload.get('contract')!r} != {args.contract!r}")

    records = build_records(args.data_root, instance_ids=args.instances,
                            reference_root=args.reference_root)
    records, excluded, reference_funnel = filter_records_by_reference(
        records, solver_time_limit=1.0)
    if args.limit:
        records = records[: args.limit]
    if not records:
        parser.error("không dựng được cặp nào")
    label_counts = attach_labels(records, payload, args.contract)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "equivalent_records": [], "mutant_records": [], "natural_records": []}
    for record in records:
        label = record["is_semantically_equivalent"]
        if label is True:
            record["record_type"] = "equivalent"
            buckets["equivalent_records"].append(record)
        elif label is False:
            record["record_type"] = "mutant"
            buckets["mutant_records"].append(record)
        else:
            record["record_type"] = "unlabeled"
            buckets["natural_records"].append(record)

    out_payload = {
        "dataset": "EquivaFormulation",
        "benchmark_schema": "equiceval-benchmark-1.0",
        "contract": args.contract,
        "label_source": "independent relabel (relabeled_label); mapping baked in",
        "relabel_file": str(args.relabeled_labels),
        "relabel_file_sha256": file_sha256(args.relabeled_labels),
        "data_root": str(args.data_root),
        "reference_root": str(args.reference_root),
        "provided_mapping": True,
        "dataset_provenance": SOURCE,
        "reference_acceptance": reference_funnel,
        "summary": {**summary(records), "label_counts": dict(label_counts)},
        **buckets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump(out_payload, handle, ensure_ascii=False, indent=2, allow_nan=False)

    s = out_payload["summary"]
    print(f"contract={args.contract} pairs={s['total_pairs']} "
          f"eq={s['equivalent']} non_eq={s['non_equivalent']} unlabeled={s['unknown_label']}")
    print(f"excluded_references={reference_funnel['excluded']} "
          f"by_reason={reference_funnel['by_reason']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
