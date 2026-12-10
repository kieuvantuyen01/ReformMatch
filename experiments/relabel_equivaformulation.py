r"""Phase 3 — gán nhãn độc lập cho EquivaFormulation theo contract.

Reference = bản gốc O (``output/root_lp/<id>/model.lp``, sinh bởi
``experiments/gen_equivaformulation_root_lp.py``); candidate = các biến thể
``_c…_l`` trong archive gốc.

Nhãn được suy **độc lập** với EquiCEval:

1. Hoán đổi/chiếu biến theo ``variable_mappings.json`` do dataset công bố và
   theo phép khử đại số (slack / biến phụ) — đây là dữ liệu ngoài, không phải
   kết luận của EquiCEval.
2. Quyết định nhãn do ``src.benchmark.independent_oracle.independent_label``
   đưa ra (liệt kê nguyên nhỏ, khớp hoán vị đổi tên, kiểm chứa LP độc lập).
3. Mọi phán quyết đều kèm bằng chứng máy kiểm lại được.

Nhãn công bố gốc (quasi-Karp) được giữ nguyên trong trường
``published_label``; nhãn mới nằm ở ``relabeled_label`` với giá trị
``True``/``False``/``None`` (None = chưa đủ bằng chứng).

Chạy::

    PYTHONPATH=. .venv/bin/python -m experiments.relabel_equivaformulation \
        --contract feasible_set_and_objective_affine \
        --output data/equiva_relabeled_objective_affine.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from src.benchmark.equivaformulation import (
    SOURCE,
    VARIABLE_MAPPINGS_FILENAME,
    build_records,
    file_sha256,
)
from src.benchmark.independent_relabel import (
    build_root_to_candidate,
    check_equivalence,
    constant_objective_non_equivalence,
    eliminate_to_keep,
    project_reference,
    read_published_map,
)
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT, SUPPORTED_CONTRACTS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "external" / "EquivaFormulation" / "sample-data-easy"
DEFAULT_REFERENCE_ROOT = ROOT / "output" / "root_lp"


def label_record(record: Dict[str, Any], contract: str, data_root: Path,
                 safety_box_bound: float | None = None) -> Dict[str, Any]:
    from src.benchmark.verified_evaluation import ir_from_dict

    instance_id = record["source_instance_id"]
    suffix = record["variation_suffix"]
    reference = ir_from_dict(record["raw_reference_ir"])
    candidate = ir_from_dict(record["raw_candidate_ir"])

    published = read_published_map(
        Path(data_root) / instance_id / f"{instance_id}_{suffix}" / VARIABLE_MAPPINGS_FILENAME)
    mapping = (build_root_to_candidate(published, reference.variables, candidate.variables)
               if published else None)

    mapping_used: Dict[str, Any] = {}
    if mapping is None:
        certificate = constant_objective_non_equivalence(reference, candidate)
        if certificate is not None:
            label, evidence = certificate
            return {"label": label, "evidence": evidence,
                    "mapping_used": mapping_used,
                    "label_source": "constant_objective_certificate"}
        return {"label": None,
                "evidence": {"method": "unsupported",
                             "reason": "no valid published variable correspondence"},
                "mapping_used": mapping_used, "label_source": "unsupported"}

    mapping_used = {r: dict(expr) for r, expr in mapping.items()}
    projected = project_reference(reference, mapping, candidate)
    if projected is None:
        certificate = constant_objective_non_equivalence(reference, candidate)
        if certificate is not None:
            label, evidence = certificate
            return {"label": label, "evidence": evidence,
                    "mapping_used": mapping_used,
                    "label_source": "constant_objective_certificate"}
        return {
            "label": None,
            "evidence": {
                "method": "unsupported",
                "reason": ("mapping is not a safe one-to-one coordinate change "
                           "for independent relabelling"),
            },
            "mapping_used": mapping_used,
            "label_source": "unsupported",
        }
    image = set().union(*mapping.values())
    reduced, eliminations = eliminate_to_keep(candidate, image)
    label, evidence = check_equivalence(
        projected, reduced, contract,
        raw_reference=reference, raw_candidate=candidate,
        root_to_candidate=mapping, candidate_eliminations=eliminations,
        safety_box_bound=safety_box_bound)
    if label is not None:
        return {"label": label, "evidence": evidence,
                "mapping_used": mapping_used, "label_source": "milp_containment"}

    # §1153: không đủ bằng chứng thì để "chưa xác định", tuyệt đối không ép.
    return {"label": None, "evidence": evidence,
            "mapping_used": mapping_used, "label_source": "unresolved"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--contract", default=PRIMARY_EQUIVAFORMULATION_CONTRACT,
                        choices=SUPPORTED_CONTRACTS)
    parser.add_argument("--instances", nargs="*", default=None)
    parser.add_argument("--suffixes", nargs="*", default=None,
                        help="mặc định: c…l khi có --reference-root, ngược lại d…l")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--safety-box", type=float, default=None,
                        help="Hộp B hữu hạn (§M0) để lấy phản ví dụ khi miền không "
                             "bị chặn; chỉ tạo nhãn False kèm scope=box, không "
                             "dùng để chứng minh True.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"--output đã tồn tại: {args.output}")
    if not args.reference_root.is_dir():
        parser.error(f"reference root không tồn tại: {args.reference_root}")

    records = build_records(args.data_root, instance_ids=args.instances,
                            suffixes=args.suffixes,
                            reference_root=args.reference_root)
    if args.limit:
        records = records[: args.limit]
    if not records:
        parser.error("không dựng được cặp nào")

    entries: List[Dict[str, Any]] = []
    for record in records:
        try:
            result = label_record(record, args.contract, args.data_root,
                                  safety_box_bound=args.safety_box)
        except Exception as exc:  # noqa: BLE001 - ghi lại để điều tra, không giấu
            result = {
                "label": None,
                "evidence": {"method": "error",
                             "error": f"{type(exc).__name__}: {exc}"},
                "mapping_used": {},
                "label_source": "unresolved",
            }
        published = bool(record["is_semantically_equivalent"])
        relabeled = result["label"]
        entries.append({
            "record_id": record["record_id"],
            "source_instance_id": record["source_instance_id"],
            "variation_suffix": record["variation_suffix"],
            "transformation_label": record["transformation_label"],
            "published_label": published,
            "relabeled_label": relabeled,
            "agrees_with_published": (relabeled is not None and relabeled == published),
            "label_source": result["label_source"],
            "contract": args.contract,
            "evidence": result["evidence"],
            "mapping_used": result["mapping_used"],
            "source_artifacts": record.get("source_artifacts", {}),
        })

    by_suffix: Dict[str, Dict[str, int]] = {}
    for entry in entries:
        bucket = by_suffix.setdefault(entry["variation_suffix"],
                                      {"n": 0, "True": 0, "False": 0, "None": 0})
        bucket["n"] += 1
        bucket[str(entry["relabeled_label"])] += 1

    label_counts = Counter(str(e["relabeled_label"]) for e in entries)
    source_counts = Counter(e["label_source"] for e in entries)
    labeled = sum(1 for e in entries if e["relabeled_label"] is not None)
    summary = {
        "total": len(entries),
        "labeled": labeled,
        "unlabeled": len(entries) - labeled,
        "coverage": (labeled / len(entries)) if entries else None,
        "by_label": dict(label_counts),
        "by_label_source": dict(source_counts),
        "by_suffix": by_suffix,
        "published_equivalent": sum(1 for e in entries if e["published_label"]),
        "agreement": sum(1 for e in entries if e["agrees_with_published"]),
        "disagreements": [
            {"record_id": e["record_id"], "published": e["published_label"],
             "relabeled": e["relabeled_label"]}
            for e in entries
            if e["relabeled_label"] is not None
            and e["relabeled_label"] != e["published_label"]
        ],
    }

    payload = {
        "label_schema": "equivaformulation-relabel-2.0-safe",
        "contract": args.contract,
        "reference_root": str(args.reference_root),
        "data_root": str(args.data_root),
        "safety_box_bound": args.safety_box,
        "label_source": "independent (published variable_mappings + MILP containment, "
                        "witness re-verified on the original models)",
        "dataset_provenance": SOURCE,
        "pipeline_sha256": {
            "adapter": file_sha256(ROOT / "src/benchmark/equivaformulation.py"),
            "independent_relabel": file_sha256(
                ROOT / "src/benchmark/independent_relabel.py"),
            "independent_oracle": file_sha256(
                ROOT / "src/benchmark/independent_oracle.py"),
            "contract_definitions": file_sha256(
                ROOT / "src/equiceval/contracts.py"),
            "relabel_runner": file_sha256(Path(__file__)),
        },
        "note": ("Nhãn công bố (published_label) là quasi-Karp cấp transformation; "
                 "nhãn relabeled chỉ được gán khi có chứng minh (MILP + xác minh trên mô "
                 "hình gốc). Không đủ bằng chứng hoặc không có tương ứng biến → None "
                 "(§1153)."),
        "summary": summary,
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"contract={args.contract} total={summary['total']} "
          f"labeled={summary['labeled']} ({summary['coverage']:.3f}) "
          f"by_label={summary['by_label']} by_source={summary['by_label_source']}")
    print(f"agreement with published: {summary['agreement']}/{summary['total']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
