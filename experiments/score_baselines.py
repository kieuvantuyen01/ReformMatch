r"""Chấm baseline trên dataset có nhãn (tier 2) — **chỉ baseline**.

Một lệnh = một pipeline. Runner này KHÔNG chạy EquiCEval. Muốn chấm EquiCEval
hãy chạy `experiments.evaluate_equiceval --equiceval-only` (lệnh riêng).

Baseline hỗ trợ:
- ``refform`` / ``strong``: bản viết lại chuẩn hoá của Refai--Ahmed.
- ``ra_original``: bản trung thành arXiv:2510.16943 (component metrics).
- ``quasi_karp``: EquivaMap/quasi-Karp từ ``published_label`` (tự thêm khi có).

Chạy::

    PYTHONPATH=. .venv/bin/python -m experiments.score_baselines \
        --dataset data/equivaformulation_affine_v2c_benchmark.json \
        --contract feasible_set_and_objective_affine --mapping provided \
        --baselines refform strong --baseline-impl refform_strong \
        --output output/baseline_run.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from experiments.evaluate_equiceval import (
    BASELINE_MODES,
    BASELINE_IMPLS,
    apply_mapping_policy,
    score_baselines,
    stratified_limit,
    load_dataset,
    _config_analysis,
    _fmt,
)
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT, SUPPORTED_CONTRACTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="File JSON mới; không ghi đè")
    parser.add_argument("--contract", choices=SUPPORTED_CONTRACTS,
                        default=PRIMARY_EQUIVAFORMULATION_CONTRACT)
    parser.add_argument("--baselines", nargs="+", choices=list(BASELINE_MODES),
                        default=list(BASELINE_MODES))
    parser.add_argument("--baseline-impl", choices=list(BASELINE_IMPLS),
                        default="refform_strong")
    parser.add_argument("--use-record-labels", action="store_true")
    parser.add_argument("--mapping", choices=["provided", "discover"], default="provided")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    if not args.dataset.exists():
        parser.error(f"Dataset not found: {args.dataset}")

    raw = json.loads(args.dataset.read_text())
    if isinstance(raw, dict) and raw.get("contract") is not None \
            and raw["contract"] != args.contract:
        parser.error("dataset.contract không khớp --contract "
                     f"({raw['contract']!r} != {args.contract!r})")

    records = stratified_limit(load_dataset(args.dataset), args.limit, args.seed)
    apply_mapping_policy(records, args.mapping)
    baseline_modes = tuple(args.baselines)
    print(f"[baseline] {len(records)} records from {args.dataset} "
          f"(baselines={baseline_modes}, impl={args.baseline_impl}, mapping={args.mapping})")

    baseline_scores = score_baselines(records, baseline_modes, args.baseline_impl)

    # Build analysis rows: label from dataset, no EquiCEval verdict. The FPR/
    # recall of each baseline are computed against the dataset label only.
    rows: list[Dict[str, Any]] = []
    for record in records:
        scores = baseline_scores.get(record["record_id"], {})
        rows.append({
            "record_id": record["record_id"],
            "family": record.get("family"),
            "label": record.get("is_semantically_equivalent"),
            "diagnostic": {"verdict": "unresolved"},
            "baseline_scores": scores,
            "anomaly_score": 0.0,
        })
    analysis = _config_analysis(rows, baseline_modes)

    payload = {
        "pipeline": "baselines_only",
        "dataset": str(args.dataset),
        "dataset_contract": (raw.get("contract") if isinstance(raw, dict) else None),
        "contract": args.contract,
        "mapping_policy": args.mapping,
        "baseline_impl": args.baseline_impl,
        "n_records": len(records),
        "n_labeled": sum(1 for r in rows if r["label"] is not None),
        "meta_analysis": analysis,
        "baseline_scores": baseline_scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(f"[baseline] saved -> {args.output}")
    for mode, b in sorted(analysis["baselines"].items()):
        print(f"  {mode:12s} n={payload['n_labeled']:4d} "
              f"FPR={_fmt(b['false_alarm_rate'])} recall={_fmt(b['error_recall'])} "
              f"AUROC={_fmt(b['auroc'])}")


if __name__ == "__main__":
    main()
