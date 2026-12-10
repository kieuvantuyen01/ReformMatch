r"""Chạy pilot EquivaFormulation an toàn bằng một lệnh.

Quy trình gồm: chọn 12--20 bài gốc theo ba mức kích thước, tạo reference,
relabel độc lập cho ba contract, chạy contract chính có/không mapping, rồi sinh
báo cáo ngắn và danh sách ca cần kiểm tra thủ công. Mọi cấu hình dùng đúng cùng
instance IDs.

Ví dụ::

    PYTHONPATH=. .venv/bin/python -m experiments.run_equivaformulation_pilot \
      --data-root external/EquivaFormulation/sample-data-easy \
      --pilot-size 12 --seed 42 \
      --run-dir output/pilots/equiva_pilot_01

Nếu reference đã được tạo trước, thêm ``--reference-root <thư mục>``. Dùng
``--plan-only`` để chỉ sinh manifest và xem các lệnh sẽ chạy.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from src.benchmark.equivaformulation import VARIABLE_MAPPINGS_FILENAME, file_sha256
from src.equiceval.contracts import (
    ARGMIN,
    OBJECTIVE_VALUE,
    PRIMARY_EQUIVAFORMULATION_CONTRACT,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT / "external" / "EquivaFormulation" / "sample-data-easy"
MIN_PILOT_SIZE = 12
MAX_PILOT_SIZE = 20
VARIATION_SUFFIXES = tuple("cdefghijkl")
CONTRACT = PRIMARY_EQUIVAFORMULATION_CONTRACT
EVALUATION_CONTRACTS = (CONTRACT, OBJECTIVE_VALUE, ARGMIN)


class PilotError(RuntimeError):
    """Lỗi có thể trình bày trực tiếp cho người vận hành."""


def _git_commit() -> str | None:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git_dirty() -> bool | None:
    proc = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return bool(proc.stdout.strip()) if proc.returncode == 0 else None


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def profile_instance(instance_dir: Path, require_root_code: bool = True) -> Dict[str, Any] | None:
    """Mô tả một bài gốc bằng các biến thể LP thực sự có trên đĩa."""
    instance_id = instance_dir.name
    root_code = instance_dir / "optimus-code.py"
    if require_root_code and not root_code.is_file():
        return None

    variations = []
    for suffix in VARIATION_SUFFIXES:
        variation_dir = instance_dir / f"{instance_id}_{suffix}"
        lp_path = variation_dir / "model.lp"
        if not lp_path.is_file():
            continue
        mapping_path = variation_dir / VARIABLE_MAPPINGS_FILENAME
        variations.append({
            "suffix": suffix,
            "lp_path": str(lp_path),
            "lp_bytes": lp_path.stat().st_size,
            "mapping_present": mapping_path.is_file(),
            "mapping_sha256": file_sha256(mapping_path),
        })
    if not variations:
        return None
    return {
        "instance_id": instance_id,
        "root_code_present": root_code.is_file(),
        "root_code_sha256": file_sha256(root_code),
        "variation_count": len(variations),
        "suffixes": [v["suffix"] for v in variations],
        "total_candidate_lp_bytes": sum(v["lp_bytes"] for v in variations),
        "mapping_count": sum(bool(v["mapping_present"]) for v in variations),
        "variations": variations,
    }


def discover_profiles(data_root: Path, require_root_code: bool = True) -> List[Dict[str, Any]]:
    profiles = []
    for path in sorted(data_root.iterdir(), key=lambda p: p.name):
        if path.is_dir():
            profile = profile_instance(path, require_root_code=require_root_code)
            if profile is not None:
                profiles.append(profile)
    return profiles


def _size_tiers(profiles: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    ordered = sorted(profiles, key=lambda p: (
        p["total_candidate_lp_bytes"], p["instance_id"]))
    tiers: List[List[Dict[str, Any]]] = [[], [], []]
    for index, profile in enumerate(ordered):
        tier = min(2, (3 * index) // max(1, len(ordered)))
        item = dict(profile)
        item["size_tier"] = ("small", "medium", "large")[tier]
        tiers[tier].append(item)
    return tiers


def select_pilot_profiles(profiles: Sequence[Dict[str, Any]], pilot_size: int,
                          seed: int) -> List[Dict[str, Any]]:
    """Lấy mẫu xác định, luân phiên nhỏ/vừa/lớn thay vì lấy các ID đầu tiên."""
    if not MIN_PILOT_SIZE <= pilot_size <= MAX_PILOT_SIZE:
        raise ValueError(
            f"pilot-size phải trong [{MIN_PILOT_SIZE}, {MAX_PILOT_SIZE}]")
    if len(profiles) < pilot_size:
        raise ValueError(
            f"chỉ tìm thấy {len(profiles)} bài hợp lệ, cần ít nhất {pilot_size}")

    tiers = _size_tiers(profiles)
    rng = random.Random(seed)
    for tier in tiers:
        rng.shuffle(tier)
    selected: List[Dict[str, Any]] = []
    while len(selected) < pilot_size:
        progressed = False
        for tier in tiers:
            if tier and len(selected) < pilot_size:
                selected.append(tier.pop())
                progressed = True
        if not progressed:
            break
    return selected


def _module_command(module: str, *args: object) -> List[str]:
    return [sys.executable, "-m", module, *(str(arg) for arg in args)]


def _contract_key(contract: str) -> str:
    return {
        CONTRACT: "affine",
        OBJECTIVE_VALUE: "exact_value",
        ARGMIN: "argmin",
    }[contract]


def build_pipeline_commands(*, data_root: Path, reference_root: Path,
                            run_dir: Path, instance_ids: Sequence[str],
                            budget: float, timeout: float,
                            generate_references: bool) -> List[Dict[str, Any]]:
    """Dựng lệnh một lần để manifest và lệnh thực thi không thể lệch nhau."""
    ids = list(instance_ids)
    commands: List[Dict[str, Any]] = []
    if generate_references:
        commands.append({
            "phase": "generate_references",
            "command": _module_command(
                "experiments.gen_equivaformulation_root_lp",
                "--data-root", data_root, "--out-dir", reference_root,
                "--instance-ids", *ids, "--timeout", timeout,
                "--output", run_dir / "reference_manifest.json"),
        })
    for contract in EVALUATION_CONTRACTS:
        key = _contract_key(contract)
        labels = run_dir / f"labels_{key}.json"
        commands.append({
            "phase": f"relabel_{key}",
            "contract": contract,
            "command": _module_command(
                "experiments.relabel_equivaformulation",
                "--data-root", data_root, "--reference-root", reference_root,
                "--contract", contract, "--instances", *ids,
                "--output", labels),
        })

        common = [
            "--data-root", data_root,
            "--reference-root", reference_root,
            "--relabeled-labels", labels,
            "--contract", contract,
            "--instances", *ids,
            "--budgets", budget,
            "--modes", "certificates",
            "--baselines", "refform", "strong",
        ]
        commands.append({
            "phase": f"evaluate_with_mapping_{key}",
            "contract": contract,
            "command": _module_command(
                "experiments.run_equivaformulation", *common,
                "--baseline-aligned",
                "--output", run_dir / f"with_mapping_{key}.json",
                "--report", run_dir / f"with_mapping_{key}.md"),
        })
        if contract == CONTRACT:
            commands.append({
                "phase": "evaluate_without_mapping_affine",
                "contract": contract,
                "command": _module_command(
                    "experiments.run_equivaformulation", *common,
                    "--no-provided-mapping",
                    "--output", run_dir / "without_mapping_affine.json",
                    "--report", run_dir / "without_mapping_affine.md"),
            })
    return commands


def _run_phase(phase: str, command: Sequence[str], log_path: Path) -> None:
    """Vừa hiện log trên màn hình, vừa lưu nguyên văn để sinh viên báo lỗi."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    print(f"\n=== {phase} ===", flush=True)
    print(shlex.join(command), flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(
            list(command), cwd=ROOT, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return_code = proc.wait()
    if return_code:
        raise PilotError(
            f"bước {phase} thất bại (exit {return_code}); xem {log_path}")


def validate_references(reference_root: Path,
                        instance_ids: Iterable[str]) -> Dict[str, Any]:
    found, missing = [], []
    for instance_id in instance_ids:
        lp_path = reference_root / instance_id / "model.lp"
        target = found if lp_path.is_file() else missing
        target.append({
            "instance_id": instance_id,
            "path": str(lp_path),
            "sha256": file_sha256(lp_path),
        })
    return {"found": found, "missing": missing,
            "complete": not missing}


def build_manual_review_queue(label_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Mỗi suffix lấy tối đa một ca True, False, None để người nghiên cứu đọc."""
    selected = []
    seen = set()
    order = {True: 0, False: 1, None: 2}
    entries = sorted(label_payload.get("entries", []), key=lambda e: (
        e.get("variation_suffix", ""),
        order.get(e.get("relabeled_label"), 3),
        e.get("record_id", "")))
    for entry in entries:
        key = (entry.get("variation_suffix"), entry.get("relabeled_label"))
        if key in seen:
            continue
        seen.add(key)
        selected.append({
            "record_id": entry.get("record_id"),
            "contract": entry.get("contract"),
            "source_instance_id": entry.get("source_instance_id"),
            "variation_suffix": entry.get("variation_suffix"),
            "relabeled_label": entry.get("relabeled_label"),
            "label_source": entry.get("label_source"),
            "source_artifacts": entry.get("source_artifacts", {}),
            "review_status": "pending",
            "review_note": "",
        })
    return selected


def summarize_evaluation(report: Dict[str, Any]) -> Dict[str, Any]:
    coverage = report.get("coverage") or {}
    first = (report.get("summaries") or [{}])[0]
    exact = first.get("exact_acceptance") or {}

    def rate(value: Any) -> Any:
        return value.get("value") if isinstance(value, dict) else value

    return {
        "pairs": coverage.get("total_pairs"),
        "label_coverage": coverage.get("label_coverage"),
        "verdict_coverage": coverage.get("verdict_coverage"),
        "fpr": coverage.get("labeled_fpr"),
        "recall": coverage.get("labeled_recall"),
        "unresolved": coverage.get("unresolved"),
        "unsupported": coverage.get("unsupported"),
        "unresolved_rate": rate(exact.get("unresolved_rate")),
        "paper_metrics_eligible": (report.get("config") or {}).get(
            "paper_metrics_eligible", False),
    }


def _summary_markdown(summary: Dict[str, Any]) -> str:
    def fmt(value: Any) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = [
        "# Kết quả pilot EquivaFormulation", "",
        f"- Trạng thái: **{summary['status']}**",
        f"- Số bài gốc: {summary['instance_count']}",
        f"- Contract chính: `{summary['primary_contract']}`",
        f"- Phân tích phụ: `{OBJECTIVE_VALUE}`, `{ARGMIN}`", "",
        "| Cấu hình | Số cặp | Label coverage | Verdict coverage | FPR | Recall | Unresolved | Unsupported |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for contract, configurations in summary["evaluations"].items():
        for name, row in configurations.items():
            lines.append(
                f"| {contract} / {name} | {row['pairs']} | "
                f"{fmt(row['label_coverage'])} | {fmt(row['verdict_coverage'])} | "
                f"{fmt(row['fpr'])} | {fmt(row['recall'])} | "
                f"{row['unresolved']} | {row['unsupported']} |")
    lines += [
        "", "## Cách hiểu", "",
        "- Đây là kiểm tra đường chạy, chưa phải kết quả cuối của paper.",
        "- Chỉ FPR/Recall trên cặp có nhãn xác minh mới có ý nghĩa.",
        "- `refform` và `strong` là baseline nội bộ; **không phải EquivaMap gốc**.",
        "- Phải duyệt `manual_review.json` trước khi chạy toàn bộ dữ liệu.", "",
    ]
    return "\n".join(lines)


def _issue_template(run_dir: Path) -> str:
    return "\n".join([
        "# Báo lỗi pilot", "",
        "- Người chạy:", "- Thời điểm:",
        f"- Run directory: `{run_dir}`", "- Phase bị lỗi:",
        "- Record/instance ID:", "- Lệnh đã chạy:",
        "- File log:", "- Hiện tượng quan sát được:",
        "- Không tự sửa nhãn, threshold hoặc output.", "",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="thư mục mới; chương trình từ chối ghi đè")
    parser.add_argument("--reference-root", type=Path, default=None,
                        help="reference có sẵn; bỏ qua bước chạy Gurobi")
    parser.add_argument("--pilot-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instances", nargs="*", default=None,
                        help="tùy chọn: khóa sẵn 12--20 instance IDs")
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--reference-timeout", type=float, default=120.0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    run_dir = args.run_dir.resolve()
    supplied_reference_root = (
        args.reference_root.resolve() if args.reference_root is not None else None)
    if run_dir.exists():
        parser.error(f"--run-dir đã tồn tại: {run_dir}")
    if not data_root.is_dir():
        parser.error(f"--data-root không tồn tại: {data_root}")
    if args.budget <= 0 or args.reference_timeout <= 0:
        parser.error("budget và timeout phải lớn hơn 0")

    require_code = supplied_reference_root is None
    profiles = discover_profiles(data_root, require_root_code=require_code)
    by_id = {p["instance_id"]: p for p in profiles}
    try:
        if args.instances:
            if not MIN_PILOT_SIZE <= len(args.instances) <= MAX_PILOT_SIZE:
                raise ValueError("--instances phải gồm 12--20 bài gốc")
            missing = [item for item in args.instances if item not in by_id]
            if missing:
                raise ValueError(f"instance không hợp lệ/thiếu dữ liệu: {missing}")
            selected = [dict(by_id[item], size_tier="fixed") for item in args.instances]
        else:
            selected = select_pilot_profiles(profiles, args.pilot_size, args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    run_dir.mkdir(parents=True)
    reference_root = supplied_reference_root or (run_dir / "references")
    instance_ids = [p["instance_id"] for p in selected]
    commands = build_pipeline_commands(
        data_root=data_root, reference_root=reference_root,
        run_dir=run_dir, instance_ids=instance_ids,
        budget=args.budget, timeout=args.reference_timeout,
        generate_references=supplied_reference_root is None)
    manifest_path = run_dir / "pilot_manifest.json"
    manifest: Dict[str, Any] = {
        "schema": "equivaformulation-pilot-1.0",
        "status": "planned",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "python": sys.version,
        "platform": platform.platform(),
        "primary_contract": CONTRACT,
        "contracts": list(EVALUATION_CONTRACTS),
        "seed": args.seed,
        "budget_seconds": args.budget,
        "data_root": str(data_root),
        "reference_root": str(reference_root),
        "selected_instances": selected,
        "commands": [dict(item, command=shlex.join(item["command"])) for item in commands],
        "equivamap_original": {
            "status": "not_run",
            "reason": "EquivaMap gốc dùng quasi-Karp; phải chạy và báo ở bảng riêng.",
        },
    }
    _write_json(manifest_path, manifest)
    (run_dir / "ISSUE_TEMPLATE.md").write_text(
        _issue_template(run_dir), encoding="utf-8")
    print(f"Đã chọn {len(instance_ids)} bài: {' '.join(instance_ids)}")
    print(f"Manifest: {manifest_path}")
    if args.plan_only:
        print("Plan-only: chưa chạy solver hay tạo kết quả.")
        return 0

    try:
        manifest["status"] = "running"
        _write_json(manifest_path, manifest)
        for item in commands:
            phase = item["phase"]
            if phase.startswith("relabel_"):
                check = validate_references(reference_root, instance_ids)
                manifest["reference_validation"] = check
                _write_json(manifest_path, manifest)
                if not check["complete"]:
                    missing = [row["instance_id"] for row in check["missing"]]
                    raise PilotError(f"thiếu reference model.lp cho: {missing}")
            _run_phase(phase, item["command"], run_dir / f"{phase}.log")

        label_payloads = {
            contract: json.loads(
                (run_dir / f"labels_{_contract_key(contract)}.json").read_text(
                    encoding="utf-8"))
            for contract in EVALUATION_CONTRACTS
        }
        review_queue = []
        for payload in label_payloads.values():
            review_queue.extend(build_manual_review_queue(payload))
        _write_json(run_dir / "manual_review.json", {
            "instruction": "Duyệt từng ca; không sửa relabeled_label trong file này.",
            "cases": review_queue,
        })
        evaluations = {}
        for contract in EVALUATION_CONTRACTS:
            key = _contract_key(contract)
            with_mapping = json.loads(
                (run_dir / f"with_mapping_{key}.json").read_text(encoding="utf-8"))
            configurations = {"with_mapping": summarize_evaluation(with_mapping)}
            if contract == CONTRACT:
                without_mapping = json.loads(
                    (run_dir / "without_mapping_affine.json").read_text(
                        encoding="utf-8"))
                configurations["without_mapping"] = summarize_evaluation(without_mapping)
            evaluations[contract] = configurations
        summary = {
            "schema": "equivaformulation-pilot-summary-1.0",
            "status": "awaiting_manual_review",
            "primary_contract": CONTRACT,
            "contracts": list(EVALUATION_CONTRACTS),
            "instance_count": len(instance_ids),
            "instance_ids": instance_ids,
            "label_summaries": {
                contract: payload.get("summary", {})
                for contract, payload in label_payloads.items()
            },
            "manual_review_cases": len(review_queue),
            "evaluations": evaluations,
            "note": ("Pilot chỉ kiểm tra pipeline. Không đưa số vào paper trước khi "
                     "duyệt manual_review.json và chạy benchmark đã đóng băng."),
        }
        _write_json(run_dir / "pilot_summary.json", summary)
        (run_dir / "pilot_summary.md").write_text(
            _summary_markdown(summary), encoding="utf-8")
        manifest["status"] = "awaiting_manual_review"
        manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(manifest_path, manifest)
        print(f"\nHoàn tất pilot. Đọc: {run_dir / 'pilot_summary.md'}")
        return 0
    except (PilotError, OSError, json.JSONDecodeError) as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["failed_utc"] = datetime.now(timezone.utc).isoformat()
        _write_json(manifest_path, manifest)
        print(f"PILOT FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
