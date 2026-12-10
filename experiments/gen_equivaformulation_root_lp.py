"""Sinh ``model.lp`` cho bản gốc O của EquivaFormulation (Phase 1).

Vì sao cần: ``<id>/optimus-code.py`` gốc chỉ ghi ``<id>/solution.json`` mà
KHÔNG gọi ``model.write``. Ta cần ``model.lp`` để dựng reference O cho
EquiCEval. Script này chạy code gốc **trên bản copy** trong ``output/root_lp``,
chèn ``model.write("<id>/model.lp")`` ngay sau ``model.optimize()``, và tuyệt
đối không ghi vào ``external/EquivaFormulation``.

Cách chạy (pilot):

    PYTHONPATH=. .venv/bin/python -m experiments.gen_equivaformulation_root_lp \
        --instance-ids 231 210 1 \
        --output output/root_lp/root_lp_$(date +%s).json

Full (bỏ ``--instance-ids``):

    PYTHONPATH=. .venv/bin/python -m experiments.gen_equivaformulation_root_lp \
        --out-dir output/root_lp_run_$(date +%s) \
        --output output/root_lp/root_lp_$(date +%s).json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DATA_ROOT = Path("external/EquivaFormulation/sample-data-easy")
DEFAULT_OUT_DIR = Path("output/root_lp")
PRESERVED_TOP_LEVEL = ("optimus-code.py", "parameters.json", "problem_info.json")

_OPTIMIZE_RE = re.compile(r"^(?P<indent>[ \t]*)model\.optimize\(\s*\)\s*$", re.MULTILINE)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _instrument(code: str, instance_id: str) -> str:
    """Chèn ``model.write`` ngay sau lời gọi ``model.optimize()`` cuối cùng."""
    matches = list(_OPTIMIZE_RE.finditer(code))
    if not matches:
        raise ValueError("không tìm thấy lời gọi model.optimize()")
    last = matches[-1]
    indent = last.group("indent")
    write_line = f'{indent}model.write("{instance_id}/model.lp")'
    return code[: last.end()] + "\n" + write_line + code[last.end():]


def prepare_workdir(src_dir: Path, work_root: Path, instance_id: str) -> Path:
    """Copy gốc (chỉ file top-level) sang ``work_root/<id>`` để chạy an toàn."""
    dst_dir = work_root / instance_id
    if dst_dir.exists():
        raise FileExistsError(
            f"output instance đã tồn tại, chọn --out-dir mới: {dst_dir}")
    dst_dir.mkdir(parents=True)
    for name in PRESERVED_TOP_LEVEL:
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, dst_dir / name)
    code_src = src_dir / "optimus-code.py"
    code = code_src.read_text(encoding="utf-8", errors="replace")
    (dst_dir / "optimus-code.py").write_text(_instrument(code, instance_id),
                                             encoding="utf-8")
    return dst_dir


def run_instance(instance_id: str, data_root: Path, out_dir: Path,
                 timeout: float) -> Dict[str, Any]:
    src_dir = data_root / instance_id
    record: Dict[str, Any] = {
        "instance_id": instance_id,
        "source_dir": str(src_dir),
        "status": None,
        "reason": None,
        "model_lp": None,
        "solution_json": None,
        "stdout_tail": None,
        "stderr_tail": None,
        "elapsed_s": None,
    }
    src_code = src_dir / "optimus-code.py"
    if not src_code.exists():
        record.update(status="missing_code", reason="optimus-code.py không tồn tại")
        return record

    record["source_artifacts"] = {
        name: {
            "path": str(src_dir / name),
            "sha256": sha256(src_dir / name) if (src_dir / name).is_file() else None,
        }
        for name in PRESERVED_TOP_LEVEL
    }

    original_solution = src_dir / "solution.json"
    before_hash = sha256(original_solution) if original_solution.exists() else None

    try:
        dst_dir = prepare_workdir(src_dir, out_dir, instance_id)
    except FileExistsError as exc:
        record.update(status="output_exists", reason=str(exc))
        return record
    lp_path = dst_dir / "model.lp"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path.cwd()), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    started = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, f"{instance_id}/optimus-code.py"],
            cwd=out_dir, env=env, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        record.update(status="timeout", reason=f"quá {timeout}s",
                      elapsed_s=round(time.time() - started, 3),
                      stdout_tail=(exc.stdout or "")[-2000:],
                      stderr_tail=(exc.stderr or "")[-2000:])
        return record
    record["elapsed_s"] = round(time.time() - started, 3)
    record["stdout_tail"] = proc.stdout[-2000:]
    record["stderr_tail"] = proc.stderr[-2000:]

    if proc.returncode != 0:
        stderr = proc.stderr or ""
        if "Unable to retrieve attribute 'x'" in stderr and lp_path.exists():
            record.update(status="no_solution",
                          reason="model.lp đã ghi nhưng code gốc không trích được nghiệm "
                                 "(infeasible/unbounded)")
        else:
            record.update(status="error", reason=f"exit code {proc.returncode}")
    elif not lp_path.exists():
        record.update(status="no_model_lp", reason="chạy xong nhưng không có model.lp")
    else:
        record.update(status="ok")
    if lp_path.exists():
        record["model_lp"] = str(lp_path)
        record["model_lp_sha256"] = sha256(lp_path)

    copied_solution = dst_dir / "solution.json"
    record["solution_json"] = str(copied_solution) if copied_solution.exists() else None

    after_hash = sha256(original_solution) if original_solution.exists() else None
    if before_hash != after_hash:
        record.update(status="dataset_modified",
                      reason="solution.json gốc bị thay đổi (hash khác)")
    record["source_solution_sha256"] = before_hash
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--instance-ids", nargs="*", default=None,
                        help="danh sách instance; bỏ trống = toàn bộ")
    parser.add_argument("--output", type=Path, default=None,
                        help="file JSON tổng kết (không được tồn tại)")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    if args.output is None:
        args.output = args.out_dir / f"root_lp_{int(time.time())}.json"
    if args.output.exists():
        parser.error(f"--output đã tồn tại: {args.output}")
    if not args.data_root.is_dir():
        parser.error(f"data root không tồn tại: {args.data_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.instance_ids:
        instance_ids = list(args.instance_ids)
    else:
        instance_ids = sorted(p.name for p in args.data_root.iterdir()
                              if p.is_dir() and (p / "optimus-code.py").exists())

    records: List[Dict[str, Any]] = []
    for i, instance_id in enumerate(instance_ids, 1):
        record = run_instance(instance_id, args.data_root, args.out_dir, args.timeout)
        records.append(record)
        print(f"[{i}/{len(instance_ids)}] {instance_id}: {record['status']}"
              + (f" ({record['reason']})" if record["reason"] else ""),
              flush=True)

    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump({
            "data_root": str(args.data_root),
            "out_dir": str(args.out_dir),
            "instance_ids": instance_ids,
            "records": records,
            "summary": {
                "total": len(records),
                "ok": sum(1 for r in records if r["status"] == "ok"),
                # ``no_solution`` vẫn có thể đã ghi model.lp; downstream sẽ tự
                # kiểm tra infeasible/unbounded. Pilot cần phân biệt ca này với
                # lỗi không tạo được reference.
                "usable_model_lp": sum(
                    1 for r in records if r.get("model_lp") is not None),
                "missing_model_lp": sum(
                    1 for r in records if r.get("model_lp") is None),
                "failed": sum(1 for r in records if r["status"] != "ok"),
                "by_status": {
                    status: sum(1 for r in records if r["status"] == status)
                    for status in sorted({r["status"] for r in records})
                },
            },
        }, handle, indent=2, ensure_ascii=False)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
