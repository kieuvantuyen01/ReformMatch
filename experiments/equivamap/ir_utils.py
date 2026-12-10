"""Track C × EquivaMap kit — helpers dùng chung.

Module này không phụ thuộc Gurobi/LLM: chỉ đọc bundle cặp, chuẩn hoá IR, kiểm
một điểm có khả thi không, và tính objective. Nhờ vậy `verify_submission` có thể
kiểm lại witness bằng số học thuần, không cần tin solver của người chạy.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

INTEGER_TYPES = {"binary", "bin", "integer", "int"}


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pairs(path: Path) -> Dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload.get("records"), list):
        raise SystemExit(f"{path}: không có mảng 'records' (bundle Track C?)")
    return payload


def ir_hashes(record: Dict[str, Any]) -> Dict[str, str]:
    return {
        "reference_ir": sha256_json(record["reference_ir"]),
        "candidate_ir": sha256_json(record["candidate_ir"]),
    }


def var_type(spec: Dict[str, Any]) -> str:
    raw = str(spec.get("var_type") or "continuous").strip().lower()
    if raw in ("binary", "bin"):
        return "binary"
    if raw in ("integer", "int"):
        return "integer"
    return "continuous"


def bounds(spec: Dict[str, Any]) -> Tuple[float, Optional[float]]:
    """Trả (lb, ub) theo đúng quy ước của exporter (binary luôn là [0,1])."""
    kind = var_type(spec)
    if kind == "binary":
        return 0.0, 1.0
    lower = spec.get("lower_bound", 0.0)
    lower = 0.0 if lower is None else float(lower)
    upper = spec.get("upper_bound", None)
    if upper is None:
        return lower, None
    upper = float(upper)
    if not math.isfinite(upper):
        return lower, None
    return lower, upper


def constraints(ir: Dict[str, Any]) -> List[Dict[str, Any]]:
    """coeffs·x <sense> rhs, sense ∈ {'<=','>=','=='}."""
    rows = []
    for index, row in enumerate(ir.get("constraints") or []):
        rhs = -float(row.get("constant") or 0.0)
        rows.append(
            {
                "name": str(row.get("name") or f"c_{index}"),
                "coeffs": {str(k): float(v) for k, v in (row.get("coeffs") or {}).items()},
                "sense": str(row.get("sense") or "<=").strip(),
                "rhs": rhs,
            }
        )
    return rows


def objective(ir: Dict[str, Any]) -> Tuple[Dict[str, float], str, float]:
    coeffs = {str(k): float(v) for k, v in (ir.get("objective_coeffs") or {}).items()}
    sense = "maximize" if str(ir.get("objective_sense") or "minimize").lower().startswith("max") else "minimize"
    return coeffs, sense, float(ir.get("objective_constant") or 0.0)


def evaluate_objective(ir: Dict[str, Any], values: Dict[str, float]) -> float:
    coeffs, _sense, const = objective(ir)
    return sum(c * values.get(name, 0.0) for name, c in coeffs.items()) + const


def _row_scale(coeffs: Dict[str, float], rhs: float) -> float:
    scale = sum(abs(c) for c in coeffs.values())
    return max(scale, abs(rhs), 1e-12)


def check_point(
    ir: Dict[str, Any],
    values: Dict[str, float],
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Kiểm một điểm có nằm trong feasible set của IR không (thuần số học).

    Dùng cho `verify_submission`: verdict `equivalent` của EquivaMap chỉ hợp lệ
    nếu x̂ khả thi trong α — điều này kiểm được mà không cần chạy lại solver.
    """
    missing = [name for name in (ir.get("variables") or {}) if name not in values]
    worst = 0.0
    worst_where = ""
    for name, spec in (ir.get("variables") or {}).items():
        value = values.get(name)
        if value is None:
            continue
        lower, upper = bounds(spec)
        violation = max(lower - value, value - upper) if upper is not None else lower - value
        if violation > worst:
            worst, worst_where = violation, f"bound:{name}"
        if var_type(spec) in ("binary", "integer"):
            frac = abs(value - round(value))
            if frac > worst:
                worst, worst_where = frac, f"integrality:{name}"
    for row in constraints(ir):
        lhs = sum(c * values.get(name, 0.0) for name, c in row["coeffs"].items())
        scale = _row_scale(row["coeffs"], row["rhs"])
        if row["sense"] == "<=":
            violation = lhs - row["rhs"]
        elif row["sense"] == ">=":
            violation = row["rhs"] - lhs
        else:
            violation = abs(lhs - row["rhs"])
        violation = violation / scale
        if violation > worst:
            worst, worst_where = violation, f"constraint:{row['name']}"
    return {
        "feasible": worst <= tolerance and not missing,
        "worst_scaled_violation": worst,
        "worst_where": worst_where,
        "missing_variables": missing,
    }


def undeclared_variables(ir: Dict[str, Any]) -> List[str]:
    """Biến được tham chiếu (hệ số ≠ 0) nhưng không khai báo — dùng đúng logic exporter."""
    from experiments.export_for_external_methods import undeclared_variables as _impl

    return _impl(ir)


def name_maps(ir: Dict[str, Any]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(raw -> safe, safe -> raw) theo đúng exporter."""
    from experiments.export_for_external_methods import build_name_map

    forward = build_name_map(ir)
    return forward, {safe: raw for raw, safe in forward.items()}


def problem_info(ir: Dict[str, Any], question: str, names: Dict[str, str], role: str) -> Dict[str, Any]:
    from experiments.export_for_external_methods import build_problem_info

    return build_problem_info(ir, question, names, role)


def relpath(path: Path) -> str:
    """Đường dẫn tương đối tới repo (để run.json không chứa đường dẫn máy)."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def iter_records(payload: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    for record in payload["records"]:
        yield record
