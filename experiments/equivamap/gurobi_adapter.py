"""Gurobi adapter cho Track C × EquivaMap.

Vì sao cần adapter riêng thay vì dùng `src/utils/solver_wrapper.py`: EquivaMap
giải bằng Gurobi (bản gốc dùng `gurobipy` trong `optimus-code.py`), và ta cần
ba thứ mà wrapper chung không có:

1. **Pin** giá trị của biến reference rồi giải lại (bước 3 của EquivaMap);
2. **Tham số tất định**: Gurobi mặc định `MIPGap=1e-4` và nhiều luồng, nên hai
   lần giải có thể trả nghiệm tối ưu khác nhau / objective lệch > 1e-6 — đủ để
   một cặp "bằng nhau" bị báo là khác. Ta khoá `Threads=1`, `Seed`, `MIPGap=0`.
3. **Đối kháng** (Definition 3.5): tìm nghiệm tối ưu của α' mà ảnh của nó vi phạm
   α nhiều nhất, trên *mặt tối ưu* của α'.

Quy ước constraint: `coeffs·x <sense> rhs` với sense ∈ {'<=','>=','=='}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from experiments.equivamap import ir_utils

_STATUS_NAMES = (
    "OPTIMAL",
    "INFEASIBLE",
    "INF_OR_UNBD",
    "UNBOUNDED",
    "TIME_LIMIT",
    "SUBOPTIMAL",
    "INTERRUPTED",
    "NODE_LIMIT",
    "SOLUTION_LIMIT",
    "ITERATION_LIMIT",
)


def _status_name(code: int) -> str:
    """Gurobi trả status dạng int (2 = OPTIMAL). Quy về tên ổn định để ghi witness."""
    try:
        from gurobipy import GRB
    except ImportError:  # pragma: no cover
        return f"STATUS_{code}"
    mapping = {getattr(GRB.Status, name): name for name in _STATUS_NAMES if hasattr(GRB.Status, name)}
    return mapping.get(int(code), f"STATUS_{code}")

DEFAULT_PARAMS = {
    "OutputFlag": 0,
    "Threads": 1,
    "MIPGap": 0.0,
    "MIPGapAbs": 0.0,
    "FeasibilityTol": 1e-9,
    "IntFeasTol": 1e-9,
    "Seed": 0,
    "DualReductions": 0,
}


class GurobiUnavailable(RuntimeError):
    pass


_ENV = None
_ENV_LOCK = __import__("threading").Lock()


def shutdown() -> None:
    """Dọn Env dùng chung (tránh cảnh báo 'environment still referenced' lúc thoát)."""
    global _ENV
    if _ENV is not None:
        try:
            _ENV.dispose()
        except Exception:  # noqa: BLE001
            pass
        _ENV = None


def _dispose(env) -> None:
    try:
        env.dispose()
    except Exception:  # noqa: BLE001 - chỉ là dọn dẹp lúc thoát
        pass


def _env():
    """Một Env dùng chung cho mọi thread, OutputFlag=0 (che cả banner license)."""
    global _ENV
    if _ENV is None:
        with _ENV_LOCK:
            if _ENV is None:
                gp, _ = _gp()
                env = gp.Env(empty=True)
                env.setParam("OutputFlag", 0)
                env.start()
                _ENV = env
                import atexit

                atexit.register(lambda: _dispose(env))
    return _ENV


def _gp():
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:  # pragma: no cover - phụ thuộc máy người chạy
        raise GurobiUnavailable(
            "Không import được gurobipy. Cài `pip install gurobipy` và kích hoạt license "
            "(xem docs/EXTERNAL_RUNBOOK_EQUIVAMAP.md §2)."
        ) from exc
    return gp, GRB


def available() -> bool:
    try:
        _gp()
        return True
    except GurobiUnavailable:
        return False


def version() -> Optional[List[int]]:
    try:
        gp, _ = _gp()
        return list(gp.gurobi.version())
    except Exception:  # pragma: no cover
        return None


@dataclass
class SolveResult:
    status: str
    objective: Optional[float]
    values: Dict[str, float]
    runtime_s: float
    mip_gap: Optional[float] = None
    message: str = ""
    pin_mode: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "objective": self.objective,
            "runtime_s": round(self.runtime_s, 4),
            "mip_gap": self.mip_gap,
            "message": self.message,
            "pin_mode": self.pin_mode,
            "variable_values": self.values,
        }


def _add_var(model, name: str, spec: Dict[str, Any], GRB):
    kind = ir_utils.var_type(spec)
    lower, upper = ir_utils.bounds(spec)
    kwargs: Dict[str, Any] = {"name": name}
    if kind == "binary":
        kwargs["vtype"] = GRB.BINARY
        kwargs["lb"], kwargs["ub"] = 0.0, 1.0
    else:
        kwargs["vtype"] = GRB.INTEGER if kind == "integer" else GRB.CONTINUOUS
        kwargs["lb"] = lower
        if upper is not None:
            kwargs["ub"] = upper
    return model.addVar(**kwargs)


def _expr(coeffs: Dict[str, float], vars_: Dict[str, Any], gp):
    expr = gp.LinExpr()
    for name, coeff in coeffs.items():
        expr += coeff * vars_[name]
    return expr


def build_model(ir: Dict[str, Any], *, objective_override=None, extra_rows=None):
    """Dựng model Gurobi từ IR. `objective_override` cho phép thay objective (đối kháng)."""
    gp, GRB = _gp()
    model = gp.Model("trackc", env=_env())
    vars_ = {name: _add_var(model, name, spec, GRB) for name, spec in (ir.get("variables") or {}).items()}
    model.update()
    for row in ir_utils.constraints(ir):
        expr = _expr(row["coeffs"], vars_, gp)
        if row["sense"] == "<=":
            model.addConstr(expr <= row["rhs"], name=row["name"])
        elif row["sense"] == ">=":
            model.addConstr(expr >= row["rhs"], name=row["name"])
        else:
            model.addConstr(expr == row["rhs"], name=row["name"])
    for row in extra_rows or []:
        expr = _expr(row["coeffs"], vars_, gp)
        sense = row["sense"]
        if sense == "<=":
            model.addConstr(expr <= row["rhs"], name=row.get("name", "extra"))
        elif sense == ">=":
            model.addConstr(expr >= row["rhs"], name=row.get("name", "extra"))
        else:
            model.addConstr(expr == row["rhs"], name=row.get("name", "extra"))
    if objective_override is not None:
        model.setObjective(objective_override(vars_, gp), GRB.MINIMIZE)
    else:
        coeffs, sense, const = ir_utils.objective(ir)
        model.setObjective(_expr(coeffs, vars_, gp), GRB.MAXIMIZE if sense == "maximize" else GRB.MINIMIZE)
    model.update()
    return model, vars_


def _finish(model, vars_, GRB, started, pin_mode=None, message="") -> SolveResult:
    status = _status_name(model.Status)
    values: Dict[str, float] = {}
    objective = None
    gap = None
    if status in ("OPTIMAL", "SUBOPTIMAL", "TIME_LIMIT") and model.SolCount > 0:
        values = {name: float(var.X) for name, var in vars_.items()}
        objective = float(model.ObjVal)
        try:
            gap = float(model.MIPGap)
        except Exception:
            gap = None
    return SolveResult(
        status=status,
        objective=objective,
        values=values,
        runtime_s=model.Runtime,
        mip_gap=gap,
        message=message or (model.status == GRB.INFEASIBLE and "infeasible" or ""),
        pin_mode=pin_mode,
        extra={"num_vars": model.NumVars, "num_constrs": model.NumConstrs},
    )


def solve_ir(
    ir: Dict[str, Any],
    *,
    time_limit: float = 30.0,
    seed: int = 0,
    pins: Optional[Dict[str, float]] = None,
) -> SolveResult:
    """Giải IR (tuỳ chọn pin giá trị một số biến) bằng Gurobi."""
    gp, GRB = _gp()
    model, vars_ = build_model(ir)
    for key, value in (DEFAULT_PARAMS or {}).items():
        if key == "Seed":
            value = seed
        model.setParam(key, value)
    model.setParam("TimeLimit", max(0.1, float(time_limit)))
    if pins:
        for name, value in pins.items():
            if name not in vars_:
                raise KeyError(f"pin vào biến không tồn tại trong reference: {name}")
            model.addConstr(vars_[name] == value, name=f"pin_{name}")
    model.update()
    model.optimize()
    return _finish(model, vars_, GRB, started=0.0, pin_mode="exact" if pins else None)


def pin_values(
    mapping: Dict[str, List[Dict[str, Any]]],
    candidate_solution: Dict[str, float],
    reference_ir: Dict[str, Any],
) -> Tuple[Dict[str, float], List[str]]:
    """Tính x̂ = f(x'*) và làm tròn theo kiểu biến của reference.

    Làm tròn là bắt buộc: nếu pin `x == 0.9999999997` vào biến binary, model có
    thể vô nghiệm *giả* và EquivaMap sẽ báo `not_equivalent` oan.
    """
    pins: Dict[str, float] = {}
    problems: List[str] = []
    specs = reference_ir.get("variables") or {}
    for ref_var, terms in mapping.items():
        if ref_var not in specs:
            problems.append(f"mapping tới biến reference lạ: {ref_var}")
            continue
        total = 0.0
        ok = True
        for term in terms:
            var = term["variable"]
            if var not in candidate_solution:
                problems.append(f"{ref_var}: candidate solution thiếu biến {var}")
                ok = False
                break
            total += float(term["coefficient"]) * float(candidate_solution[var])
        if not ok:
            continue
        if ir_utils.var_type(specs[ref_var]) in ("binary", "integer"):
            total = float(round(total))
        else:
            total = round(total, 9)
        pins[ref_var] = total
    return pins, problems


def solve_with_pins(
    reference_ir: Dict[str, Any],
    pins: Dict[str, float],
    *,
    time_limit: float = 30.0,
    seed: int = 0,
    band: float = 1e-6,
) -> SolveResult:
    """Pin = giải lại α với x_ref cố định; vô nghiệm thì thử band ±1e-6 (ghi lại)."""
    result = solve_ir(reference_ir, time_limit=time_limit, seed=seed, pins=pins)
    if result.status == "INFEASIBLE" and pins:
        gp, GRB = _gp()
        model, vars_ = build_model(reference_ir)
        for key, value in DEFAULT_PARAMS.items():
            model.setParam(key, seed if key == "Seed" else value)
        model.setParam("TimeLimit", max(0.1, float(time_limit)))
        for name, value in pins.items():
            spec = reference_ir["variables"][name]
            if ir_utils.var_type(spec) in ("binary", "integer"):
                model.addConstr(vars_[name] == float(round(value)), name=f"pin_{name}")
            else:
                model.addConstr(vars_[name] >= value - band, name=f"pin_lo_{name}")
                model.addConstr(vars_[name] <= value + band, name=f"pin_hi_{name}")
        model.update()
        model.optimize()
        band_result = _finish(model, vars_, GRB, started=0.0, pin_mode="band", message="pin-banded")
        if band_result.status == "OPTIMAL":
            return band_result
    return result


def adversarial_check(
    reference_ir: Dict[str, Any],
    candidate_ir: Dict[str, Any],
    mapping: Dict[str, List[Dict[str, Any]]],
    candidate_optimum: float,
    *,
    time_limit: float = 30.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Def 3.5 yêu cầu **mọi** nghiệm tối ưu của α' ánh sang nghiệm tối ưu của α.

    Code phát hành chỉ kiểm nghiệm solver trả về. Hàm này tìm nghiệm tối ưu
    *xấu nhất*: giữ mặt tối ưu của α' (c'·x' = z'*), cực tiểu hoá biên độ vi phạm
    lớn nhất của x̂ = f(x') trong α. Trả `worst_violation` (đã chuẩn hoá theo
    từng ràng buộc) — nếu > tolerance thì "equivalent" của EquivaMap không đúng
    Definition 3.5 (dù đúng code phát hành).
    """
    gp, GRB = _gp()
    model, vars_ = build_model(candidate_ir)
    for key, value in DEFAULT_PARAMS.items():
        model.setParam(key, seed if key == "Seed" else value)
    model.setParam("TimeLimit", max(0.1, float(time_limit)))

    cand_coeffs, cand_sense, cand_const = ir_utils.objective(candidate_ir)
    face = _expr(cand_coeffs, vars_, gp)
    model.addConstr(face == float(candidate_optimum), name="optimal_face")

    worst = model.addVar(lb=0.0, name="worst_violation")
    model.update()

    # x̂_j = Σ_i coef_{j,i} x'_i  (mapping: reference var -> terms over candidate vars)
    def hat(ref_var: str):
        expr = gp.LinExpr()
        for term in mapping.get(ref_var, []):
            expr += float(term["coefficient"]) * vars_[term["variable"]]
        return expr

    for row in ir_utils.constraints(reference_ir):
        expr = gp.LinExpr()
        for ref_var, coeff in row["coeffs"].items():
            if ref_var in mapping:
                for term in mapping[ref_var]:
                    expr += coeff * float(term["coefficient"]) * vars_[term["variable"]]
        rhs = row["rhs"]
        scale = max(sum(abs(c) for c in row["coeffs"].values()), abs(rhs), 1e-12)
        if row["sense"] == "<=":
            model.addConstr(expr - rhs <= worst * scale, name=f"adv_{row['name']}")
        elif row["sense"] == ">=":
            model.addConstr(rhs - expr <= worst * scale, name=f"adv_{row['name']}")
        else:
            model.addConstr(expr - rhs <= worst * scale, name=f"adv_{row['name']}_p")
            model.addConstr(rhs - expr <= worst * scale, name=f"adv_{row['name']}_m")

    for ref_var, spec in (reference_ir.get("variables") or {}).items():
        if ref_var not in mapping:
            continue
        lower, upper = ir_utils.bounds(spec)
        expr = hat(ref_var)
        scale = max(abs(lower), abs(upper) if upper is not None else 1.0, 1e-12)
        if lower:
            model.addConstr(lower - expr <= worst * scale, name=f"adv_lb_{ref_var}")
        if upper is not None:
            model.addConstr(expr - upper <= worst * scale, name=f"adv_ub_{ref_var}")

    model.setObjective(worst, GRB.MINIMIZE)
    model.update()
    model.optimize()
    status = _status_name(model.Status)
    if status != "OPTIMAL":
        return {"checked": True, "status": status, "worst_violation": None, "def35_ok": None}
    value = float(worst.X)
    return {
        "checked": True,
        "status": status,
        "worst_violation": value,
        "def35_ok": bool(value <= 1e-6),
    }
