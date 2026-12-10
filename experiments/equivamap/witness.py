"""Witness schema + phép kiểm độc lập cho verdict của EquivaMap.

Một verdict chỉ được coi là **đã chứng minh** nếu kèm witness:

    mapping f, nghiệm tối ưu x'* của α', x̂ = f(x'*), trạng thái giải α với pin,
    và objective hai phía.

Từ đó có hai phép kiểm *không phụ thuộc* vào việc người chạy có trung thực hay
không:

1. `check_point(α, x̂)` — số học thuần: x̂ có nằm trong feasible set của α không.
2. `c(x̂) == z*_α` — objective tại x̂ có bằng optimum của α không.

Nếu cả hai đúng thì verdict `equivalent` **hợp lệ theo đúng thuật toán EquivaMap**
(∃ nghiệm tối ưu của α' ánh sang một nghiệm tối ưu của α). Verdict
`not_equivalent` **không** có witness tương ứng: đó là "search thất bại", không
phải một chứng minh — `evidence_type` phản ánh điều này.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from experiments.equivamap import ir_utils

SCHEMA = "track-c-equivamap-witness-v1"

EVIDENCE_BY_VERDICT = {
    "equivalent": "quasi_karp_witness",
    "not_equivalent": "search_failure",
    "unresolved": "none",
    "invalid_input": "none",
}


def derive_verdict(witness: Dict[str, Any], tolerance: float = 1e-6) -> Dict[str, Any]:
    """Tính verdict từ dữ liệu thô. Dùng chung cho driver, scorer và verifier."""
    step1 = witness.get("step1") or {}
    ref = step1.get("reference") or {}
    cand = step1.get("candidate") or {}
    step3 = witness.get("step3") or {}
    mapping = witness.get("mapping") or {}

    def out(verdict: str, reason: str, strength: Optional[str] = None) -> Dict[str, Any]:
        return {
            "verdict": verdict,
            "reason": reason,
            "evidence_type": EVIDENCE_BY_VERDICT[verdict],
            "witness_strength": strength,
        }

    if witness.get("error_kind"):
        return out("invalid_input", str(witness["error_kind"]))
    if ref.get("status") != "OPTIMAL":
        return out("invalid_input", f"reference_{str(ref.get('status')).lower()}")
    if cand.get("status") != "OPTIMAL":
        return out("unresolved", f"candidate_{str(cand.get('status')).lower()}")
    if not mapping:
        return out("unresolved", "no_mapping")

    complete = bool((witness.get("mapping_meta") or {}).get("complete"))
    strength = "full" if complete else "partial"

    if step3.get("status") != "OPTIMAL":
        return out("not_equivalent", f"pinned_{str(step3.get('status')).lower()}")
    obj_ref = ref.get("objective")
    obj_pinned = step3.get("objective")
    if obj_ref is None or obj_pinned is None:
        return out("unresolved", "missing_objective")
    if abs(float(obj_pinned) - float(obj_ref)) <= tolerance * max(1.0, abs(float(obj_ref))):
        return out("equivalent", "objective_match_at_mapped_optimum", strength)
    return out("not_equivalent", "objective_mismatch")


def verify_witness(
    witness: Dict[str, Any],
    reference_ir: Dict[str, Any],
    candidate_ir: Dict[str, Any],
    *,
    tolerance: float = 1e-6,
    reference_objective: Optional[float] = None,
) -> Dict[str, Any]:
    """Kiểm lại một witness bằng số học (không cần chạy solver của họ)."""
    mapping = witness.get("mapping") or {}
    cand_solution = (witness.get("step1") or {}).get("candidate", {}).get("variable_values") or {}
    ref_step = (witness.get("step1") or {}).get("reference") or {}
    z_ref = reference_objective if reference_objective is not None else ref_step.get("objective")

    problems: List[str] = []
    if not mapping:
        problems.append("không có mapping")
    if not cand_solution:
        problems.append("không có nghiệm candidate")
    x_hat: Dict[str, float] = {}
    for ref_var, terms in mapping.items():
        if ref_var not in (reference_ir.get("variables") or {}):
            problems.append(f"mapping tới biến reference lạ: {ref_var}")
            continue
        total = 0.0
        for term in terms:
            var = term["variable"]
            if var not in cand_solution:
                problems.append(f"{ref_var}: thiếu giá trị {var}")
                total = None  # type: ignore[assignment]
                break
            total += float(term["coefficient"]) * float(cand_solution[var])
        if total is not None:
            x_hat[ref_var] = float(total)

    check = ir_utils.check_point(reference_ir, x_hat, tolerance) if x_hat else {
        "feasible": False,
        "worst_scaled_violation": None,
        "worst_where": "",
        "missing_variables": [],
    }
    obj_at_hat = ir_utils.evaluate_objective(reference_ir, x_hat) if x_hat else None
    obj_match = None
    if obj_at_hat is not None and z_ref is not None:
        obj_match = abs(obj_at_hat - float(z_ref)) <= tolerance * max(1.0, abs(float(z_ref)))

    derived = derive_verdict(witness, tolerance)
    claimed = str(witness.get("verdict") or "")
    return {
        "pair_id": witness.get("pair_id"),
        "attempt": witness.get("attempt"),
        "claimed_verdict": claimed,
        "derived_verdict": derived["verdict"],
        "derived_reason": derived["reason"],
        "verdict_matches": claimed == derived["verdict"],
        "witness_proves_equivalence": bool(check["feasible"] and obj_match),
        "x_hat": x_hat,
        "feasibility": check,
        "objective_at_x_hat": obj_at_hat,
        "reference_objective": z_ref,
        "objective_matches": obj_match,
        "problems": problems,
    }


def aggregate(records: Iterable[Dict[str, Any]], mode: str = "or") -> Dict[str, Dict[str, Any]]:
    """Gộp K attempt thành một verdict/cặp.

    `or` = đúng như paper: nếu **một** attempt cho `equivalent` thì cặp là
    `equivalent`. `single` = chỉ dùng attempt 0 (dùng khi K=1).
    """
    by_pair: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        by_pair.setdefault(str(record["pair_id"]), []).append(record)
    out: Dict[str, Dict[str, Any]] = {}
    order = {"equivalent": 0, "not_equivalent": 1, "unresolved": 2, "invalid_input": 3}
    for pair_id, rows in by_pair.items():
        rows = sorted(rows, key=lambda row: int(row.get("attempt") or 0))
        pick = rows[0]
        if mode == "or":
            for row in rows:
                if row.get("verdict") == "equivalent":
                    pick = row
                    break
            else:
                pick = min(rows, key=lambda row: order.get(row.get("verdict"), 9))
        out[pair_id] = {
            "verdict": pick.get("verdict"),
            "reason": pick.get("reason"),
            "attempt": pick.get("attempt"),
            "attempt_verdicts": [row.get("verdict") for row in rows],
            "attempt_count": len(rows),
            "agreement": len({row.get("verdict") for row in rows}) == 1,
            "witness_strength": pick.get("witness_strength"),
        }
    return out


def write_jsonl(path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count
