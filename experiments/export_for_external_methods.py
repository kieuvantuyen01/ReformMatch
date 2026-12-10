#!/usr/bin/env python3
"""Xuất Track C sang cây thư mục kiểu EquivaFormulation cho phương pháp ngoài.

Vì sao cần: EquivaMap (``Evaluation/mapping_finder_.py`` + ``step1..step4``) và
SOVER (``code/Variablemapping_extraction.py`` + ``code/Sover_solver_final.py``)
đều đọc cùng một định dạng:

    <BASE_DIR>/<problem_id>/problem_info.json
    <BASE_DIR>/<problem_id>/optimus-code.py
    <BASE_DIR>/<problem_id>/<problem_id>_c/problem_info.json     # biến thể
    <BASE_DIR>/<problem_id>/<problem_id>_c/optimus-code.py

Script này biến mỗi cặp (reference IR, candidate IR) của Track C thành đúng cây
đó, để hai nhóm dùng **cùng một bản export** thay vì mỗi người tự viết converter
(kết quả mới so sánh được).

Quy ước file được sinh trong mỗi ``<record_id>/``:

    problem_info.json      mô tả tham số hoá + biến + ràng buộc + objective
    optimus-code.py        script gurobipy chạy được, ghi solution.json
    model.lp               bản LP text (cho công cụ không dùng gurobipy)
    <record_id>_c/         candidate (hậu tố ``_c`` theo yêu cầu của EquivaMap/SOVER)
    record.json            metadata truy vết + cảnh báo export

``solution.json`` được ghi với quy ước của EquivaFormulation
(``{"variables": {...}, "objective": <float>}``). Bản reference ghi
``<record_id>/solution.json``; bản candidate ghi ``<record_id>/solution_c.json``
(đúng chỗ ``step4_compare.py`` tìm), để chạy được mà không phải sửa script gốc.

Chạy::

    PYTHONPATH=. python experiments/export_for_external_methods.py \
        --pairs data/track_c/human_labeled_reparse.json \
        --out exports/equivaformulation_style

    # chỉ 5 cặp để soi format
    PYTHONPATH=. python experiments/export_for_external_methods.py \
        --pairs data/track_c/human_labeled_reparse.json \
        --out exports/sample5 --limit 5 --check

Giới hạn đã biết (xem ``PROTOCOL.md`` §export):

* Candidate IR có ràng buộc tham chiếu biến **không khai báo** (62 cặp sau khi
  đọc lại IR) vẫn được xuất trung thực, kèm ``export_warnings``; script gurobipy
  sẽ lỗi khi chạy. Phương pháp ngoài phải ghi ``invalid_input`` cho các cặp này
  và **không** được loại chúng khỏi mẫu số coverage.
* Không sinh ``parameters.json``: Track C đã có số cụ thể, không phải bài tham số hoá.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:  # chỉ để tự kiểm model.lp; không bắt buộc khi chỉ xuất file
    import highspy  # type: ignore
except Exception:  # pragma: no cover
    highspy = None

REPO_ROOT = Path(__file__).resolve().parents[1]
VAR_TYPE_MAP = {
    "continuous": "continuous",
    "integer": "integer",
    "int": "integer",
    "binary": "binary",
    "bin": "binary",
}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.]")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def num(value: Any) -> str:
    """Số gọn cho LP/code: 3.0 -> '3', 0.5 -> '0.5'."""
    number = float(value)
    if number == int(number):
        return str(int(number))
    return repr(number)


def sanitize(name: str, used: Dict[str, str]) -> str:
    """LP/gurobipy cần tên hợp lệ; giữ bảng ánh xạ để truy vết."""
    if name in used:
        return used[name]
    safe = _SAFE_NAME.sub("_", name)
    if not safe or safe[0].isdigit():
        safe = f"v_{safe}"
    while safe in used.values():
        safe = f"{safe}_x"
    used[name] = safe
    return safe


def linear_expr(
    coeffs: Dict[str, float], names: Dict[str, str], *, python: bool = False
) -> str:
    """'204 x11 + 308 x12 - 52 x21' (LP) hoặc '204 * x11 + ...' (Python)."""
    tokens: List[Tuple[bool, str, str]] = []
    for raw_name, coeff in coeffs.items():
        value = float(coeff)
        if value == 0.0:
            continue
        name = names.get(raw_name, raw_name)
        magnitude = "" if abs(value) == 1.0 else num(abs(value))
        tokens.append((value < 0, magnitude, name))
    if not tokens:
        return "0"
    sep = " * " if python else " "
    parts: List[str] = []
    for index, (negative, magnitude, name) in enumerate(tokens):
        body = f"{magnitude}{sep}{name}" if magnitude else name
        if index == 0:
            parts.append(("-" if negative else "") + body)
        else:
            parts.append((" - " if negative else " + ") + body)
    return "".join(parts)


def constraint_rows(ir: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, float], float, str]]:
    """CanonicalIR: coeffs·x + constant <sense> 0  ->  (name, coeffs, rhs, sense)."""
    for index, row in enumerate(ir.get("constraints", [])):
        coeffs = {str(k): float(v) for k, v in (row.get("coeffs") or {}).items()}
        constant = float(row.get("constant") or 0.0)
        sense = str(row.get("sense") or "<=")
        yield str(row.get("name") or f"c_{index}"), coeffs, -constant, sense
    # Consumers such as SOVER only parse explicit constraint code; bounds in
    # variable metadata would otherwise disappear during conversion.
    for name, spec in (ir.get("variables") or {}).items():
        binary = str(spec.get("var_type", "continuous")).lower() in {"binary", "bin"}
        lower, upper = spec.get("lower_bound", 0), spec.get("upper_bound")
        lower = max(float(lower), 0) if binary else float(lower)
        upper = min(float(upper), 1) if binary and upper is not None else (1 if binary else upper)
        if isfinite(lower):
            yield f"_domain_lb_{name}", {name: 1}, lower, ">="
        if upper is not None and isfinite(float(upper)):
            yield f"_domain_ub_{name}", {name: 1}, float(upper), "<="


def undeclared_variables(ir: Dict[str, Any]) -> List[str]:
    declared = set(ir.get("variables") or {})
    found: List[str] = []
    seen = set()
    for _, coeffs, _, _ in constraint_rows(ir):
        for name, coeff in coeffs.items():
            if float(coeff) == 0.0:
                continue
            if name not in declared and name not in seen:
                seen.add(name)
                found.append(name)
    for name, coeff in (ir.get("objective_coeffs") or {}).items():
        if float(coeff) == 0.0:
            continue
        if name not in declared and name not in seen:
            seen.add(name)
            found.append(name)
    return found


def build_name_map(ir: Dict[str, Any]) -> Dict[str, str]:
    """Ánh xạ tên gốc -> tên an toàn, gồm cả biến chưa khai báo."""
    names: Dict[str, str] = {}
    for raw_name in (ir.get("variables") or {}):
        sanitize(str(raw_name), names)
    for name in undeclared_variables(ir):
        sanitize(name, names)
    return names


# --------------------------------------------------------------------------- #
# Emitters
# --------------------------------------------------------------------------- #
def build_problem_info(
    ir: Dict[str, Any],
    question: str,
    names: Dict[str, str],
    role: str,
) -> Dict[str, Any]:
    variables: Dict[str, Any] = {}
    for raw_name, spec in (ir.get("variables") or {}).items():
        var_type = VAR_TYPE_MAP.get(
            str(spec.get("var_type") or "continuous").lower(), "continuous"
        )
        description = str(spec.get("provenance") or "").strip()
        if not description:
            role_hint = str(spec.get("semantic_role") or "").strip()
            description = f"Variable {raw_name}" + (f" ({role_hint})" if role_hint else "")
        variables[names.get(raw_name, raw_name)] = {
            "description": description,
            "type": var_type,
            "shape": [],
        }

    constraints: List[Dict[str, Any]] = []
    for name, coeffs, rhs, sense in constraint_rows(ir):
        lhs_lp = linear_expr(coeffs, names)
        lhs_py = linear_expr(coeffs, names, python=True)
        constraints.append(
            {
                "description": f"Constraint {name} of the {role} formulation",
                "formulation": f"{lhs_lp} {sense} {num(rhs)}",
                "code": {"gurobipy": f"model.addConstr({lhs_py} {sense} {num(rhs)})"},
            }
        )

    sense_word = "Max" if str(ir.get("objective_sense")).lower().startswith("max") else "Min"
    objective_terms = linear_expr(ir.get("objective_coeffs") or {}, names)
    objective_py = linear_expr(ir.get("objective_coeffs") or {}, names, python=True)
    constant = float(ir.get("objective_constant") or 0.0)
    formulation = f"{sense_word} \\ {objective_terms}"
    if constant:
        formulation += f" + {num(constant)}"
        objective_py += f" + {num(constant)}"
    return {
        "parametrized_description": question,
        "keywords": ["N.A."],
        "parameters": {},
        "variables": variables,
        "constraints": constraints,
        "objective": {
            "description": f"Objective of the {role} formulation",
            "formulation": formulation,
            "code": {
                "gurobipy": (
                    f"model.setObjective({objective_py}, "
                    f"{'GRB.MAXIMIZE' if sense_word == 'Max' else 'GRB.MINIMIZE'})"
                )
            },
        },
    }


def build_gurobipy_script(
    ir: Dict[str, Any], names: Dict[str, str], solution_path: str
) -> str:
    lines: List[str] = [
        "#!/usr/bin/env python3",
        '"""Auto-generated by experiments/export_for_external_methods.py (Track C).',
        "",
        "Chạy: python optimus-code.py  ->  ghi solution.json cạnh script.",
        '"""',
        "import json",
        "import os",
        "",
        "from gurobipy import GRB, Model",
        "",
        "HERE = os.path.dirname(os.path.abspath(__file__))",
        "model = Model()",
        "model.Params.OutputFlag = 0",
    ]
    for raw_name, spec in (ir.get("variables") or {}).items():
        name = names.get(raw_name, raw_name)
        var_type = VAR_TYPE_MAP.get(
            str(spec.get("var_type") or "continuous").lower(), "continuous"
        )
        vtype = {"binary": "GRB.BINARY", "integer": "GRB.INTEGER"}.get(
            var_type, "GRB.CONTINUOUS"
        )
        lower = spec.get("lower_bound", 0.0)
        upper = spec.get("upper_bound", None)
        if var_type == "binary":
            lower, upper = 0.0, 1.0
        bounds = f"lb={num(lower)}"
        if upper is not None and float(upper) != float("inf"):
            bounds += f", ub={num(upper)}"
        lines.append(f"{name} = model.addVar({bounds}, vtype={vtype}, name={raw_name!r})")
    lines.append("model.update()")

    for name, coeffs, rhs, sense in constraint_rows(ir):
        lhs = linear_expr(coeffs, names, python=True)
        lines.append(f"model.addConstr({lhs} {sense} {num(rhs)}, name={name!r})")

    objective_terms = linear_expr(ir.get("objective_coeffs") or {}, names, python=True)
    constant = float(ir.get("objective_constant") or 0.0)
    if constant:
        objective_terms = f"{objective_terms} + {num(constant)}"
    sense = "GRB.MAXIMIZE" if str(ir.get("objective_sense")).lower().startswith("max") else "GRB.MINIMIZE"
    lines += [
        f"model.setObjective({objective_terms}, {sense})",
        "model.optimize()",
        "",
        "solution = {'variables': {}, 'objective': None}",
        "if model.Status in (GRB.OPTIMAL, GRB.SUBOPTIMAL) and model.SolCount > 0:",
        "    solution['variables'] = {v.VarName: v.X for v in model.getVars()}",
        "    solution['objective'] = model.ObjVal",
        f"with open(os.path.join(HERE, {solution_path!r}), 'w') as handle:",
        "    json.dump(solution, handle, indent=4)",
        "",
    ]
    return "\n".join(lines)


def build_lp_text(ir: Dict[str, Any], names: Dict[str, str]) -> str:
    sense = "Maximize" if str(ir.get("objective_sense")).lower().startswith("max") else "Minimize"
    objective = linear_expr(ir.get("objective_coeffs") or {}, names)
    constant = float(ir.get("objective_constant") or 0.0)
    if constant:
        objective = f"{objective} + {num(constant)}"
    rows = [sense, f" obj: {objective}", "Subject To"]
    row_names: Dict[str, str] = {}
    for name, coeffs, rhs, sense_row in constraint_rows(ir):
        lp_sense = "=" if sense_row.strip() == "==" else sense_row
        rows.append(
            f" {sanitize(name, row_names)}: "
            f"{linear_expr(coeffs, names)} {lp_sense} {num(rhs)}"
        )
    rows.append("Bounds")
    binaries: List[str] = []
    generals: List[str] = []
    for raw_name, spec in (ir.get("variables") or {}).items():
        name = names.get(raw_name, raw_name)
        var_type = VAR_TYPE_MAP.get(
            str(spec.get("var_type") or "continuous").lower(), "continuous"
        )
        if var_type == "binary":
            binaries.append(name)
            rows.append(f" 0 <= {name} <= 1")
            continue
        lower = float(spec.get("lower_bound") or 0.0)
        upper = spec.get("upper_bound", None)
        if upper is None or float(upper) == float("inf"):
            rows.append(f" {num(lower)} <= {name}")
        else:
            rows.append(f" {num(lower)} <= {name} <= {num(upper)}")
        if var_type == "integer":
            generals.append(name)
    if generals:
        rows.append("Generals")
        rows.extend(f" {name}" for name in generals)
    if binaries:
        rows.append("Binary")
        rows.extend(f" {name}" for name in binaries)
    rows.append("End")
    return "\n".join(rows) + "\n"


def write_tree(
    out_root: Path,
    record_id: str,
    reference_ir: Dict[str, Any],
    candidate_ir: Dict[str, Any],
    question: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    problem_dir = out_root / record_id
    variant_dir = problem_dir / f"{record_id}_c"
    problem_dir.mkdir(parents=True, exist_ok=True)
    variant_dir.mkdir(parents=True, exist_ok=True)

    warnings: List[str] = []
    exports: Dict[str, Any] = {}
    for role, ir, directory, solution in (
        ("reference", reference_ir, problem_dir, "solution.json"),
        ("candidate", candidate_ir, variant_dir, "../solution_c.json"),
    ):
        names = build_name_map(ir)
        missing = undeclared_variables(ir)
        if missing:
            warnings.append(f"{role}:undeclared_variables={','.join(missing[:5])}")
        info = build_problem_info(ir, question, names, role)
        script = build_gurobipy_script(ir, names, solution)
        lp_text = build_lp_text(ir, names)
        (directory / "problem_info.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (directory / "optimus-code.py").write_text(script, encoding="utf-8")
        (directory / "model.lp").write_text(lp_text, encoding="utf-8")
        exports[role] = {
            "path": str(directory.relative_to(out_root)),
            "variables": len(info["variables"]),
            "constraints": len(info["constraints"]),
            "name_map": names,
            "solution_file": solution,
        }

    manifest = {
        "record_id": record_id,
        "family": meta.get("family"),
        "base_instance_id": meta.get("base_instance_id"),
        "problem_id": meta.get("problem_id"),
        "question_sha256": meta.get("question_sha256"),
        "reference_ir_sha256": meta.get("reference_ir_sha256"),
        "candidate_ir_sha256": meta.get("candidate_ir_sha256"),
        "export_warnings": warnings,
        "exports": exports,
    }
    (problem_dir / "record.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


# --------------------------------------------------------------------------- #
# Check mode
# --------------------------------------------------------------------------- #
def check_tree(out_root: Path) -> Tuple[int, List[str]]:
    problems: List[str] = []
    checked = 0
    for record_json in sorted(out_root.glob("*/record.json")):
        manifest = json.loads(record_json.read_text(encoding="utf-8"))
        problem_dir = record_json.parent
        for role, block in manifest["exports"].items():
            directory = out_root / block["path"]
            for filename in ("problem_info.json", "optimus-code.py", "model.lp"):
                path = directory / filename
                if not path.exists():
                    problems.append(f"{manifest['record_id']}/{role}: missing {filename}")
                    continue
            try:
                compile((directory / "optimus-code.py").read_text(encoding="utf-8"), str(directory), "exec")
            except SyntaxError as exc:
                problems.append(f"{manifest['record_id']}/{role}: script syntax error {exc}")
            info = json.loads((directory / "problem_info.json").read_text(encoding="utf-8"))
            if len(info["variables"]) != block["variables"]:
                problems.append(f"{manifest['record_id']}/{role}: variable count mismatch")
            if len(info["constraints"]) != block["constraints"]:
                problems.append(f"{manifest['record_id']}/{role}: constraint count mismatch")
            lp_text = (directory / "model.lp").read_text(encoding="utf-8")
            if not lp_text.rstrip().endswith("End"):
                problems.append(f"{manifest['record_id']}/{role}: model.lp not terminated")
            if highspy is not None:
                try:
                    model = highspy.Highs()
                    model.readModel(str(directory / "model.lp"))
                    cols = int(model.getNumCol())
                    rows = int(model.getNumRow())
                except Exception as exc:  # pragma: no cover - solver dependent
                    problems.append(f"{manifest['record_id']}/{role}: lp read error {exc}")
                else:
                    # name_map gồm cả biến chưa khai báo (vẫn xuất trung thực)
                    expected_cols = len(block["name_map"])
                    if cols != expected_cols:
                        problems.append(
                            f"{manifest['record_id']}/{role}: lp cols {cols} != {expected_cols}"
                        )
                    if rows != block["constraints"]:
                        problems.append(
                            f"{manifest['record_id']}/{role}: lp rows {rows} != {block['constraints']}"
                        )
            checked += 1
    return checked, problems


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=Path("data/track_c/human_labeled_reparse.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--record-id", action="append", default=None)
    parser.add_argument("--check", action="store_true", help="kiểm cây đã xuất rồi thoát")
    args = parser.parse_args(argv)

    if args.check and (args.out / "EXPORT_SUMMARY.json").exists():
        checked, problems = check_tree(args.out)
        print(f"checked {checked} formulations; problems={len(problems)}")
        for problem in problems[:20]:
            print(f"  - {problem}")
        return 1 if problems else 0

    payload = json.loads(args.pairs.read_text(encoding="utf-8"))
    records = payload.get("records") or []
    if args.record_id:
        wanted = set(args.record_id)
        records = [record for record in records if record["record_id"] in wanted]
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("no records selected", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    warnings_total = 0
    written: List[str] = []
    for index, record in enumerate(records, start=1):
        meta = dict(record.get("track_c_metadata") or {})
        meta.update(
            {
                "family": record.get("family"),
                "base_instance_id": record.get("base_instance_id"),
                "problem_id": meta.get("problem_id"),
                "question_sha256": meta.get("question_sha256"),
                "reference_ir_sha256": meta.get("reference_ir_sha256"),
                "candidate_ir_sha256": (record.get("track_c_metadata") or {}).get("candidate_ir_sha256"),
            }
        )
        question = str(meta.get("question") or "")
        manifest = write_tree(
            args.out,
            record["record_id"],
            record["reference_ir"],
            record["candidate_ir"],
            question,
            meta,
        )
        if manifest["export_warnings"]:
            warnings_total += 1
        written.append(record["record_id"])
        if index % 250 == 0:
            print(f"[export] {index}/{len(records)}", flush=True)

    summary = {
        "schema_version": "track-c-external-export-v1",
        "pairs_file": str(args.pairs),
        "pairs_sha256": sha256_file(args.pairs),
        "records": len(written),
        "with_export_warnings": warnings_total,
        "suffix": "_c",
        "out": str(args.out),
    }
    (args.out / "EXPORT_SUMMARY.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"exported {summary['records']} pairs ({warnings_total} with warnings) "
        f"-> {args.out}"
    )
    if args.check:
        checked, problems = check_tree(args.out)
        print(f"check: {checked} formulations, {len(problems)} problems")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
