"""Prompt + parser cho EquivaMap — **nguyên bản upstream**, không viết lại.

`create_prompt` được import trực tiếp từ
`third_party/EquivaMap/Evaluation/mapping_finder_.py` (đã áp patch importable).
Vì vậy:

* prompt gửi cho LLM đúng là prompt của EquivaMap (kể cả bug substring `z1`↔`z10`);
* sha256 của **source hàm** là prompt lock — kiểm được, không phải "tin";
* representation của hai formulation lấy từ chính exporter của kit
  (`build_problem_info`), nên prompt giống hệt bản `compare-equivamap` cũ.

Parser dưới đây là bản mô tả lại trung thực phần validate của
`get_variable_mapping` (regex `\\{.*\\}`, `json.loads`, kiểm `constant` là số,
`variable` tồn tại, sentinel `"none"`), nhưng trả thêm `reason` để witness giải
thích được vì sao một biến không map được.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from experiments.equivamap import ir_utils

UPSTREAM_MODULE = ir_utils.REPO_ROOT / "third_party" / "EquivaMap" / "Evaluation" / "mapping_finder_.py"
APPLIED_MANIFEST = ir_utils.REPO_ROOT / "third_party" / "EquivaMap" / ".applied.json"

_MODULE = None


class PromptError(RuntimeError):
    pass


def load_upstream():
    """Import upstream module sau khi kiểm patch đã áp (không có side effect)."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    if not UPSTREAM_MODULE.is_file():
        raise PromptError(
            f"thiếu {ir_utils.relpath(UPSTREAM_MODULE)} — chạy `python scripts/setup_third_party.py`"
        )
    text = UPSTREAM_MODULE.read_text(encoding="utf-8")
    if 'if __name__ == "__main__":' not in text:
        raise PromptError(
            "mapping_finder_.py chưa được patch (sẽ chạy process_all_problems khi import). "
            "Chạy `python scripts/setup_third_party.py --force`."
        )
    spec = importlib.util.spec_from_file_location("equivamap_upstream_mapping_finder", UPSTREAM_MODULE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    _MODULE = module
    return module


@functools.lru_cache(maxsize=1)
def prompt_lock() -> Dict[str, Any]:
    """sha256 của source `create_prompt` + file đã patch + patch đã áp."""
    module = load_upstream()
    source = "".join(
        [line for line in Path(UPSTREAM_MODULE).read_text(encoding="utf-8").splitlines(keepends=True)]
    )
    start = source.index("def create_prompt(")
    end = source.index("# Function to get the mapping using OpenAI ChatCompletion API", start)
    lock = {
        "create_prompt_sha256": hashlib.sha256(source[start:end].encode("utf-8")).hexdigest(),
        "module_file": "third_party/EquivaMap/Evaluation/mapping_finder_.py",
        "module_file_sha256": ir_utils.sha256_file(UPSTREAM_MODULE),
        "upstream_commit": None,
        "patch_sha256": None,
    }
    if APPLIED_MANIFEST.is_file():
        applied = json.loads(APPLIED_MANIFEST.read_text(encoding="utf-8"))
        lock["upstream_commit"] = applied.get("upstream_commit")
        lock["patch_sha256"] = applied.get("patch_sha256")
    assert callable(module.create_prompt)
    return lock


@dataclass
class PromptBundle:
    reference_names: Dict[str, str]          # raw -> safe
    candidate_names: Dict[str, str]          # raw -> safe
    candidate_reverse: Dict[str, str]        # safe -> raw
    variables_ref: Dict[str, Any]            # safe -> {description,type,shape}
    variables_cand: Dict[str, Any]
    constraints_ref: List[Dict[str, Any]]
    constraints_cand: List[Dict[str, Any]]
    objective_ref: Dict[str, Any]
    objective_cand: Dict[str, Any]
    substring_collisions: int = 0


def build_bundle(record: Dict[str, Any]) -> PromptBundle:
    """Dựng cấu trúc problem_info cho cả hai phía bằng chính exporter của kit."""
    ref_ir = record["reference_ir"]
    cand_ir = record["candidate_ir"]
    question = str((record.get("track_c_metadata") or {}).get("question") or "")
    ref_names, ref_reverse = ir_utils.name_maps(ref_ir)
    cand_names, cand_reverse = ir_utils.name_maps(cand_ir)
    info_ref = ir_utils.problem_info(ref_ir, question, ref_names, "reference")
    info_cand = ir_utils.problem_info(cand_ir, question, cand_names, "candidate")
    collisions = count_substring_collisions(info_ref["variables"], info_ref["constraints"])
    collisions += count_substring_collisions(info_cand["variables"], info_cand["constraints"])
    return PromptBundle(
        reference_names=ref_names,
        candidate_names=cand_names,
        candidate_reverse=cand_reverse,
        variables_ref=info_ref["variables"],
        variables_cand=info_cand["variables"],
        constraints_ref=info_ref["constraints"],
        constraints_cand=info_cand["constraints"],
        objective_ref=info_ref["objective"],
        objective_cand=info_cand["objective"],
        substring_collisions=collisions,
    )


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def count_substring_collisions(variables: Dict[str, Any], constraints: List[Dict[str, Any]]) -> int:
    """Đếm cặp (biến, ràng buộc) mà `name in formulation` khớp *không* phải token.

    Upstream lọc ràng buộc bằng substring (nên `z1` khớp `z10`). Ta không sửa
    hành vi đó (giữ prompt nguyên bản) nhưng đếm để báo cáo mức nhiễu.
    """
    total = 0
    for name in variables:
        for row in constraints:
            text = row.get("formulation") or ""
            if name not in text:
                continue
            if name not in _TOKEN.findall(text):
                total += 1
    return total


def questionnaire(bundle: PromptBundle, module=None) -> List[Dict[str, Any]]:
    """Một prompt cho mỗi biến **reference** (đúng 1 call/biến như upstream)."""
    module = module or load_upstream()
    prompts = []
    for ref_var, info in bundle.variables_ref.items():
        prompt = module.create_prompt(
            ref_var,
            info,
            bundle.variables_cand,
            bundle.constraints_ref,
            bundle.objective_ref,
            bundle.constraints_cand,
            bundle.objective_cand,
        )
        prompts.append(
            {
                "reference_variable": ref_var,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
        )
    return prompts


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
SENTINEL = "none"


def parse_mapping(
    text: str,
    reference_variable: str,
    candidate_variables: Iterable[str],
    *,
    sentinel_policy: str = "upstream",
) -> Tuple[Optional[List[Dict[str, Any]]], str, str]:
    """Trả (terms | None, reason, detail). `reason` là mã ổn định để thống kê."""
    candidate_variables = set(candidate_variables)
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return None, "json_not_found", (text or "")[:200]
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return None, "json_invalid", str(exc)[:200]
    terms = payload.get(reference_variable)
    if not terms:
        return None, "variable_missing", json.dumps(payload)[:200]
    if not isinstance(terms, list):
        return None, "terms_not_list", str(terms)[:200]

    cleaned: List[Dict[str, Any]] = []
    saw_sentinel = False
    for term in terms:
        if not isinstance(term, dict):
            return None, "term_not_object", str(term)[:200]
        constant = term.get("constant")
        variable = term.get("variable")
        if constant == SENTINEL or variable == SENTINEL:
            saw_sentinel = True
            continue
        if not isinstance(constant, (int, float)):
            return None, "constant_not_number", str(constant)[:80]
        if not isinstance(variable, str) or variable not in candidate_variables:
            return None, "unknown_variable", str(variable)[:80]
        cleaned.append({"coefficient": float(constant), "variable": variable})
    if cleaned:
        if saw_sentinel and sentinel_policy == "upstream":
            # upstream coi cả term là không hợp lệ; kit mặc định giữ hành vi đó.
            return None, "sentinel_mixed", "sentinel 'none' đi kèm term hợp lệ"
        return cleaned, "ok", ""
    if saw_sentinel:
        return None, "no_mapping", "model trả 'none'"
    return None, "empty_terms", ""


def mapping_summary(
    decoded: Dict[str, Tuple[Optional[List[Dict[str, Any]]], str]],
    total_reference_variables: int,
) -> Dict[str, Any]:
    mapped = sum(1 for terms, _reason in decoded.values() if terms)
    reasons: Dict[str, int] = {}
    for _terms, reason in decoded.values():
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "mapped": mapped,
        "total": total_reference_variables,
        "complete": mapped == total_reference_variables and total_reference_variables > 0,
        "reasons": reasons,
    }
