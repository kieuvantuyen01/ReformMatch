"""Driver chạy EquivaMap trên Track C và ghi witness.

Luồng 1 cặp (đánh số theo Algorithm 1 của paper + 2 bước guard):

    1. solve α, α'                      -> status, x*, x'*, z*, z'*
       guard: α' không OPTIMAL -> unresolved(candidate_*), KHÔNG gọi LLM
    2. mapping                          -> 1 LLM call / biến reference (prompt upstream)
    3. pin x_ref = Σ coef·x'_i, solve α -> pinned_status, z_pinned
    4. verdict                          -> equivalent iff OPTIMAL và |z_pinned - z*| ≤ tol
    5. (tuỳ chọn) đối kháng Def 3.5      -> worst violation trên mặt tối ưu của α'

Khác bản `compare-equivamap` cũ ở 3 điểm *quan trọng*:

* tham số Gurobi được khoá (MIPGap=0, Threads=1, Seed) nên objective không lệch
  do sai số;
* giá trị pin được làm tròn theo kiểu biến (tránh model vô nghiệm giả);
* mỗi verdict có witness, và `--k` tạo K call thật (salt theo attempt), đúng
  kiểu OR-aggregate của paper.
"""

from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from experiments.equivamap import gurobi_adapter, ir_utils, llm_adapter, prompting, witness as witness_mod

PROGRESS_LOCK = threading.Lock()


@dataclass
class RunConfig:
    pairs: Path
    out: Path
    llm: Dict[str, Any]
    k: int = 1
    tolerance: float = 1e-6
    solver_time_limit: float = 30.0
    seed: int = 0
    concurrency: int = 4
    purpose: str = "implementation_check"
    sentinel_policy: str = "upstream"
    retry_bad_json: int = 0
    adversarial: bool = False
    resume: bool = False
    limit: Optional[int] = None
    families: Optional[List[str]] = None
    only: Optional[Path] = None
    progress_every: int = 25
    cache_dir: Optional[Path] = None
    score_after: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pairs": ir_utils.relpath(self.pairs),
            "out": ir_utils.relpath(self.out),
            "k": self.k,
            "tolerance": self.tolerance,
            "solver_time_limit": self.solver_time_limit,
            "seed": self.seed,
            "concurrency": self.concurrency,
            "purpose": self.purpose,
            "sentinel_policy": self.sentinel_policy,
            "retry_bad_json": self.retry_bad_json,
            "adversarial": self.adversarial,
            "limit": self.limit,
            "families": self.families,
            "llm": self.llm,
        }


def _git_state() -> Dict[str, Any]:
    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=ir_utils.REPO_ROOT, text=True, capture_output=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return None

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_llm(config: RunConfig) -> llm_adapter.MappingLLM:
    spec = dict(config.llm)
    spec.setdefault("rps", 4.0)
    spec["cache_dir"] = config.cache_dir
    return llm_adapter.MappingLLM(**spec)


# --------------------------------------------------------------------------- #
# Một cặp
# --------------------------------------------------------------------------- #
def _solve_step1(record: Dict[str, Any], config: RunConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ref = gurobi_adapter.solve_ir(record["reference_ir"], time_limit=config.solver_time_limit, seed=config.seed)
    cand = gurobi_adapter.solve_ir(record["candidate_ir"], time_limit=config.solver_time_limit, seed=config.seed)
    return ref.to_dict(), cand.to_dict()


def _attempt(
    record: Dict[str, Any],
    bundle: prompting.PromptBundle,
    prompts: List[Dict[str, Any]],
    step1_ref: Dict[str, Any],
    step1_cand: Dict[str, Any],
    llm: llm_adapter.MappingLLM,
    config: RunConfig,
    attempt: int,
    module,
) -> Dict[str, Any]:
    decoded: Dict[str, Tuple[Optional[List[Dict[str, Any]]], str]] = {}
    llm_details: List[Dict[str, Any]] = []
    for item in prompts:
        ref_var = item["reference_variable"]
        salt = f"attempt={attempt}|var={ref_var}"
        try:
            result = llm.complete(item["prompt"], salt=salt)
        except llm_adapter.LLMError as exc:
            decoded[ref_var] = (None, "llm_error")
            llm_details.append({"reference_variable": ref_var, "error": str(exc)[:300]})
            continue
        terms, reason, detail = prompting.parse_mapping(
            result.text,
            ref_var,
            bundle.variables_cand.keys(),
            sentinel_policy=config.sentinel_policy,
        )
        retries = 0
        while (
            terms is None
            and config.retry_bad_json > retries
            and reason in ("json_not_found", "json_invalid", "truncated")
        ):
            retries += 1
            try:
                result = llm.complete(item["prompt"], salt=f"{salt}|retry={retries}")
            except llm_adapter.LLMError as exc:
                decoded[ref_var] = (None, "llm_error")
                llm_details.append({"reference_variable": ref_var, "error": str(exc)[:300]})
                break
            terms, reason, detail = prompting.parse_mapping(
                result.text, ref_var, bundle.variables_cand.keys(), sentinel_policy=config.sentinel_policy
            )
        if terms is None and result.stop_reason in ("max_tokens", "length"):
            reason = "truncated"
        decoded[ref_var] = (terms, reason)
        llm_details.append(
            {
                "reference_variable": ref_var,
                "prompt_sha256": item["prompt_sha256"],
                "prompt_chars": len(item["prompt"]),
                "reason": reason,
                "detail": detail[:200] if detail else "",
                "stop_reason": result.stop_reason,
                "from_cache": result.from_cache,
                "request_sha256": result.request_sha256,
                "retries": retries,
            }
        )

    # sanitized -> raw IR names
    ref_reverse = {safe: raw for raw, safe in bundle.reference_names.items()}
    mapping: Dict[str, List[Dict[str, Any]]] = {}
    for safe_ref, (terms, _reason) in decoded.items():
        if not terms:
            continue
        raw_ref = ref_reverse.get(safe_ref, safe_ref)
        converted = [
            {"coefficient": term["coefficient"], "variable": bundle.candidate_reverse.get(term["variable"], term["variable"])}
            for term in terms
        ]
        mapping[raw_ref] = converted

    summary = prompting.mapping_summary(decoded, len(bundle.variables_ref))
    witness: Dict[str, Any] = {
        "schema_version": witness_mod.SCHEMA,
        "method": "equivamap",
        "claim": "quasi_karp_witness",
        "pair_id": record["record_id"],
        "base_instance_id": record.get("base_instance_id"),
        "family": record.get("family"),
        "label": bool(record.get("is_semantically_equivalent")),
        "attempt": attempt,
        "k": config.k,
        "input_sha256": ir_utils.ir_hashes(record),
        "step1": {"reference": _slim(step1_ref), "candidate": _slim(step1_cand)},
        "mapping": mapping,
        "mapping_meta": summary,
        "prompt": {
            "module": "third_party/EquivaMap/Evaluation/mapping_finder_.py",
            "upstream_commit": (prompting.prompt_lock() or {}).get("upstream_commit"),
            "create_prompt_sha256": (prompting.prompt_lock() or {}).get("create_prompt_sha256"),
            "substring_collisions": bundle.substring_collisions,
            "calls": llm_details,
        },
        "step3": {},
        "adversarial": None,
        "timing": {},
    }

    # guard: không map được gì thì không pin, không giải lại
    if not mapping:
        witness["step3"] = {"status": "SKIPPED", "objective": None, "pin_mode": None}
        witness.update(witness_mod.derive_verdict(witness, config.tolerance))
        return witness

    pins, pin_problems = gurobi_adapter.pin_values(mapping, step1_cand["variable_values"], record["reference_ir"])
    if pin_problems:
        witness["mapping_meta"]["pin_problems"] = pin_problems[:20]
    started = time.time()
    pinned = gurobi_adapter.solve_with_pins(
        record["reference_ir"], pins, time_limit=config.solver_time_limit, seed=config.seed
    )
    x_hat = {name: pins[name] for name in pins}
    feasibility = ir_utils.check_point(record["reference_ir"], x_hat, config.tolerance) if summary["complete"] else None
    obj_at_mapped = ir_utils.evaluate_objective(record["reference_ir"], x_hat) if summary["complete"] else None
    witness["step3"] = {
        "status": pinned.status,
        "objective": pinned.objective,
        "pin_mode": pinned.pin_mode,
        "mip_gap": pinned.mip_gap,
        "feasible_in_reference": None if feasibility is None else feasibility["feasible"],
        "max_scaled_violation": None if feasibility is None else feasibility["worst_scaled_violation"],
        "objective_at_mapped_point": obj_at_mapped,
        "pinned_variables": len(pins),
    }
    witness["timing"]["pinned_s"] = round(time.time() - started, 3)
    witness.update(witness_mod.derive_verdict(witness, config.tolerance))

    if config.adversarial and witness["verdict"] == "equivalent" and summary["complete"]:
        try:
            witness["adversarial"] = gurobi_adapter.adversarial_check(
                record["reference_ir"],
                record["candidate_ir"],
                mapping,
                float(step1_cand["objective"]),
                time_limit=config.solver_time_limit,
                seed=config.seed,
            )
        except Exception as exc:  # noqa: BLE001
            witness["adversarial"] = {"checked": True, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    return witness


def _slim(step: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("status", "objective", "runtime_s", "mip_gap", "variable_values")
    return {key: step.get(key) for key in keys if key in step}


def process_pair(
    record: Dict[str, Any],
    llm: llm_adapter.MappingLLM,
    config: RunConfig,
    module,
) -> Dict[str, Any]:
    started = time.time()
    payload: Dict[str, Any] = {
        "schema_version": witness_mod.SCHEMA,
        "method": "equivamap",
        "pair_id": record["record_id"],
        "base_instance_id": record.get("base_instance_id"),
        "family": record.get("family"),
        "label": bool(record.get("is_semantically_equivalent")),
        "k": config.k,
        "input_sha256": ir_utils.ir_hashes(record),
        "attempts": [],
    }

    undeclared_ref = ir_utils.undeclared_variables(record["reference_ir"])
    undeclared_cand = ir_utils.undeclared_variables(record["candidate_ir"])
    if undeclared_ref or undeclared_cand:
        payload["error_kind"] = "undeclared_variable"
        payload["undeclared"] = {"reference": undeclared_ref, "candidate": undeclared_cand}
        stub = {
            "pair_id": record["record_id"],
            "attempt": 0,
            "input_sha256": payload["input_sha256"],
            "label": payload["label"],
            "error_kind": "undeclared_variable",
            "step1": {},
            "mapping": {},
            "mapping_meta": {"mapped": 0, "total": 0, "complete": False, "reasons": {"undeclared_variable": 1}},
        }
        payload["attempts"].append({**stub, **witness_mod.derive_verdict(stub, config.tolerance)})
        payload["elapsed_s"] = round(time.time() - started, 3)
        return payload

    step1_ref, step1_cand = _solve_step1(record, config)
    bundle = prompting.build_bundle(record)
    prompts = prompting.questionnaire(bundle, module)
    payload["step1"] = {"reference": _slim(step1_ref), "candidate": _slim(step1_cand)}
    payload["n_prompts"] = len(prompts)

    if step1_ref.get("status") != "OPTIMAL" or step1_cand.get("status") != "OPTIMAL":
        stub = {
            "pair_id": record["record_id"],
            "attempt": 0,
            "input_sha256": payload["input_sha256"],
            "label": payload["label"],
            "step1": payload["step1"],
            "mapping": {},
            "mapping_meta": {"mapped": 0, "total": len(prompts), "complete": False, "reasons": {}},
        }
        payload["attempts"].append({**stub, **witness_mod.derive_verdict(stub, config.tolerance)})
        payload["elapsed_s"] = round(time.time() - started, 3)
        return payload

    for attempt in range(config.k):
        attempt_started = time.time()
        witness = _attempt(record, bundle, prompts, step1_ref, step1_cand, llm, config, attempt, module)
        witness.setdefault("timing", {})["attempt_s"] = round(time.time() - attempt_started, 3)
        payload["attempts"].append(witness)

    payload["elapsed_s"] = round(time.time() - started, 3)
    return payload


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def _select_records(payload: Dict[str, Any], config: RunConfig) -> List[Dict[str, Any]]:
    records = list(payload["records"])
    if config.families:
        wanted = {family.strip() for family in config.families}
        records = [r for r in records if r.get("family") in wanted]
    if config.only:
        ids = {line.strip() for line in Path(config.only).read_text(encoding="utf-8").splitlines() if line.strip()}
        records = [r for r in records if r["record_id"] in ids]
    if config.limit:
        records = records[: config.limit]
    return records


def _estimate(records: List[Dict[str, Any]], config: RunConfig, llm: llm_adapter.MappingLLM) -> Dict[str, Any]:
    """Ước tính call/cost trước khi chạy — đếm biến reference (không dựng prompt).

    Số call = Σ số biến reference của các cặp (1 call/biến, đúng upstream).
    Token ước tính theo trung bình đo được trên bộ đầy đủ: 6.677 ký tự/prompt ⇒
    ~1.877 input token; output ~150 token (reasoning=low).
    """
    calls = sum(len((record.get("reference_ir") or {}).get("variables") or {}) for record in records)
    tokens_in = calls * 1877
    tokens_out = calls * 150
    return {
        "pairs": len(records),
        "llm_calls_k1": calls,
        "llm_calls": calls * config.k,
        "est_input_tokens": tokens_in * config.k,
        "est_output_tokens": tokens_out * config.k,
        "est_cost_usd": llm_adapter.estimate_cost(llm.model, tokens_in * config.k, tokens_out * config.k),
        "calls_guarded_estimate": int(calls * config.k * 0.55),
        "cost_guarded_estimate": llm_adapter.estimate_cost(
            llm.model, int(tokens_in * config.k * 0.55), int(tokens_out * config.k * 0.55)
        ),
        "note": (
            "calls/est_cost_usd là TRẦN TRÊN (giả định mọi cặp đều giải được). "
            "Cặp có candidate vô nghiệm sẽ không gọi LLM: trên full 1872 đo được 7.035 call (K=1) "
            "thay vì 12.808, tức ~55% của trần."
        ),
    }


def _execution_lock(config, records, llm):
    settings = config.to_dict()
    for key in ("pairs", "out", "concurrency", "purpose", "llm"):
        settings.pop(key, None)
    sources = [Path(__file__)]
    sources += [Path(__file__).with_name(name + ".py") for name in
                ("prompting", "ir_utils", "gurobi_adapter", "llm_adapter", "witness")]
    sources.append(ir_utils.REPO_ROOT / "experiments/export_for_external_methods.py")
    return {"schema_version": "equivamap-execution-lock-v1", "settings": settings,
            "llm": llm.config(), "prompt": prompting.prompt_lock(),
            "inputs": {r["record_id"]: ir_utils.ir_hashes(r) for r in records},
            "source_sha256": {str(p.relative_to(ir_utils.REPO_ROOT)):
                              hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}


def _validate_resume_lock(out, lock):
    path = out / "execution_lock.json"
    if path.exists():
        if json.loads(path.read_text()) != lock:
            raise SystemExit("Resume requires identical input, model, prompt, code and semantic settings; use a new output directory")
    else:
        if any((out / "witnesses").glob("*.json")):
            raise SystemExit("Existing witnesses have no execution lock; keep the old run and use a new output directory")
        path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def run(config: RunConfig, *, progress: bool = True) -> Dict[str, Any]:
    records = _select_records(ir_utils.load_pairs(config.pairs), config)
    if not records:
        raise SystemExit("không có cặp nào sau khi lọc")

    out = Path(config.out)
    witnesses_dir = out / "witnesses"
    if out.exists() and any(out.iterdir()) and not config.resume:
        raise SystemExit(
            f"{out} đã có dữ liệu. Dùng --resume để chạy tiếp, hoặc chọn --out mới "
            "(kit không bao giờ ghi đè kết quả)."
        )
    witnesses_dir.mkdir(parents=True, exist_ok=True)
    if config.cache_dir:
        Path(config.cache_dir).mkdir(parents=True, exist_ok=True)

    module = prompting.load_upstream()
    llm = build_llm(config)
    _validate_resume_lock(out, _execution_lock(config, records, llm))
    started_utc = _now()
    started = time.time()

    if progress:
        estimate = _estimate(records, config, llm)
        print(
            f"[run] {estimate['pairs']} cặp · K={config.k} · {estimate['llm_calls']} LLM call dự kiến "
            f"(~{estimate['est_input_tokens']/1e3:.0f}k input token) · model {llm.model} · solver gurobi"
        )

    done = skipped = failed = 0
    lock = threading.Lock()

    def work(record: Dict[str, Any]) -> Tuple[str, str]:
        path = witnesses_dir / f"{record['record_id']}.json"
        if config.resume and path.is_file():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached.get("input_sha256") == ir_utils.ir_hashes(record) and cached.get("k") == config.k:
                    return "skipped", record["record_id"]
            except json.JSONDecodeError:
                pass
        payload = process_pair(record, llm, config, module)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        return "done", record["record_id"]

    with ThreadPoolExecutor(max_workers=max(1, config.concurrency)) as pool:
        futures = {pool.submit(work, record): record["record_id"] for record in records}
        for index, future in enumerate(as_completed(futures), start=1):
            try:
                status, pair_id = future.result()
            except Exception as exc:  # noqa: BLE001
                with lock:
                    failed += 1
                if progress:
                    print(f"[error] {futures[future]}: {type(exc).__name__}: {exc}")
                continue
            with lock:
                if status == "done":
                    done += 1
                else:
                    skipped += 1
            if progress and (index % max(1, config.progress_every) == 0 or index == len(records)):
                elapsed = time.time() - started
                rate = index / elapsed if elapsed else 0
                print(
                    f"[progress] {index}/{len(records)} (done={done} skip={skipped} fail={failed}) "
                    f"{elapsed/60:.1f} phút · {rate*60:.1f} cặp/phút · "
                    f"LLM call={llm.calls} cache={llm.cache_hits} · ~${(llm.cost_usd()['usd'] or 0):.4f}"
                )

    # gom witness theo đúng thứ tự input (ổn định)
    attempts: List[Dict[str, Any]] = []
    missing: List[str] = []
    for record in records:
        path = witnesses_dir / f"{record['record_id']}.json"
        if not path.is_file():
            missing.append(record["record_id"])
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for attempt in payload.get("attempts") or []:
            attempt.setdefault("step1", payload.get("step1") or {})
            attempt.setdefault("input_sha256", payload.get("input_sha256"))
            attempt.setdefault("label", payload.get("label"))
            attempt.setdefault("family", payload.get("family"))
            attempt.setdefault("base_instance_id", payload.get("base_instance_id"))
            attempt.setdefault("k", payload.get("k"))
            attempts.append(attempt)

    witness_mod.write_jsonl(out / "witnesses.jsonl", attempts)
    verdict_rows = [
        {
            "record_id": row["pair_id"],
            "verdict": row["verdict"],
            "reason": row.get("reason"),
            "evidence_type": row.get("evidence_type"),
            "witness_strength": row.get("witness_strength"),
            "attempt": row.get("attempt", 0),
            "k": config.k,
        }
        for row in attempts
    ]
    witness_mod.write_jsonl(out / "verdicts.jsonl", verdict_rows)

    aggregated = witness_mod.aggregate(
        [{"pair_id": row["pair_id"], "attempt": row.get("attempt", 0), "verdict": row["verdict"],
          "reason": row.get("reason"), "witness_strength": row.get("witness_strength")} for row in attempts],
        mode="or" if config.k > 1 else "single",
    )
    (out / "aggregated.json").write_text(
        json.dumps(aggregated, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )

    finished_utc = _now()
    run_info = {
        "schema_version": "track-c-equivamap-run-v1",
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "elapsed_s": round(time.time() - started, 1),
        "git": _git_state(),
        "config": config.to_dict(),
        "prompt_lock": prompting.prompt_lock(),
        "solver": {
            "backend": "gurobi",
            "version": gurobi_adapter.version(),
            "params": {k: v for k, v in gurobi_adapter.DEFAULT_PARAMS.items()},
            "time_limit_s": config.solver_time_limit,
        },
        "llm": {
            "config": llm.config(),
            "calls": llm.calls,
            "cache_hits": llm.cache_hits,
            "input_tokens": llm.input_tokens,
            "output_tokens": llm.output_tokens,
            "cost": llm.cost_usd(),
            "rps_requested": (config.llm or {}).get("rps"),
            "effective_rps": llm.limiter.rate(),
            "throttle_events": llm.limiter.throttles,
        },
        "counts": {
            "pairs_selected": len(records),
            "pairs_done": done,
            "pairs_skipped_resume": skipped,
            "pairs_failed": failed,
            "pairs_missing": len(missing),
            "attempts": len(attempts),
        },
        "verdicts": _count_verdicts(verdict_rows),
        "aggregated": _count_verdicts(list(aggregated.values())),
        "missing_pairs": missing[:20],
        "purpose": config.purpose,
    }
    (out / "run.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    if progress:
        print(f"[done] {out} · {json.dumps(run_info['verdicts'], ensure_ascii=False)}")
        if missing:
            print(f"[warn] {len(missing)} cặp chưa có witness (xem run.json)")

    if config.score_after:
        try:
            from score import score_witness

            score_witness.main(["--run", str(out)])
        except SystemExit:
            pass
        except Exception as exc:  # noqa: BLE001
            if progress:
                print(f"[warn] không chấm được tự động: {type(exc).__name__}: {exc}")

    return run_info


def _count_verdicts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        verdict = str(row.get("verdict"))
        counts[verdict] = counts.get(verdict, 0) + 1
    return counts
