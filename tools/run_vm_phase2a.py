"""Phase 2A zero-API-cost confirmatory evaluation suite on the c4-highcpu-8 VM.

Runs four strictly bounded, SHA-256-tracked modules under the exact v8 protocol
(spawn workers, 1 thread per solver/BLAS, 4096 MiB RAM cap, independent solver-free
replay and independent rational oracle verification):

  1. v8_native_fairness:
       Official pinned `sover_native` and `equivamap_native` on all 120 v8
       controlled positive pairs using strictly offline replay of
       `output/fresh_equiceval_v8/external_response_cache_v2/` ($0.00 API cost).
  2. bench4opt_unified:
       Unified evaluation of `ReformMatch-Struct` (v8: supplied, discovery,
       projected-region) and pinned `ORSMT` (supplied-region, native discovery,
       alignment+P1) on the exact 48-output Bench4Opt natural cohort (`v7`).
  3. equivaformulation:
       Third-party public benchmark `EquivaFormulation` (Zhai et al., ICML 2025;
       pinned ZIP SHA-256). Evaluates frozen v8 `ReformMatch-Struct` vs pinned
       `ORSMT` on raw unmodified `.lp` formulations (no `variable_mappings.json`
       leakage) under both as-published and deterministically anonymized (opaque)
       candidate variable names.
  4. scalability_and_timeouts:
       (a) Scalability stress-test across n_vars in {6, 12, 18, 24, 30, 36, 40, 48}
           (opaque names + row rewrites), testing smooth scaling up to the
           40-variable structural alignment ceiling and behavior beyond it.
       (b) Phase-by-phase timing trace of the 4 v8 `worker_wall_clock_limit`
           cases (`assignment:5`, `assignment:17`, `network:18`, `transportation:13`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction as Q
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
import zipfile

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_key] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V8_ROOT = ROOT / "output/fresh_equiceval_v8"
V7_ROOT = ROOT / "output/fresh_equiceval_v7"
OUT_DIR = V8_ROOT / "vm_phase2a"
EQUIVA_ZIP = ROOT / "external/EquivaFormulation/EquivaFormulation.zip"
EQUIVA_ZIP_SHA256 = "3e6b841e4a1b5c09d9142f93a6fc0fc112157d46ce28645e1f45024b439e39cb"
V7_GOLD_SHA256 = "26f8b50b132d1b2d72acef22d2df3703cd10615060408cbbf29941df6cae48fa"


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Strict offline client ($0.00 API spend guaranteed)
# ---------------------------------------------------------------------------
class OfflineNoSpendClient:
    """Refuses any uncached LLM call so API spend is strictly $0.00."""

    def call(self, *args, **kwargs):
        raise RuntimeError("OFFLINE_CACHE_MISS")

    def call_messages(self, *args, **kwargs):
        raise RuntimeError("OFFLINE_CACHE_MISS")


# ---------------------------------------------------------------------------
# Bounded worker child
# ---------------------------------------------------------------------------
def phase2a_worker(conn, operation, args):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "posix":
        os.setsid()
    try:
        import z3
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)

        from src.experiment.fresh import external, recent_baselines
        from src.utils.solver_wrapper import QueryBudget
        from tools import fresh_v5_supplied_orsmt, fresh_v6_verifier, reformmatch_structure
        from tools.reformmatch_next import run as v7_run, verifier as v7_verifier

        conn.send("ready")
        if operation == "native_offline":
            value = external.evaluate(
                args["record"],
                args["method"],
                study=Path(args["study"]),
                settings=args["config"],
                seconds=args["seconds"],
                client=OfflineNoSpendClient(),
            )
        elif operation == "struct_eval":
            value = reformmatch_structure.evaluate(
                args["record"],
                task=args["task"],
                budget_seconds=args["budget_seconds"],
                config=args["config"],
                study=Path(args["study"]) if args.get("study") else None,
            )
        elif operation == "v6_region":
            value = fresh_v6_verifier.region_only(
                args["reference"],
                args["candidate"],
                args["mapping"],
                QueryBudget(args["seconds"]),
                args["config"],
                variant=args.get("variant", "exact_rational"),
            )
        elif operation == "orsmt_supplied_region":
            value = fresh_v5_supplied_orsmt.audit_pair(
                args["reference"], args["candidate"], args["mapping"]
            )
        elif operation in {"shared_region_proposals", "shared_region_check"}:
            from tools import run_shared_region_discovery
            value = (run_shared_region_discovery.propose(**args) if operation == "shared_region_proposals"
                     else run_shared_region_discovery.check_proposals(**args))
        elif operation == "orsmt_discovery":
            value = recent_baselines.evaluate(
                args["record"],
                args["method"],
                seconds=120,
                settings=args["config"],
            )
        elif operation == "v7_audit":
            value = v7_run.assessment(args["record"], args["proof"])
        elif operation == "region_audit":
            from tools import fresh_v6_run
            value = fresh_v6_run.assessment(args["record"], args["proof"], region=True)
        elif operation == "timeout_trace":
            value = _trace_structural_phases(args["record"], args["config"], args["budget_seconds"])
        elif operation == "equiva_chunk":
            value = _run_equiva_chunk_in_worker(
                args["mode"], args["arm"], args["records"], args["config"], args["struct_budget"]
            )
        else:
            raise ValueError(f"Unknown phase2a operation: {operation}")
        conn.send({"value": value})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def run_bounded(operation: str, args: dict, seconds: float, memory_mb: int = 4096) -> dict:
    from src.experiment.fresh import workflow

    with patch.object(workflow, "child", phase2a_worker):
        response = workflow.bounded(operation, args, seconds, memory_mb)
    err = response.get("error")
    if err and err not in {"worker_wall_clock_limit", "worker_cpu_limit", "worker_memory_limit"}:
        raise RuntimeError(f"{operation}: {err}")
    return response


def audit_exact_decision(record: dict, row: dict, *, require_oracle_true: bool = True) -> dict:
    """Audit any exact certified/disproved decision with solver-free replay + oracle."""
    from src.experiment.fresh.results import abstain

    if row.get("evidence_type") != "exact" or row.get("verdict") not in {"certified", "disproved"}:
        return row
    if not row.get("proof"):
        abstain(row, "missing_proof")
        return row
    reply = run_bounded("v7_audit", {"record": record, "proof": row["proof"]}, 65)
    ev = reply.get("value")
    if ev is not None and (not ev["replay"] or ev["agreement"] is False):
        raise ValueError(
            f"SOUNDNESS CONTRADICTION on {record['record_id']} ({row.get('method')}): "
            f"replay={ev['replay']} agreement={ev['agreement']}"
        )
    row["replay_passed"] = bool(ev and ev["replay"] is True)
    row["oracle_agreement"] = ev["agreement"] if ev else None
    if not row["replay_passed"]:
        row["unverified_proof"] = row["proof"]
        abstain(row, reply.get("error", "replay_failed_or_timed_out"))
    elif require_oracle_true and row["oracle_agreement"] is not True:
        row["unverified_proof"] = row["proof"]
        abstain(row, reply.get("error", "independent_oracle_unknown"))
    return row


def _slim_decision(row: dict) -> dict:
    keep = (
        "record_id", "method", "task", "verdict", "reason", "evidence_type",
        "elapsed_seconds", "wall_seconds", "first_certificate_seconds",
        "hypotheses", "verifier_calls", "solver_calls",
        "replay_passed", "oracle_agreement", "cost_usd", "actual_cost_usd",
        "input_tokens", "output_tokens",
    )
    out = {k: row[k] for k in keep if k in row}
    if "requests" in row:
        out["n_requests"] = len(row["requests"])
        out["cache_hits"] = sum(1 for r in row["requests"] if r.get("cache_hit"))
    if "alignment" in row:
        out["alignment_reason"] = row["alignment"].get("reason")
    if "native" in row and isinstance(row["native"], dict):
        if "status" in row["native"]:
            out["native_status"] = row["native"]["status"]
        elif "attempts" in row["native"]:
            out["native_attempts"] = [a.get("verdict") for a in row["native"]["attempts"]]
        elif "contract" in row["native"]:
            out["native_contract"] = row["native"]["contract"]
    return out


# ---------------------------------------------------------------------------
# Module 1: v8 Native Fairness (SOVER native + EquivaMap native, offline cache)
# ---------------------------------------------------------------------------
def _eval_native_pair(payload):
    record, method, study_str, config, seconds = payload
    t0 = perf_counter()
    reply = run_bounded(
        "native_offline",
        {"record": record, "method": method, "study": study_str, "config": config, "seconds": seconds},
        seconds,
    )
    wall = perf_counter() - t0
    row = reply.get("value")
    if row is None:
        from src.experiment.fresh.results import abstain, result
        row = abstain(result(record, method, "discovery"), reply["error"])
        row["evidence_type"] = "native"
        row["wall_seconds"] = wall
    slim = _slim_decision(row)
    slim["relation"] = record.get("relation")
    slim["family"] = record.get("family")
    slim["opaque"] = record.get("opaque")
    slim["row_rewrite"] = record.get("row_rewrite")
    return slim


def run_module1_v8_native(workers: int, config: dict) -> dict:
    mod_dir = OUT_DIR / "v8_native_fairness"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 1 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    from src.experiment.fresh.analysis import label_for
    from tools.reformmatch_next import campaign

    recs = [r for r in campaign.test_records(V8_ROOT, "controlled") if label_for(r, "discovery") is True]
    assert len(recs) == 120, f"Expected 120 v8 positive records, got {len(recs)}"
    seconds = int(config["resources"]["llm_comparison_seconds"])
    print(f"[{stamp()}] Module 1: Running sover_native & equivamap_native offline on 120 v8 positive pairs...", flush=True)

    results = {}
    for method in ("sover_native", "equivamap_native"):
        out_path = mod_dir / f"{method}.json"
        if out_path.exists():
            rows = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            tasks = [(r, method, str(V8_ROOT), config, seconds) for r in recs]
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_native_pair, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rows.append(fut.result())
                    if idx % 30 == 0 or idx == len(tasks):
                        print(f"[{stamp()}]   {method}: {idx}/{len(tasks)}", flush=True)
            rows.sort(key=lambda r: r["record_id"])
            write_json(out_path, rows)

        verdicts = Counter(r["verdict"] for r in rows)
        reasons = Counter(r.get("reason") for r in rows)
        cache_misses = sum(1 for r in rows if "OFFLINE_CACHE_MISS" in str(r.get("reason", "")))
        actual_spend = sum(float(r.get("actual_cost_usd") or 0.0) for r in rows)
        cert_times = [r["elapsed_seconds"] for r in rows if r["verdict"] == "certified" and r.get("elapsed_seconds") is not None]
        by_rel = {}
        for rel in sorted({r["relation"] for r in rows}):
            sub = [r for r in rows if r["relation"] == rel]
            by_rel[rel] = dict(Counter(r["verdict"] for r in sub))
        by_opaque = {
            "readable": dict(Counter(r["verdict"] for r in rows if not r["opaque"])),
            "opaque": dict(Counter(r["verdict"] for r in rows if r["opaque"])),
        }
        results[method] = {
            "pairs": len(rows),
            "certified": verdicts.get("certified", 0),
            "disproved": verdicts.get("disproved", 0),
            "unknown": verdicts.get("unknown", 0),
            "coverage": verdicts.get("certified", 0) / len(rows),
            "median_certified_seconds": median(cert_times) if cert_times else None,
            "reasons": dict(reasons),
            "offline_cache_misses": cache_misses,
            "actual_api_cost_usd": actual_spend,
            "by_relation": by_rel,
            "by_opaque": by_opaque,
        }
        print(
            f"[{stamp()}]   {method} DONE: cert={results[method]['certified']}/120, "
            f"disp={results[method]['disproved']}, unk={results[method]['unknown']}, "
            f"misses={cache_misses}, spend=${actual_spend:.4f}",
            flush=True,
        )

    summary = {
        "module": "v8_native_fairness",
        "completed_utc": stamp(),
        "v8_controlled_sha256": file_sha256(V8_ROOT / "test/controlled.json"),
        "methods": results,
    }
    write_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Module 2: Unified Bench4Opt Natural Cohort (48 outputs, v8 Struct + ORSMT)
# ---------------------------------------------------------------------------
def _eval_bench4opt_task(payload):
    kind, record, config, study_str = payload
    from src.experiment.fresh.results import abstain, result
    from tools import fresh_v6_run

    t0 = perf_counter()
    if kind in ("struct_supplied", "struct_discovery"):
        task = "supplied" if kind == "struct_supplied" else "discovery"
        secs = 30 if task == "supplied" else 120
        norm = fresh_v6_run.normalized_record(record, task)
        reply = run_bounded(
            "struct_eval",
            {"record": norm, "task": task, "budget_seconds": secs, "config": config, "study": study_str},
            secs,
        )
        row = reply.get("value") or abstain(result(norm, "reformmatch_structural", task), reply["error"])
        row = audit_exact_decision(norm, row, require_oracle_true=True)
        out = _slim_decision(row)
        out["wall_seconds"] = perf_counter() - t0
        return kind, out

    if kind == "struct_region":
        mapping = record.get("supplied_mapping")
        if not mapping or record.get("candidate_ir") is None:
            return kind, {"record_id": record["record_id"], "outcome": "unknown", "reason": "missing_mapping", "wall_seconds": 0.0}
        reply = run_bounded(
            "v6_region",
            {"reference": record["reference_ir"], "candidate": record["candidate_ir"], "mapping": mapping, "seconds": 30, "config": config},
            30,
        )
        proof = reply.get("value")
        outcome, reason, replay_ok, oracle_ok = "unknown", reply.get("error", "unresolved"), False, None
        if proof and proof.get("profile", {}).get("feasible_projected") in {"true", "false"}:
            aud = run_bounded("region_audit", {"record": record, "proof": proof}, 65).get("value")
            if aud and (not aud["replay"] or aud["agreement"] is False):
                raise ValueError(f"Region soundness contradiction on {record['record_id']}")
            replay_ok = bool(aud and aud["replay"] is True)
            oracle_ok = aud["agreement"] if aud else None
            if replay_ok and oracle_ok is True:
                outcome = proof["profile"]["feasible_projected"]
                reason = "checked_region"
        return kind, {
            "record_id": record["record_id"],
            "outcome": outcome,
            "reason": reason,
            "replay_passed": replay_ok,
            "oracle_agreement": oracle_ok,
            "wall_seconds": perf_counter() - t0,
        }

    if kind == "orsmt_supplied_region":
        mapping = record.get("supplied_mapping")
        if not mapping or record.get("candidate_ir") is None:
            return kind, {"record_id": record["record_id"], "outcome": "unknown", "reason": "missing_mapping", "wall_seconds": 0.0}
        reply = run_bounded(
            "orsmt_supplied_region",
            {"reference": record["reference_ir"], "candidate": record["candidate_ir"], "mapping": mapping},
            30,
        )
        val = reply.get("value") or {"outcome": "unknown", "reason": reply.get("error")}
        return kind, {
            "record_id": record["record_id"],
            "outcome": val.get("outcome", "unknown"),
            "reason": val.get("reason", "native_orsmt_region"),
            "wall_seconds": perf_counter() - t0,
        }

    if kind in ("orsmt_native", "orsmt_mappings_p1"):
        norm = fresh_v6_run.normalized_record(record, "discovery")
        reply = run_bounded(
            "orsmt_discovery",
            {"record": norm, "method": kind, "config": config},
            120,
        )
        row = reply.get("value") or abstain(result(norm, kind, "discovery"), reply["error"])
        if kind == "orsmt_mappings_p1":
            row = audit_exact_decision(norm, row, require_oracle_true=True)
        out = _slim_decision(row)
        out["wall_seconds"] = perf_counter() - t0
        return kind, out

    raise ValueError(f"Unknown Bench4Opt task kind: {kind}")


def run_module2_bench4opt(workers: int, config: dict) -> dict:
    mod_dir = OUT_DIR / "bench4opt_unified"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 2 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    from src.experiment.fresh.analysis import classification, label_for
    from src.experiment.fresh.collection import attach_gold
    from src.experiment.fresh.recent_baselines import check_orsmt

    gold_sha = file_sha256(V7_ROOT / "natural_gold.json")
    assert gold_sha == V7_GOLD_SHA256, f"Bench4Opt gold hash mismatch: {gold_sha}"
    orsmt_info = check_orsmt()
    records = attach_gold(json.loads((V7_ROOT / "natural.json").read_text(encoding="utf-8"))["records"], V7_ROOT, required=True)
    assert len(records) == 48, f"Expected 48 Bench4Opt records, got {len(records)}"
    by_id = {r["record_id"]: r for r in records}

    print(f"[{stamp()}] Module 2: Running unified ReformMatch-Struct & ORSMT on 48 Bench4Opt outputs...", flush=True)
    kinds = (
        "struct_supplied",
        "struct_region",
        "orsmt_supplied_region",
        "orsmt_native",
        "orsmt_mappings_p1",
        "struct_discovery",
    )
    collected = {}
    for kind in kinds:
        out_path = mod_dir / f"{kind}.json"
        if out_path.exists():
            collected[kind] = json.loads(out_path.read_text(encoding="utf-8"))
            continue
        tasks = [(kind, r, config, str(V7_ROOT)) for r in records]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_eval_bench4opt_task, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                _, res = fut.result()
                rows.append(res)
                if idx % 16 == 0 or idx == len(tasks):
                    print(f"[{stamp()}]   bench4opt {kind}: {idx}/{len(tasks)}", flush=True)
        rows.sort(key=lambda r: r["record_id"])
        write_json(out_path, rows)
        collected[kind] = rows

    # Compute exact unified metrics
    sup_labels = [label_for(r, "supplied") for r in records]
    reg_labels = [{"true": True, "false": False}.get(r["gold"]["profile"]["feasible_projected"]) for r in records]

    def _cls(rows_list, is_region=False):
        m = {r["record_id"]: r for r in rows_list}
        if is_region:
            verdicts = [{"true": "certified", "false": "disproved"}.get(m[r["record_id"]]["outcome"], "unknown") for r in records]
            res = classification(reg_labels, verdicts)
        else:
            verdicts = [m[r["record_id"]]["verdict"] for r in records]
            res = classification(sup_labels, verdicts)
        times = [m[r["record_id"]].get("elapsed_seconds", m[r["record_id"]].get("wall_seconds", 0.0)) for r in records]
        res["median_seconds"] = median(times) if times else None
        return res

    def _disc_summary(rows_list):
        m = {r["record_id"]: r for r in rows_list}
        eq_ids = [r["record_id"] for r in records if label_for(r, "supplied") is True]
        flt_ids = [r["record_id"] for r in records if label_for(r, "supplied") is False]
        eq_cert = sum(1 for rid in eq_ids if m[rid]["verdict"] == "certified")
        eq_disp = sum(1 for rid in eq_ids if m[rid]["verdict"] == "disproved")
        flt_cert = sum(1 for rid in flt_ids if m[rid]["verdict"] == "certified")
        flt_disp = sum(1 for rid in flt_ids if m[rid]["verdict"] == "disproved")
        cert_t = [
            m[rid].get("first_certificate_seconds") or m[rid].get("elapsed_seconds") or m[rid].get("wall_seconds")
            for rid in eq_ids if m[rid]["verdict"] == "certified"
        ]
        cert_t = [t for t in cert_t if t is not None]
        return {
            "eq_pairs": len(eq_ids),
            "faulty_pairs": len(flt_ids),
            "eq_certified": eq_cert,
            "eq_coverage": eq_cert / len(eq_ids),
            "eq_false_disproved": eq_disp,
            "faulty_false_certified": flt_cert,
            "faulty_far": flt_cert / len(flt_ids),
            "faulty_disproved": flt_disp,
            "median_eq_cert_seconds": median(cert_t) if cert_t else None,
        }

    # Include verified v7 natural companion baselines (same VM, same 48 records)
    v7_nat_companion = {}
    v7_dec_path = V7_ROOT / "confirmation/natural/decisions.json"
    if v7_dec_path.exists():
        v7_decs = json.loads(v7_dec_path.read_text(encoding="utf-8"))
        for mname in ("basic_checker", "reformmatch_v5", "reformmatch_v7", "sover_native", "sover_shared_v7", "equivamap_native", "equivamap_shared_v7", "hybrid_gpt_oss"):
            drows = [d for d in v7_decs if d["method"] == mname and d["task"] == "discovery"]
            srows = [d for d in v7_decs if d["method"] == mname and d["task"] == "supplied"]
            v7_nat_companion[mname] = {
                "discovery": _disc_summary(drows) if len(drows) == 48 else None,
                "supplied": _cls(srows, is_region=False) if len(srows) == 48 else None,
            }

    summary = {
        "module": "bench4opt_unified",
        "completed_utc": stamp(),
        "cohort_records": len(records),
        "unique_ancestors": len({r["ancestor_id"] for r in records}),
        "gold_sha256": gold_sha,
        "orsmt_upstream": orsmt_info,
        "supplied_full_equivalence": {
            "reformmatch_structural": _cls(collected["struct_supplied"], is_region=False),
        },
        "supplied_projected_feasibility": {
            "reformmatch_structural_region": _cls(collected["struct_region"], is_region=True),
            "orsmt_supplied_region": _cls(collected["orsmt_supplied_region"], is_region=True),
        },
        "discovery": {
            "reformmatch_structural": _disc_summary(collected["struct_discovery"]),
            "orsmt_native": _disc_summary(collected["orsmt_native"]),
            "orsmt_mappings_p1": _disc_summary(collected["orsmt_mappings_p1"]),
        },
        "v7_same_vm_companions": v7_nat_companion,
    }
    write_json(summary_path, summary)
    print(
        f"[{stamp()}] Module 2 DONE: Struct disc={summary['discovery']['reformmatch_structural']['eq_certified']}/21 "
        f"(FAR={summary['discovery']['reformmatch_structural']['faulty_false_certified']}/27), "
        f"ORSMT region tp={summary['supplied_projected_feasibility']['orsmt_supplied_region']['tp']}/23 "
        f"tn={summary['supplied_projected_feasibility']['orsmt_supplied_region']['tn']}/25, "
        f"Struct region tp={summary['supplied_projected_feasibility']['reformmatch_structural_region']['tp']}/23 "
        f"tn={summary['supplied_projected_feasibility']['reformmatch_structural_region']['tn']}/25",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Module 3: EquivaFormulation (ICML 2025 third-party benchmark, ALL 240 instances)
# ---------------------------------------------------------------------------
def _num_str(val) -> str:
    s = str(val).strip().lower()
    if s in {"-inf", "-infinity"}:
        return "-inf"
    if s in {"inf", "+inf", "infinity", "+infinity"}:
        return "inf"
    fv = float(val)
    f = Q(str(fv)).limit_denominator(10**6)
    return str(f) if abs(float(f) - fv) <= 1e-9 * max(1.0, abs(fv)) else str(Q(fv))


def _canonical_to_v8_ir(ir) -> dict:
    from src.benchmark.verified_evaluation import ir_to_dict

    d = ir_to_dict(ir)
    return {
        "problem_name": d.get("problem_name", "model"),
        "variables": {
            name: {
                "var_type": v["var_type"],
                "lower_bound": _num_str(v["lower_bound"]),
                "upper_bound": _num_str(v["upper_bound"]),
            }
            for name, v in d["variables"].items()
        },
        "constraints": [
            {
                "name": c["name"],
                "coeffs": {k: _num_str(val) for k, val in c["coeffs"].items()},
                "constant": _num_str(c["constant"]),
                "sense": c["sense"],
            }
            for c in d["constraints"]
        ],
        "objective_sense": d["objective_sense"],
        "objective_coeffs": {k: _num_str(val) for k, val in d["objective_coeffs"].items()},
        "objective_constant": _num_str(d.get("objective_constant", 0.0)),
    }


def _anonymize_ir(ir: dict, seed: str) -> dict:
    res = deepcopy(ir)
    names = {n: "q" + sha256(f"{seed}:{n}".encode()).hexdigest()[:12] for n in sorted(ir["variables"])}
    res["variables"] = {names[n]: v for n, v in ir["variables"].items()}
    res["objective_coeffs"] = {names[n]: v for n, v in ir["objective_coeffs"].items()}
    res["constraints"] = [
        {**c, "name": f"row_{i}", "coeffs": {names[n]: v for n, v in c["coeffs"].items()}}
        for i, c in enumerate(ir["constraints"])
    ]
    return res


def build_equivaformulation_dataset(cache_path: Path) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from src.benchmark.equivaformulation import EQUIVALENT_SUFFIXES, TRANSFORMATION_NAME, lp_to_canonical_ir
    from src.equiceval.precheck import FeasStatus, ModelPreChecker

    actual_sha = file_sha256(EQUIVA_ZIP)
    assert actual_sha == EQUIVA_ZIP_SHA256, f"EquivaFormulation.zip SHA-256 mismatch: {actual_sha}"

    zf = zipfile.ZipFile(EQUIVA_ZIP)
    names = [n for n in zf.namelist() if not n.startswith("__MACOSX") and n.endswith("/model.lp")]
    by_inst = defaultdict(dict)
    for n in names:
        parts = n.split("/")
        if len(parts) == 4:
            by_inst[parts[1]][parts[2].rsplit("_", 1)[-1]] = n

    checker = ModelPreChecker(solver_time_limit=2.0)
    funnel = {
        "zip_sha256": actual_sha,
        "total_instances_in_zip": len(by_inst),
        "missing_reference_c": 0,
        "reference_parse_error": 0,
        "reference_infeasible_or_unknown": 0,
        "admitted_instances": 0,
        "admitted_milp_instances": 0,
        "admitted_lp_instances": 0,
        "candidate_parse_errors": 0,
        "admitted_pairs": 0,
        "admitted_pub_equivalent_pairs": 0,
        "admitted_pub_nonequivalent_pairs": 0,
    }
    records = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for inst in sorted(by_inst):
            if "c" not in by_inst[inst]:
                funnel["missing_reference_c"] += 1
                continue
            pc = tdp / f"{inst}_c.lp"
            pc.write_bytes(zf.read(by_inst[inst]["c"]))
            try:
                ref_canon = lp_to_canonical_ir(pc, f"eq_{inst}_c")
            except Exception:
                funnel["reference_parse_error"] += 1
                continue
            feas, _, _ = checker.check_feasibility(ref_canon)
            if feas != FeasStatus.FEASIBLE:
                funnel["reference_infeasible_or_unknown"] += 1
                continue
            ref_v8 = _canonical_to_v8_ir(ref_canon)
            is_milp = any(v["var_type"] in {"integer", "binary"} for v in ref_v8["variables"].values())
            funnel["admitted_instances"] += 1
            if is_milp:
                funnel["admitted_milp_instances"] += 1
            else:
                funnel["admitted_lp_instances"] += 1

            for suf in ("d", "e", "f", "g", "h", "i", "j", "k", "l"):
                if suf not in by_inst[inst]:
                    continue
                ps = tdp / f"{inst}_{suf}.lp"
                ps.write_bytes(zf.read(by_inst[inst][suf]))
                try:
                    cand_canon = lp_to_canonical_ir(ps, f"eq_{inst}_{suf}")
                except Exception:
                    funnel["candidate_parse_errors"] += 1
                    continue
                cand_v8 = _canonical_to_v8_ir(cand_canon)
                pub_eq = suf in EQUIVALENT_SUFFIXES
                records.append({
                    "record_id": f"equiva:{inst}:{suf}",
                    "instance_id": inst,
                    "suffix": suf,
                    "transformation": TRANSFORMATION_NAME[suf],
                    "published_equivalent": pub_eq,
                    "is_milp": is_milp,
                    "n_ref_vars": len(ref_v8["variables"]),
                    "n_cand_vars": len(cand_v8["variables"]),
                    "reference_ir": ref_v8,
                    "candidate_ir": cand_v8,
                })
                funnel["admitted_pairs"] += 1
                if pub_eq:
                    funnel["admitted_pub_equivalent_pairs"] += 1
                else:
                    funnel["admitted_pub_nonequivalent_pairs"] += 1

    payload = {"funnel": funnel, "records": records}
    write_json(cache_path, payload)
    return payload


def _run_equiva_chunk_in_worker(mode: str, arm: str, records: list[dict], config: dict, struct_budget: int) -> list[dict]:
    """Execute a 40-pair EquivaFormulation chunk inside a single bounded worker."""
    from src.experiment.fresh import recent_baselines
    from src.experiment.fresh.deadlines import PhaseTimeout, deadline
    from src.experiment.fresh.results import abstain, result
    from tools import reformmatch_structure
    from tools.reformmatch_next import run as v7_run

    out_rows = []
    for rec in records:
        cand_ir = _anonymize_ir(rec["candidate_ir"], f"eq_opaque:{rec['record_id']}") if mode == "opaque" else rec["candidate_ir"]
        pair = {"record_id": rec["record_id"], "reference_ir": rec["reference_ir"], "candidate_ir": cand_ir}
        t0 = perf_counter()
        if arm == "reformmatch_structural":
            try:
                with deadline(struct_budget + 2.0):
                    row = reformmatch_structure.evaluate(
                        pair, task="discovery", budget_seconds=struct_budget, config=config, study=None
                    )
            except PhaseTimeout:
                row = abstain(result(pair, arm, "discovery"), "pair_time_limit")
            if row.get("verdict") == "certified":
                try:
                    with deadline(10.0):
                        ev = v7_run.assessment(pair, row["proof"])
                except PhaseTimeout:
                    ev = None
                if ev is not None and (not ev["replay"] or ev["agreement"] is False):
                    raise ValueError(f"SOUNDNESS CONTRADICTION on {pair['record_id']} ({arm}): {ev}")
                if ev is not None:
                    row["replay_passed"] = True
                    row["oracle_agreement"] = ev["agreement"]
                else:
                    from tools.reformmatch_next import verifier as v7_verifier
                    if not v7_verifier.replay(pair["reference_ir"], pair["candidate_ir"], row["proof"]):
                        raise ValueError(f"REPLAY FAILED on {pair['record_id']} ({arm})")
                    row["replay_passed"] = True
                    row["oracle_agreement"] = None
        elif arm in ("orsmt_native", "orsmt_mappings_p1"):
            try:
                with deadline(10.0):
                    row = recent_baselines.evaluate(pair, arm, seconds=120, settings=config)
            except PhaseTimeout:
                row = abstain(result(pair, arm, "discovery"), "pair_time_limit")
            if arm == "orsmt_mappings_p1" and row.get("verdict") == "certified":
                try:
                    with deadline(10.0):
                        ev = v7_run.assessment(pair, row["proof"])
                except PhaseTimeout:
                    ev = None
                if ev is not None and (not ev["replay"] or ev["agreement"] is False):
                    raise ValueError(f"SOUNDNESS CONTRADICTION on {pair['record_id']} ({arm}): {ev}")
                if ev is not None:
                    row["replay_passed"] = True
                    row["oracle_agreement"] = ev["agreement"]
                else:
                    from tools.reformmatch_next import verifier as v7_verifier
                    if not v7_verifier.replay(pair["reference_ir"], pair["candidate_ir"], row["proof"]):
                        raise ValueError(f"REPLAY FAILED on {pair['record_id']} ({arm})")
                    row["replay_passed"] = True
                    row["oracle_agreement"] = None
        else:
            raise ValueError(f"Unknown EquivaFormulation arm: {arm}")
        slim = _slim_decision(row)
        slim["wall_seconds"] = perf_counter() - t0
        slim["suffix"] = rec["suffix"]
        slim["instance_id"] = rec["instance_id"]
        slim["published_equivalent"] = rec["published_equivalent"]
        slim["is_milp"] = rec["is_milp"]
        out_rows.append(slim)
    return out_rows


def _eval_equiva_chunk(payload):
    mode, arm, records, config, struct_budget = payload
    chunk_seconds = max(25, len(records) * (struct_budget + 3))
    reply = run_bounded(
        "equiva_chunk",
        {"mode": mode, "arm": arm, "records": records, "config": config, "struct_budget": struct_budget},
        chunk_seconds,
    )
    if "value" in reply and reply["value"] is not None:
        return reply["value"]
    # Fallback: if a chunk ever hit wall/CPU/memory cap, evaluate per-pair with tight cap
    from src.experiment.fresh.results import abstain, result
    fallback_rows = []
    for rec in records:
        r2 = run_bounded(
            "equiva_chunk",
            {"mode": mode, "arm": arm, "records": [rec], "config": config, "struct_budget": struct_budget},
            max(6, struct_budget + 3),
        )
        if "value" in r2 and r2["value"]:
            fallback_rows.extend(r2["value"])
        else:
            row = abstain(result({"record_id": rec["record_id"]}, arm, "discovery"), r2.get("error", "chunk_failed"))
            slim = _slim_decision(row)
            slim.update(suffix=rec["suffix"], instance_id=rec["instance_id"],
                        published_equivalent=rec["published_equivalent"], is_milp=rec["is_milp"])
            fallback_rows.append(slim)
    return fallback_rows


def run_module3_equivaformulation(workers: int, config: dict, struct_budget: int = 3) -> dict:
    mod_dir = OUT_DIR / "equivaformulation"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 3 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"[{stamp()}] Module 3: Building EquivaFormulation raw-.lp dataset from pinned ZIP...", flush=True)
    ds = build_equivaformulation_dataset(mod_dir / "dataset.json")
    records = ds["records"]
    funnel = ds["funnel"]
    print(
        f"[{stamp()}]   Admitted {funnel['admitted_instances']}/{funnel['total_instances_in_zip']} instances "
        f"({funnel['admitted_milp_instances']} MILP, {funnel['admitted_lp_instances']} LP), "
        f"{funnel['admitted_pairs']} pairs ({funnel['admitted_pub_equivalent_pairs']} pub-eq, "
        f"{funnel['admitted_pub_nonequivalent_pairs']} pub-neq).",
        flush=True,
    )

    runs_spec = (
        ("published", "reformmatch_structural"),
        ("opaque", "reformmatch_structural"),
        ("published", "orsmt_native"),
        ("opaque", "orsmt_native"),
        ("published", "orsmt_mappings_p1"),
        ("opaque", "orsmt_mappings_p1"),
    )
    results = {}
    chunk_size = 8
    for mode, arm in runs_spec:
        key = f"{arm}_{mode}"
        out_path = mod_dir / f"{key}.json"
        if out_path.exists():
            rows = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            print(f"[{stamp()}]   Running EquivaFormulation {key} on {len(records)} pairs (workers={workers}, chunk={chunk_size})...", flush=True)
            chunks = [records[i:i + chunk_size] for i in range(0, len(records), chunk_size)]
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_equiva_chunk, (mode, arm, ch, config, struct_budget)) for ch in chunks]
                done_pairs = 0
                next_log = 400
                for fut in as_completed(futs):
                    part = fut.result()
                    rows.extend(part)
                    done_pairs += len(part)
                    if done_pairs >= next_log or done_pairs == len(records):
                        print(f"[{stamp()}]     {key}: {done_pairs}/{len(records)}", flush=True)
                        next_log += 400
            rows.sort(key=lambda r: r["record_id"])
            write_json(out_path, rows)

        by_suffix = {}
        for suf in ("d", "e", "f", "g", "h", "i", "j", "k", "l"):
            sub = [r for r in rows if r["suffix"] == suf]
            vc = Counter(r["verdict"] for r in sub)
            cert_rows = [r for r in sub if r["verdict"] == "certified"]
            by_suffix[suf] = {
                "pairs": len(sub),
                "certified": vc.get("certified", 0),
                "disproved": vc.get("disproved", 0),
                "unknown": vc.get("unknown", 0),
                "replay_passed": sum(1 for r in cert_rows if r.get("replay_passed")),
                "oracle_true": sum(1 for r in cert_rows if r.get("oracle_agreement") is True),
                "oracle_false": sum(1 for r in cert_rows if r.get("oracle_agreement") is False),
            }
        pub_eq = [r for r in rows if r["published_equivalent"]]
        pub_neq = [r for r in rows if not r["published_equivalent"]]
        cert_eq = [r for r in pub_eq if r["verdict"] == "certified"]
        cert_neq = [r for r in pub_neq if r["verdict"] == "certified"]
        cert_t = [
            r.get("first_certificate_seconds") or r.get("elapsed_seconds") or r.get("wall_seconds")
            for r in cert_eq
        ]
        cert_t = [t for t in cert_t if t is not None]
        results[key] = {
            "mode": mode,
            "method": arm,
            "pairs": len(rows),
            "pub_eq_pairs": len(pub_eq),
            "pub_eq_certified": len(cert_eq),
            "pub_eq_coverage": len(cert_eq) / len(pub_eq) if pub_eq else 0.0,
            "pub_eq_disproved": sum(1 for r in pub_eq if r["verdict"] == "disproved"),
            "pub_neq_pairs": len(pub_neq),
            "pub_neq_certified_total": len(cert_neq),
            "pub_neq_certified_oracle_verified_redundant": sum(1 for r in cert_neq if r.get("oracle_agreement") is True),
            "pub_neq_certified_j_k": sum(1 for r in cert_neq if r["suffix"] in {"j", "k"}),
            "pub_neq_disproved": sum(1 for r in pub_neq if r["verdict"] == "disproved"),
            "all_certified_replay_passed": sum(1 for r in rows if r["verdict"] == "certified" and r.get("replay_passed")),
            "all_certified_total": sum(1 for r in rows if r["verdict"] == "certified"),
            "all_oracle_contradictions": sum(1 for r in rows if r.get("oracle_agreement") is False),
            "median_cert_seconds": median(cert_t) if cert_t else None,
            "by_suffix": by_suffix,
        }
        print(
            f"[{stamp()}]   {key} DONE: pub_eq_cert={results[key]['pub_eq_certified']}/{len(pub_eq)} "
            f"({100*results[key]['pub_eq_coverage']:.1f}%), pub_neq_j_k_cert={results[key]['pub_neq_certified_j_k']}, "
            f"pub_neq_l_cert={by_suffix['l']['certified']} (oracle_true={by_suffix['l']['oracle_true']}), "
            f"pub_eq_disp={results[key]['pub_eq_disproved']}, med={results[key]['median_cert_seconds']}",
            flush=True,
        )

    summary = {
        "module": "equivaformulation",
        "completed_utc": stamp(),
        "struct_budget_seconds": struct_budget,
        "funnel": funnel,
        "results": results,
    }
    write_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Module 4: Scalability Stress-Test (n=6..48) + 4 Timeout Root-Cause Traces
# ---------------------------------------------------------------------------
def _make_scaled_reference(family: str, rows: int, cols: int, seed_str: str):
    from src.experiment.fresh import design

    rng = random.Random(seed_str)
    binary = family in {"assignment", "knapsack_covering"}
    discrete = binary or family in {"production", "transportation"}
    kind = "binary" if binary else "integer" if discrete else "continuous"

    axes = [(i, j) for i in range(rows) for j in range(cols)]
    name = lambda i, j: f"x_{i}_{j}"
    anchor = {name(i, j): Q(int(j == i % cols) if binary else rng.randint(1, 3)) for i, j in axes}
    variables = {
        n: design.variable(kind, 0, 1 if binary else int(val) + rng.randint(1, 4))
        for n, val in anchor.items()
    }
    constraints = []

    def add(coefficients, sense, slack=0):
        if coefficients:
            constant = -sum(val * anchor[n] for n, val in coefficients.items()) - slack
            constraints.append(design.row(coefficients, constant, sense, f"row_{len(constraints)}"))

    for i in range(rows):
        support = [name(i, j) for a, j in axes if a == i]
        if family == "assignment":
            add(dict.fromkeys(support, 1), "==")
        elif family in {"blending", "transportation"}:
            add(dict.fromkeys(support, 1), "<=", rng.randint(0, 2))
        elif family == "production":
            add(dict.fromkeys(support, -1), "<=", rng.randint(0, 1))
        else:
            add(dict.fromkeys(support, -1), "<=")
    for j in range(cols):
        support = [name(i, j) for i, b in axes if b == j]
        if family in {"blending", "transportation"}:
            add(dict.fromkeys(support, 1), "==")
        else:
            add({n: rng.randint(1, 3) for n in support}, "<=", rng.randint(0, 2))
    if family in {"blending", "knapsack_covering", "production"}:
        add({n: rng.randint(1, 5) for n in variables}, "<=", rng.randint(0, 5))

    cost = {n: rng.randint(1, 12) for n in variables}
    return design.model(variables, constraints, cost, f"scale_{family}_{rows}x{cols}"), anchor


def _build_scalability_pairs() -> list[dict]:
    from src.experiment.fresh import design
    from tools.reformmatch_structural import data as v8_data

    # Exact grid shapes hitting n_vars in {6, 12, 18, 24, 30, 36, 40, 48}
    grids = [
        (6, 3, 2),
        (12, 4, 3),
        (18, 6, 3),
        (24, 6, 4),
        (30, 6, 5),
        (36, 6, 6),
        (40, 8, 5),
        (48, 8, 6),
    ]
    families = ("blending", "production", "transportation", "assignment", "knapsack_covering")
    pairs = []
    for n_vars, rows, cols in grids:
        for f_idx, fam in enumerate(families):
            rel = "coordinate_affine" if f_idx % 2 == 0 else "continuous_projection"
            seed_str = f"phase2a:scale:{n_vars}:{fam}:{rel}"
            ref, anchor = _make_scaled_reference(fam, rows, cols, seed_str)
            pos, _, mapping = design.transformed(ref, rel, anchor)
            ref_names = v8_data.aliases(ref, seed_str + ":ref")
            cand_names = v8_data.aliases(pos, seed_str + ":cand")
            ref_obf = v8_data.substitute_name(ref, ref_names, random.Random(seed_str + ":ord:ref"))
            cand_rw = v8_data.rewrite(pos, seed_str + ":rw")
            cand_obf = v8_data.substitute_name(cand_rw, cand_names, random.Random(seed_str + ":ord:cand"))
            pairs.append({
                "record_id": f"scale:n{n_vars}:{fam}:{rel}",
                "n_vars": n_vars,
                "n_cand_vars": len(cand_obf["variables"]),
                "family": fam,
                "relation": rel,
                "reference_ir": ref_obf,
                "candidate_ir": cand_obf,
            })
    return pairs


def _eval_scale_pair(payload):
    rec, config, budget = payload
    from src.experiment.fresh.results import abstain, result

    t0 = perf_counter()
    reply = run_bounded(
        "struct_eval",
        {"record": rec, "task": "discovery", "budget_seconds": budget, "config": config, "study": None},
        budget,
    )
    wall = perf_counter() - t0
    row = reply.get("value") or abstain(result(rec, "reformmatch_structural", "discovery"), reply["error"])
    # Check solver-free replay (exact, solver-free, fast even at n=40)
    if row.get("verdict") == "certified":
        from tools.reformmatch_next import verifier as v7_verifier
        ok = v7_verifier.replay(rec["reference_ir"], rec["candidate_ir"], row["proof"])
        if not ok:
            raise ValueError(f"Scalability replay FAILED on {rec['record_id']}")
        row["replay_passed"] = True
    slim = _slim_decision(row)
    slim.update(n_vars=rec["n_vars"], n_cand_vars=rec["n_cand_vars"], family=rec["family"], relation=rec["relation"], wall_seconds=wall)
    return slim


def _trace_structural_phases(record: dict, config: dict, budget_seconds: float) -> dict:
    """Instrument structural alignment phases on the 4 v8 worker_wall_clock_limit cases."""
    from src.experiment.fresh import exact, method, search
    from src.utils.solver_wrapper import QueryBudget
    from tools import reformmatch_structure
    from tools.reformmatch_next import verifier as v7_verifier

    ref = exact.ir_from_dict(record["reference_ir"])
    cand = exact.ir_from_dict(record["candidate_ir"])
    trace = {
        "record_id": record["record_id"],
        "n_ref": len(ref.variables),
        "n_cand": len(cand.variables),
        "n_ref_rows": len(ref.constraints),
        "n_cand_rows": len(cand.constraints),
        "phases": [],
    }
    t0 = perf_counter()
    cand_proj = reformmatch_structure.remove_auxiliaries(cand, config, 4.0)
    trace["phases"].append({"phase": "remove_auxiliaries", "seconds": perf_counter() - t0, "cand_vars_after": len(cand_proj.variables)})

    t0 = perf_counter()
    opts = reformmatch_structure.atoms(ref, cand_proj, config)
    atom_counts = {k: len(v) for k, v in opts.items()} if opts else {}
    trace["phases"].append({
        "phase": "atoms",
        "seconds": perf_counter() - t0,
        "total_atoms": sum(atom_counts.values()),
        "max_atoms_per_var": max(atom_counts.values()) if atom_counts else 0,
    })

    for modulo, lim in ((False, 10.0), (True, 12.0)):
        t0 = perf_counter()
        found = []
        for m in reformmatch_structure.aligned(ref, cand, config, seconds=lim, maximum=4, modulo_equalities=modulo):
            found.append(m)
        trace["phases"].append({
            "phase": f"aligned_modulo_{modulo}",
            "budget_s": lim,
            "seconds": perf_counter() - t0,
            "proposals_yielded": len(found),
        })

    # Measure CEGIS fallback verification cost on a 20s probe
    t0 = perf_counter()
    budget = QueryBudget(min(20.0, budget_seconds))
    ev = v7_verifier.Verifier()
    hyps = 0
    cegis_stop = "completed"
    try:
        for mapping in v7_verifier.proposals(ref, cand, "G1", True, budget, 50, config):
            if budget.remaining <= 0:
                cegis_stop = "budget_exhausted"
                break
            hyps += 1
            try:
                proof = ev.verify(record["reference_ir"], record["candidate_ir"], mapping, budget, settings=config)
                if proof["verdict"] == "certified":
                    trace["cegis_probe_certified"] = True
                    cegis_stop = "certified"
                    break
            except exact.Incomplete as exc:
                cegis_stop = str(exc)
    except exact.Incomplete as exc:
        cegis_stop = str(exc)
    trace["phases"].append({
        "phase": "cegis_fallback_probe",
        "budget_s": 20.0,
        "seconds": perf_counter() - t0,
        "hypotheses_tested": hyps,
        "solver_calls": len(budget.calls),
        "stop_reason": cegis_stop,
    })
    return trace


def run_module4_scalability_and_timeouts(workers: int, config: dict) -> dict:
    mod_dir = OUT_DIR / "scalability_and_timeouts"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 4 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"[{stamp()}] Module 4a: Running scalability stress-test (n=6..48, 40 opaque+rewritten pairs, 60s budget)...", flush=True)
    scale_pairs = _build_scalability_pairs()
    scale_path = mod_dir / "scalability.json"
    if scale_path.exists():
        scale_rows = json.loads(scale_path.read_text(encoding="utf-8"))
    else:
        scale_rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_eval_scale_pair, (p, config, 60)) for p in scale_pairs]
            for idx, fut in enumerate(as_completed(futs), 1):
                scale_rows.append(fut.result())
                if idx % 10 == 0 or idx == len(scale_pairs):
                    print(f"[{stamp()}]   scalability: {idx}/{len(scale_pairs)}", flush=True)
        scale_rows.sort(key=lambda r: (r["n_vars"], r["record_id"]))
        write_json(scale_path, scale_rows)

    by_size = {}
    for n_vars in sorted({r["n_vars"] for r in scale_rows}):
        sub = [r for r in scale_rows if r["n_vars"] == n_vars]
        cert = [r for r in sub if r["verdict"] == "certified"]
        ct = [r.get("first_certificate_seconds") or r.get("elapsed_seconds") or r["wall_seconds"] for r in cert]
        by_size[str(n_vars)] = {
            "n_vars": n_vars,
            "pairs": len(sub),
            "certified": len(cert),
            "coverage": len(cert) / len(sub),
            "median_cert_seconds": median(ct) if ct else None,
            "max_cert_seconds": max(ct) if ct else None,
            "reasons": dict(Counter(r.get("reason") for r in sub if r["verdict"] != "certified")),
        }

    print(f"[{stamp()}] Module 4b: Tracing 4 v8 worker_wall_clock_limit cases...", flush=True)
    timeout_ids = {
        "structural:20261203:test:assignment:5:sparse_affine:positive",
        "structural:20261203:test:assignment:17:sparse_affine:positive",
        "structural:20261203:test:network:18:integer_projection:positive",
        "structural:20261203:test:transportation:13:continuous_projection:positive",
    }
    v8_recs = {r["record_id"]: r for r in json.loads((V8_ROOT / "test/controlled.json").read_text(encoding="utf-8"))["records"]}
    traces = []
    for rid in sorted(timeout_ids):
        rec = v8_recs[rid]
        reply = run_bounded("timeout_trace", {"record": rec, "config": config, "budget_seconds": 120}, 90)
        traces.append(reply.get("value") or {"record_id": rid, "error": reply.get("error")})
    write_json(mod_dir / "timeout_traces.json", traces)

    summary = {
        "module": "scalability_and_timeouts",
        "completed_utc": stamp(),
        "scalability_budget_seconds": 60,
        "scalability_by_size": by_size,
        "timeout_traces": traces,
    }
    write_json(summary_path, summary)
    print(f"[{stamp()}] Module 4 DONE.", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--equiva-workers", type=int, default=6)
    parser.add_argument("--equiva-budget", type=int, default=3)
    parser.add_argument("--modules", nargs="*", default=["1", "2", "3", "4"])
    args = parser.parse_args()

    from tools.reformmatch_structural import study as v8_study

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = v8_study.settings(V8_ROOT)

    started = perf_counter()
    combined = {
        "started_utc": stamp(),
        "workers": args.workers,
        "equiva_workers": args.equiva_workers,
        "runner_sha256": file_sha256(Path(__file__)),
        "v8_freeze_sha256": file_sha256(V8_ROOT / "freeze.json"),
        "modules": {},
    }
    if "1" in args.modules:
        combined["modules"]["v8_native_fairness"] = run_module1_v8_native(args.workers, config)
    if "2" in args.modules:
        combined["modules"]["bench4opt_unified"] = run_module2_bench4opt(args.workers, config)
    if "3" in args.modules:
        combined["modules"]["equivaformulation"] = run_module3_equivaformulation(args.equiva_workers, config, struct_budget=args.equiva_budget)
    if "4" in args.modules:
        combined["modules"]["scalability_and_timeouts"] = run_module4_scalability_and_timeouts(args.workers, config)

    combined["completed_utc"] = stamp()
    combined["total_wall_seconds"] = round(perf_counter() - started, 2)
    write_json(OUT_DIR / "summary.json", combined)
    print(f"[{stamp()}] ALL PHASE 2A MODULES COMPLETED in {combined['total_wall_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()
