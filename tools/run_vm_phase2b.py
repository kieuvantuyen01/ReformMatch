"""Phase 2B paid-LLM confirmatory experiments on the c4-highcpu-8 VM.

Runs three strictly cost-bounded, SHA-256-tracked modules under the exact v8
bounded-worker protocol (spawn workers, 1 thread/solver, 4096 MiB RAM, 120s
budget, exact v8 verifier + solver-free replay + independent rational oracle):

  2B-1 (hybrid_rescue):
      True end-to-end 120s-budget ReformMatch-Hybrid (Stage 1: deterministic
      structural alignment prefix <=24s, which already certifies 104/120 at $0;
      Stage 2: LLM mapping proposer strictly on the 16 unresolved v8 pairs)
      evaluated with BOTH `openai.gpt-oss-120b-1:0` and `deepseek.v3.2`.
  2B-2 (paired_lexical_intervention):
      Exact paired within-problem causal intervention on the 60 readable v8
      positive pairs (`opaque=False`): replaces ONLY variable names with
      deterministic opaque hashes keeping all math identical, then re-runs
      ReformMatch-Struct ($0), SOVER + shared (GPT-OSS-120B), and
      EquivaMap + shared (GPT-OSS-120B).
  2B-3 (second_backbone_deepseek):
      2nd fast frontier LLM backbone (`deepseek.v3.2`, official AWS Bedrock
      us-east-1 rate $0.62/$1.85 per 1M tokens) on ALL 120 v8 positive pairs
      for SOVER + shared, EquivaMap + shared, plus offline-cache native
      verdicts (`sover_native`, `equivamap_native`) at $0 extra spend.

All live Bedrock requests pass through one flock-locked BudgetLedger with a
hard dollar cap (`--max-budget-usd`, default $12.00).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_key] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V8_ROOT = ROOT / "output/fresh_equiceval_v8"
OUT_DIR = V8_ROOT / "vm_phase2b"

# Official AWS Bedrock us-east-1 on-demand standard pricing (verified 2026-12-04)
PRICING = {
    "openai.gpt-oss-120b-1:0": {
        "model": "openai.gpt-oss-120b-1:0",
        "input_usd_per_million": 0.15,
        "output_usd_per_million": 0.60,
        "source": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json",
        "checked_date": "2026-12-04",
    },
    "deepseek.v3.2": {
        "model": "deepseek.v3.2",
        "input_usd_per_million": 0.62,
        "output_usd_per_million": 1.85,
        "source": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json",
        "checked_date": "2026-12-04",
    },
}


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
# Atomic multi-model BudgetLedger + Budgeted Bedrock Client
# ---------------------------------------------------------------------------
class Phase2BBudgetLedger:
    """Process-safe flock-locked spend ledger enforcing a hard USD ceiling."""

    def __init__(self, path: Path, max_usd: float):
        self.path = Path(path)
        self.max_usd = Decimal(str(max_usd))
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _transact(self, fn):
        lock_path = self.path.with_suffix(".lock")
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
            else:
                data = {"max_usd": str(self.max_usd), "total_usd": "0", "calls": 0, "by_model": {}, "by_module": {}}
            res = fn(data)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            return res

    def check_and_record(self, model_id: str, module: str, in_tok: int, out_tok: int) -> float:
        rates = PRICING[model_id]
        cost = (Decimal(in_tok) * Decimal(str(rates["input_usd_per_million"])) +
                Decimal(out_tok) * Decimal(str(rates["output_usd_per_million"]))) / Decimal(1_000_000)

        def update(data):
            cur = Decimal(data["total_usd"])
            nxt = cur + cost
            data["total_usd"] = str(nxt)
            data["calls"] = int(data["calls"]) + 1
            bm = data["by_model"].setdefault(model_id, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": "0"})
            bm["calls"] += 1
            bm["input_tokens"] += int(in_tok)
            bm["output_tokens"] += int(out_tok)
            bm["usd"] = str(Decimal(bm["usd"]) + cost)
            bmod = data["by_module"].setdefault(module, {"calls": 0, "usd": "0"})
            bmod["calls"] += 1
            bmod["usd"] = str(Decimal(bmod["usd"]) + cost)
            return float(cost)

        return self._transact(update)

    def assert_headroom(self, reserve_usd: float = 0.05) -> None:
        def check(data):
            cur = Decimal(data["total_usd"])
            if cur + Decimal(str(reserve_usd)) > self.max_usd:
                raise RuntimeError(f"PHASE2B_BUDGET_CAP_REACHED: spent=${cur:.4f} cap=${self.max_usd:.2f}")
        self._transact(check)

    def snapshot(self) -> dict:
        if not self.path.exists():
            return {"max_usd": str(self.max_usd), "total_usd": "0", "calls": 0, "by_model": {}, "by_module": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))


class BudgetedBedrockWrapper:
    """Drop-in Bedrock client wrapper enforcing Phase2BBudgetLedger cap."""

    def __init__(self, model_id: str, module: str, ledger_path: Path, max_usd: float, max_tokens: int = 4096):
        from src.llm.bedrock import BedrockClient

        self.model_name = model_id
        self.provider = "bedrock"
        self.temperature = 0.0
        self.top_p = 0.95
        self.max_tokens = max_tokens
        self.region_name = "us-east-1"
        self.technical_retries = 2
        self._module = module
        self._ledger = Phase2BBudgetLedger(ledger_path, max_usd)
        self._inner = BedrockClient(
            model_id=model_id,
            temperature=0.0,
            max_tokens=max_tokens,
            top_p=0.95,
            region_name="us-east-1",
            technical_retries=2,
        )

    def call(self, prompt: str):
        self._ledger.assert_headroom()
        resp = self._inner.call(prompt)
        self._ledger.check_and_record(self.model_name, self._module, resp.input_tokens, resp.output_tokens)
        return resp

    def call_messages(self, messages):
        self._ledger.assert_headroom()
        resp = self._inner.call_messages(messages)
        self._ledger.check_and_record(self.model_name, self._module, resp.input_tokens, resp.output_tokens)
        return resp


class OfflineNoSpendClient:
    def call(self, *args, **kwargs):
        raise RuntimeError("OFFLINE_CACHE_MISS")

    def call_messages(self, *args, **kwargs):
        raise RuntimeError("OFFLINE_CACHE_MISS")


# ---------------------------------------------------------------------------
# Helpers for model-specific configs & studies
# ---------------------------------------------------------------------------
def make_model_study_dir(base_dir: Path, model_id: str) -> Path:
    sdir = base_dir / ("study_" + model_id.replace(":", "_").replace(".", "_"))
    sdir.mkdir(parents=True, exist_ok=True)
    pfile = sdir / "pricing.json"
    if not pfile.exists():
        write_json(pfile, PRICING[model_id])
    return sdir


def config_for_model(base_config: dict, model_id: str) -> dict:
    cfg = deepcopy(base_config)
    cfg["llm"] = {**cfg["llm"], "model": model_id, "provider": "bedrock", "region": "us-east-1"}
    return cfg


def anonymize_pair_only_names(record: dict) -> dict:
    """Pure lexical perturbation: replace ONLY variable names with opaque hashes,
    preserving every coefficient, bound, constraint order, and row rewrite."""
    rec = deepcopy(record)
    seed = f"phase2b:paired_lex:{record['record_id']}"
    ref_map = {n: "q" + sha256(f"{seed}:ref:{n}".encode()).hexdigest()[:16] for n in sorted(rec["reference_ir"]["variables"])}
    cand_map = {n: "q" + sha256(f"{seed}:cand:{n}".encode()).hexdigest()[:16] for n in sorted(rec["candidate_ir"]["variables"])}

    def remap_ir(ir, vmap):
        out = deepcopy(ir)
        out["variables"] = {vmap[n]: spec for n, spec in ir["variables"].items()}
        out["objective_coeffs"] = {vmap[n]: a for n, a in ir["objective_coeffs"].items()}
        out["constraints"] = [
            {**row, "coeffs": {vmap[n]: a for n, a in row["coeffs"].items()}}
            for row in ir["constraints"]
        ]
        return out

    rec["reference_ir"] = remap_ir(rec["reference_ir"], ref_map)
    rec["candidate_ir"] = remap_ir(rec["candidate_ir"], cand_map)
    if rec.get("supplied_mapping") and rec["supplied_mapping"].get("expressions"):
        new_exprs = {}
        for rname, expr in rec["supplied_mapping"]["expressions"].items():
            new_exprs[ref_map[rname]] = {
                "coeffs": {cand_map[cn]: a for cn, a in expr["coeffs"].items()},
                "constant": expr["constant"],
            }
        rec["supplied_mapping"]["expressions"] = new_exprs
    rec["opaque"] = True
    rec["record_id"] = record["record_id"] + ":paired_opaque"
    return rec


# ---------------------------------------------------------------------------
# Bounded worker child
# ---------------------------------------------------------------------------
def phase2b_worker(conn, operation, args):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "posix":
        os.setsid()
    try:
        import z3
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)

        from src.benchmark.verified_evaluation import ir_from_dict
        from src.equiceval.llm_mapping import LLMMappingProposalProvider
        from src.experiment.fresh import exact, external
        from src.experiment.fresh.deadlines import PhaseTimeout, deadline
        from src.experiment.fresh.results import accept, abstain, result
        from src.utils.solver_wrapper import QueryBudget
        from tools import reformmatch_structure
        from tools.reformmatch_next import run as v7_run, verifier as v7_verifier

        conn.send("ready")

        if operation == "hybrid_rescue_pair":
            record = args["record"]
            model_id = args["model_id"]
            study_dir = Path(args["study_dir"])
            config = args["config"]
            seconds = float(args["seconds"])
            ledger_path = Path(args["ledger_path"])
            max_usd = float(args["max_usd"])
            module_tag = args["module_tag"]

            # True 120s-budget Hybrid: Stage 1 structural alignment (<=24s), then Stage 2 LLM fallback
            started = perf_counter()
            row = result(record, f"reformmatch_hybrid_{model_id}", "discovery")
            row.update(scope="declared_proposals", mapping_source="hybrid", model_id=model_id)
            ev = v7_verifier.Verifier()

            # Stage 1: run structural alignment prefix (0 LLM calls)
            stage1_budget = QueryBudget(min(24.0, seconds / 4.0))
            ref_obj = exact.ir_from_dict(record["reference_ir"])
            cand_obj = exact.ir_from_dict(record["candidate_ir"])
            seen = set()
            for modulo, lim in ((False, 10.0), (True, 12.0)):
                if stage1_budget.remaining <= 0 or row["verdict"] == "certified":
                    break
                for mapping in reformmatch_structure.aligned(ref_obj, cand_obj, config, min(lim, stage1_budget.remaining), 4, modulo_equalities=modulo):
                    sig = exact.digest(mapping)
                    if sig in seen or stage1_budget.remaining <= 0:
                        continue
                    seen.add(sig)
                    row["hypotheses"] += 1
                    row["verifier_calls"] += 1
                    try:
                        proof = ev.verify(record["reference_ir"], record["candidate_ir"], mapping, stage1_budget, settings=config)
                        row["solver_calls"] += len(stage1_budget.calls)
                        if proof["verdict"] == "certified" and v7_verifier.replay(record["reference_ir"], record["candidate_ir"], proof):
                            accept(row, proof, perf_counter() - started)
                            row["mapping_source"] = "structural_stage1"
                            break
                    except exact.Incomplete:
                        pass
            stage1_s = perf_counter() - started
            row["stage1_seconds"] = stage1_s

            # Stage 2: LLM mapping proposer strictly if Stage 1 did not certify
            if row["verdict"] != "certified":
                remaining = seconds - (perf_counter() - started)
                if remaining > 5.0:
                    client = BudgetedBedrockWrapper(model_id, module_tag, ledger_path, max_usd, max_tokens=4096)
                    rates = PRICING[model_id]
                    provider = LLMMappingProposalProvider(
                        client,
                        provider_id=model_id.replace(":", "_"),
                        prompt_path=ROOT / config["llm"]["prompt_path"],
                        schema_path=ROOT / config["llm"]["schema_path"],
                        cache_dir=study_dir / "mapping_cache_v2" / model_id.replace(":", "_"),
                        max_proposals=config["llm"]["max_proposals"],
                        input_usd_per_million_tokens=rates["input_usd_per_million"],
                        output_usd_per_million_tokens=rates["output_usd_per_million"],
                    )
                    llm_allow = min(float(config["hybrid"]["llm_max_seconds"]), remaining - 5.0)
                    try:
                        with deadline(llm_allow):
                            batch = provider.propose(ir_from_dict(record["reference_ir"]), ir_from_dict(record["candidate_ir"]))
                    except (PhaseTimeout, Exception) as exc:
                        row["reason"] = f"llm_fallback_error:{type(exc).__name__}:{exc}"
                        batch = None
                    if batch is not None:
                        row["input_tokens"] = batch.input_tokens
                        row["output_tokens"] = batch.output_tokens
                        row["cost_usd"] = batch.cost_usd
                        row["actual_cost_usd"] = 0.0 if batch.cache_hit else batch.cost_usd
                        row["llm_latency_seconds"] = batch.latency_seconds
                        row["llm_schema_status"] = batch.schema_status
                        row["llm_proposals_returned"] = len(batch.proposals)
                        if batch.schema_status == "valid":
                            vbudget = QueryBudget(max(0.1, seconds - (perf_counter() - started)))
                            for prop in batch.proposals:
                                if vbudget.remaining <= 0:
                                    break
                                mapping = {"direction": "reference_from_candidate", "expressions": prop.reference_from_candidate}
                                row["hypotheses"] += 1
                                row["verifier_calls"] += 1
                                try:
                                    proof = ev.verify(record["reference_ir"], record["candidate_ir"], mapping, vbudget, settings=config)
                                    if proof["verdict"] == "certified" and v7_verifier.replay(record["reference_ir"], record["candidate_ir"], proof):
                                        elapsed = perf_counter() - started
                                        if elapsed < seconds:
                                            accept(row, proof, elapsed)
                                            row["mapping_source"] = "llm_stage2_rescue"
                                            break
                                    row["reason"] = "proposal_not_certified"
                                except (exact.Incomplete, ValueError, KeyError, TypeError) as exc:
                                    row["reason"] = str(exc)
                            row["solver_calls"] += len(vbudget.calls)
                        else:
                            row["reason"] = batch.error_code or batch.schema_status
            row["elapsed_seconds"] = perf_counter() - started
            value = row

        elif operation == "external_shared_v8":
            # Run official SOVER or EquivaMap proposals_p1 through the EXACT v8 extended verifier
            record = args["record"]
            method_name = args["method"]  # "sover_proposals_p1" or "equivamap_proposals_p1"
            model_id = args["model_id"]
            study_dir = Path(args["study_dir"])
            config = args["config"]
            seconds = int(args["seconds"])
            ledger_path = Path(args["ledger_path"])
            max_usd = float(args["max_usd"])
            module_tag = args["module_tag"]

            client = BudgetedBedrockWrapper(model_id, module_tag, ledger_path, max_usd, max_tokens=4096)
            ev = v7_verifier.Verifier()
            with patch.object(external, "verify", ev.verify), patch.object(external, "replay_proof", v7_verifier.replay):
                value = external.evaluate(
                    record,
                    method_name,
                    study=study_dir,
                    settings=config,
                    seconds=seconds,
                    client=client,
                )

        elif operation == "external_native_offline":
            record = args["record"]
            method_name = args["method"]  # "sover_native" or "equivamap_native"
            study_dir = Path(args["study_dir"])
            config = args["config"]
            seconds = int(args["seconds"])
            value = external.evaluate(
                record,
                method_name,
                study=study_dir,
                settings=config,
                seconds=seconds,
                client=OfflineNoSpendClient(),
            )

        elif operation == "struct_eval":
            value = reformmatch_structure.evaluate(
                args["record"],
                task="discovery",
                budget_seconds=int(args["seconds"]),
                config=args["config"],
                study=None,
            )

        elif operation == "v7_audit":
            value = v7_run.assessment(args["record"], args["proof"])

        else:
            raise ValueError(f"Unknown phase2b operation: {operation}")

        conn.send({"value": value})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def run_bounded(operation: str, args: dict, seconds: float, memory_mb: int = 4096) -> dict:
    from src.experiment.fresh import workflow

    with patch.object(workflow, "child", phase2b_worker):
        response = workflow.bounded(operation, args, seconds, memory_mb)
    err = response.get("error")
    if err and err not in {"worker_wall_clock_limit", "worker_cpu_limit", "worker_memory_limit"}:
        raise RuntimeError(f"{operation}: {err}")
    return response


def audit_and_slim(record: dict, row: dict) -> dict:
    from src.experiment.fresh.results import abstain

    if row.get("evidence_type") == "exact" and row.get("verdict") in {"certified", "disproved"}:
        reply = run_bounded("v7_audit", {"record": record, "proof": row["proof"]}, 65)
        ev = reply.get("value")
        if ev is not None and (not ev["replay"] or ev["agreement"] is False):
            raise ValueError(f"SOUNDNESS CONTRADICTION on {record['record_id']} ({row.get('method')}): {ev}")
        row["replay_passed"] = bool(ev and ev["replay"] is True)
        row["oracle_agreement"] = ev["agreement"] if ev else None
        if not row["replay_passed"] or row["oracle_agreement"] is not True:
            abstain(row, reply.get("error", "independent_audit_failed"))

    keep = (
        "record_id", "method", "task", "verdict", "reason", "evidence_type",
        "mapping_source", "model_id", "stage1_seconds",
        "elapsed_seconds", "wall_seconds", "first_certificate_seconds",
        "hypotheses", "verifier_calls", "solver_calls",
        "replay_passed", "oracle_agreement",
        "input_tokens", "output_tokens", "cost_usd", "actual_cost_usd",
        "llm_latency_seconds", "llm_schema_status", "llm_proposals_returned",
    )
    out = {k: row[k] for k in keep if k in row}
    if "requests" in row:
        out["n_requests"] = len(row["requests"])
        out["cache_hits"] = sum(1 for r in row["requests"] if r.get("cache_hit"))
    out["relation"] = record.get("relation")
    out["family"] = record.get("family")
    out["opaque"] = record.get("opaque")
    out["row_rewrite"] = record.get("row_rewrite")
    return out


# ---------------------------------------------------------------------------
# Module 2B-1: ReformMatch-Hybrid Rescue on 16 Unresolved v8 Pairs
# ---------------------------------------------------------------------------
def _eval_hybrid_task(payload):
    rec, model_id, study_str, config, ledger_str, max_usd = payload
    from src.experiment.fresh.results import abstain, result

    reply = run_bounded(
        "hybrid_rescue_pair",
        {
            "record": rec,
            "model_id": model_id,
            "study_dir": study_str,
            "config": config,
            "seconds": 120,
            "ledger_path": ledger_str,
            "max_usd": max_usd,
            "module_tag": f"2b1_hybrid_{model_id}",
        },
        125,
    )
    row = reply.get("value") or abstain(result(rec, f"reformmatch_hybrid_{model_id}", "discovery"), reply["error"])
    return audit_and_slim(rec, row)


def run_module_2b1_hybrid(workers: int, base_config: dict, ledger_path: Path, max_usd: float) -> dict:
    mod_dir = OUT_DIR / "hybrid_rescue"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] 2B-1 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    v8_recs = {r["record_id"]: r for r in json.loads((V8_ROOT / "test/controlled.json").read_text(encoding="utf-8"))["records"]}
    v8_dec = json.loads((V8_ROOT / "confirmation/controlled/decisions.json").read_text(encoding="utf-8"))
    unresolved_ids = sorted(
        d["record_id"] for d in v8_dec
        if d["method"] == "reformmatch_structural" and d["task"] == "discovery" and d["verdict"] != "certified"
    )
    positive_ids = {rid for rid, r in v8_recs.items() if r["gold"]["discovery_positive"]}
    discovered = [d["record_id"] for d in v8_dec
                  if d["method"] == "reformmatch_structural" and d["task"] == "discovery"]
    if len(discovered) != len(positive_ids) or set(discovered) != positive_ids:
        raise ValueError("Missing or duplicated structural discovery decisions")
    deterministic = len(discovered) - len(unresolved_ids)
    sup_unk_ids = {
        d["record_id"] for d in v8_dec
        if d["method"] == "reformmatch_structural" and d["task"] == "supplied" and d["verdict"] == "unknown"
    }
    recs = [v8_recs[rid] for rid in unresolved_ids]

    print(f"[{stamp()}] 2B-1: Running ReformMatch-Hybrid rescue on {len(unresolved_ids)} unresolved v8 pairs (GPT-OSS-120B + DeepSeek V3.2)...", flush=True)
    results = {}
    for model_id in ("openai.gpt-oss-120b-1:0", "deepseek.v3.2"):
        tag = "gpt_oss_120b" if "gpt-oss" in model_id else "deepseek_v3_2"
        out_path = mod_dir / f"hybrid_{tag}.json"
        if out_path.exists():
            rows = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            sdir = make_model_study_dir(OUT_DIR, model_id)
            cfg = config_for_model(base_config, model_id)
            tasks = [(r, model_id, str(sdir), cfg, str(ledger_path), max_usd) for r in recs]
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_hybrid_task, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rows.append(fut.result())
                    if idx % 4 == 0 or idx == len(tasks):
                        print(f"[{stamp()}]   2B-1 {tag}: {idx}/{len(tasks)}", flush=True)
            rows.sort(key=lambda r: r["record_id"])
            write_json(out_path, rows)

        rescued = [r for r in rows if r["verdict"] == "certified"]
        total_cert = deterministic + len(rescued)
        spend = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        in_tok = sum(int(r.get("input_tokens") or 0) for r in rows)
        out_tok = sum(int(r.get("output_tokens") or 0) for r in rows)
        results[tag] = {
            "model_id": model_id,
            "deterministic_certified": deterministic,
            "unresolved_sent_to_llm": len(unresolved_ids),
            "verifier_certifiable_subset": len(set(unresolved_ids) - sup_unk_ids),
            "llm_rescued": len(rescued),
            "rescued_ids": [r["record_id"] for r in rescued],
            "rescued_relations": dict(Counter(r["relation"] for r in rescued)),
            "total_hybrid_certified": total_cert,
            "total_hybrid_coverage": total_cert / 120.0,
            "api_calls_saved_pct": 100.0 * deterministic / len(discovered),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": round(spend, 6),
            "replay_passed": sum(1 for r in rescued if r.get("replay_passed")),
            "reasons_remaining": dict(Counter(r.get("reason") for r in rows if r["verdict"] != "certified")),
        }
        print(
            f"[{stamp()}]   2B-1 {tag} DONE: rescued={len(rescued)}/{len(recs)} -> total={total_cert}/120 ({100*total_cert/120:.1f}%), "
            f"cost=${spend:.4f}",
            flush=True,
        )

    summary = {"module": "2b1_hybrid_rescue", "completed_utc": stamp(), "models": results}
    write_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Module 2B-2: Paired Lexical Perturbation Intervention (60 readable -> opaque)
# ---------------------------------------------------------------------------
def _eval_external_task(payload):
    op, rec, method_name, model_id, study_str, config, ledger_str, max_usd, module_tag = payload
    from src.experiment.fresh.results import abstain, result

    if op == "struct_eval":
        reply = run_bounded("struct_eval", {"record": rec, "seconds": 120, "config": config}, 120)
        row = reply.get("value") or abstain(result(rec, "reformmatch_structural", "discovery"), reply["error"])
        return audit_and_slim(rec, row)
    if op == "external_shared_v8":
        reply = run_bounded(
            "external_shared_v8",
            {
                "record": rec,
                "method": method_name,
                "model_id": model_id,
                "study_dir": study_str,
                "config": config,
                "seconds": 120,
                "ledger_path": ledger_str,
                "max_usd": max_usd,
                "module_tag": module_tag,
            },
            122,
        )
        row = reply.get("value") or abstain(result(rec, method_name, "discovery"), reply["error"])
        return audit_and_slim(rec, row)
    if op == "external_native_offline":
        reply = run_bounded(
            "external_native_offline",
            {
                "record": rec,
                "method": method_name,
                "study_dir": study_str,
                "config": config,
                "seconds": 120,
            },
            122,
        )
        row = reply.get("value") or abstain(result(rec, method_name, "discovery"), reply["error"])
        row["evidence_type"] = "native"
        return audit_and_slim(rec, row)
    raise ValueError(f"Unknown op: {op}")


def run_module_2b2_paired_lexical(workers: int, base_config: dict, ledger_path: Path, max_usd: float) -> dict:
    mod_dir = OUT_DIR / "paired_lexical_intervention"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] 2B-2 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    from src.experiment.fresh.analysis import label_for
    from tools.reformmatch_next import campaign

    v8_pos = [r for r in campaign.test_records(V8_ROOT, "controlled") if label_for(r, "discovery") is True]
    readable_60 = sorted([r for r in v8_pos if not r["opaque"]], key=lambda r: r["record_id"])
    assert len(readable_60) == 60, f"Expected 60 readable v8 pairs, got {len(readable_60)}"

    # Load exact baseline v8 outcomes on those same 60 readable pairs
    v8_dec = json.loads((V8_ROOT / "confirmation/controlled/decisions.json").read_text(encoding="utf-8"))
    v8_lookup = {(d["record_id"], d["method"]): d for d in v8_dec if d["task"] == "discovery"}

    # Construct the exact 60 paired opaque-name interventions
    paired_opaque_60 = [anonymize_pair_only_names(r) for r in readable_60]
    orig_id_map = {p["record_id"]: orig["record_id"] for orig, p in zip(readable_60, paired_opaque_60)}

    model_id = "openai.gpt-oss-120b-1:0"
    sdir = make_model_study_dir(OUT_DIR, model_id)
    cfg = config_for_model(base_config, model_id)

    print(f"[{stamp()}] 2B-2: Running Paired Lexical Perturbation Intervention on exact 60 readable v8 pairs...", flush=True)
    arms = [
        ("reformmatch_structural", "struct_eval", "reformmatch_structural"),
        ("sover_shared_v7", "external_shared_v8", "sover_proposals_p1"),
        ("equivamap_shared_v7", "external_shared_v8", "equivamap_proposals_p1"),
    ]
    arm_summaries = {}
    for v8_key, op, method_name in arms:
        out_path = mod_dir / f"opaque_{v8_key}.json"
        if out_path.exists():
            rows = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            tasks = [(op, rec, method_name, model_id, str(sdir), cfg, str(ledger_path), max_usd, f"2b2_{v8_key}") for rec in paired_opaque_60]
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_external_task, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rows.append(fut.result())
                    if idx % 15 == 0 or idx == len(tasks):
                        print(f"[{stamp()}]   2B-2 {v8_key}: {idx}/{len(tasks)}", flush=True)
            rows.sort(key=lambda r: r["record_id"])
            write_json(out_path, rows)

        # Compute exact paired McNemar contingency table (readable -> opaque on SAME 60 problems)
        both_cert = lost = gained = neither = 0
        for row in rows:
            orig_id = orig_id_map[row["record_id"]]
            r_ok = v8_lookup[(orig_id, v8_key)]["verdict"] == "certified"
            o_ok = row["verdict"] == "certified"
            if r_ok and o_ok:
                both_cert += 1
            elif r_ok and not o_ok:
                lost += 1
            elif not r_ok and o_ok:
                gained += 1
            else:
                neither += 1

        read_cert = both_cert + lost
        opaq_cert = both_cert + gained
        delta_pp = 100.0 * (opaq_cert - read_cert) / 60.0
        rel_drop_pct = 100.0 * (opaq_cert - read_cert) / read_cert if read_cert else 0.0
        cert_t = [r.get("first_certificate_seconds") or r.get("elapsed_seconds") for r in rows if r["verdict"] == "certified"]
        cert_t = [t for t in cert_t if t is not None]
        arm_summaries[v8_key] = {
            "pairs": 60,
            "readable_certified": read_cert,
            "opaque_certified": opaq_cert,
            "both_certified": both_cert,
            "lost_on_opaque": lost,
            "gained_on_opaque": gained,
            "neither": neither,
            "delta_pp": round(delta_pp, 2),
            "relative_change_pct": round(rel_drop_pct, 1),
            "opaque_median_seconds": median(cert_t) if cert_t else None,
            "replay_passed": sum(1 for r in rows if r["verdict"] == "certified" and r.get("replay_passed")),
            "cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in rows), 4),
        }
        print(
            f"[{stamp()}]   2B-2 {v8_key} DONE: readable={read_cert}/60 -> opaque={opaq_cert}/60 "
            f"(lost={lost}, gained={gained}, delta={delta_pp:+.1f}pp, cost=${arm_summaries[v8_key]['cost_usd']:.2f})",
            flush=True,
        )

    summary = {"module": "2b2_paired_lexical_intervention", "completed_utc": stamp(), "arms": arm_summaries}
    write_json(summary_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Module 2B-3: Second Frontier LLM Backbone (DeepSeek V3.2) on ALL 120 v8 Pairs
# ---------------------------------------------------------------------------
def run_module_2b3_deepseek(workers: int, base_config: dict, ledger_path: Path, max_usd: float) -> dict:
    mod_dir = OUT_DIR / "second_backbone_deepseek"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] 2B-3 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    from src.experiment.fresh.analysis import label_for, paired_bootstrap
    from tools.reformmatch_next import campaign

    v8_pos = sorted(
        [r for r in campaign.test_records(V8_ROOT, "controlled") if label_for(r, "discovery") is True],
        key=lambda r: r["record_id"],
    )
    assert len(v8_pos) == 120, f"Expected 120 v8 positive pairs, got {len(v8_pos)}"
    v8_dec = json.loads((V8_ROOT / "confirmation/controlled/decisions.json").read_text(encoding="utf-8"))
    struct_decs = [d for d in v8_dec if d["task"] == "discovery" and d["method"] == "reformmatch_structural"]

    model_id = "deepseek.v3.2"
    sdir = make_model_study_dir(OUT_DIR, model_id)
    cfg = config_for_model(base_config, model_id)

    print(f"[{stamp()}] 2B-3: Running DeepSeek V3.2 on ALL 120 v8 positive pairs (SOVER + EquivaMap, shared & offline native)...", flush=True)
    spec = [
        ("sover_shared_deepseek", "external_shared_v8", "sover_proposals_p1"),
        ("equivamap_shared_deepseek", "external_shared_v8", "equivamap_proposals_p1"),
        ("sover_native_deepseek", "external_native_offline", "sover_native"),
        ("equivamap_native_deepseek", "external_native_offline", "equivamap_native"),
    ]
    methods_summary = {}
    for key, op, method_name in spec:
        out_path = mod_dir / f"{key}.json"
        if out_path.exists():
            rows = json.loads(out_path.read_text(encoding="utf-8"))
        else:
            tasks = [(op, rec, method_name, model_id, str(sdir), cfg, str(ledger_path), max_usd, f"2b3_{key}") for rec in v8_pos]
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_eval_external_task, t) for t in tasks]
                for idx, fut in enumerate(as_completed(futs), 1):
                    rows.append(fut.result())
                    if idx % 20 == 0 or idx == len(tasks):
                        print(f"[{stamp()}]   2B-3 {key}: {idx}/{len(tasks)}", flush=True)
            rows.sort(key=lambda r: r["record_id"])
            write_json(out_path, rows)

        cert = [r for r in rows if r["verdict"] == "certified"]
        disp = [r for r in rows if r["verdict"] == "disproved"]
        cert_t = sorted(
            t for t in (r.get("first_certificate_seconds") or r.get("elapsed_seconds") for r in cert)
            if t is not None
        )
        p90 = cert_t[int(0.9 * len(cert_t))] if cert_t else None
        spend = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        actual_spend = sum(float(r.get("actual_cost_usd") or 0.0) for r in rows)

        # Compute exact paired bootstrap CI vs ReformMatch-Struct (10,000 family-stratified resamples)
        contrast = None
        if op == "external_shared_v8":
            pseudo = struct_decs + [{**r, "method": key, "task": "discovery"} for r in rows]
            contrast = paired_bootstrap(
                v8_pos, pseudo, full="reformmatch_structural", control=key,
                repeats=10000, seed=20261202, minimum_effect=0.05, confidence=0.975,
            )

        by_rel = {
            rel: sum(1 for r in cert if r["relation"] == rel)
            for rel in sorted({r["relation"] for r in rows})
        }
        by_opaque = {
            "readable": sum(1 for r in cert if not r["opaque"]),
            "opaque": sum(1 for r in cert if r["opaque"]),
        }
        methods_summary[key] = {
            "model_id": model_id,
            "pairs": len(rows),
            "certified": len(cert),
            "disproved": len(disp),
            "unknown": len(rows) - len(cert) - len(disp),
            "coverage": len(cert) / len(rows),
            "median_seconds": median(cert_t) if cert_t else None,
            "p90_seconds": p90,
            "cert_within_5s": sum(1 for t in cert_t if t <= 5.0),
            "cert_within_10s": sum(1 for t in cert_t if t <= 10.0),
            "replay_passed": sum(1 for r in cert if r.get("replay_passed")),
            "timeouts": sum(1 for r in rows if "limit" in str(r.get("reason", ""))),
            "offline_cache_misses": sum(1 for r in rows if "OFFLINE_CACHE_MISS" in str(r.get("reason", ""))),
            "input_tokens": sum(int(r.get("input_tokens") or 0) for r in rows),
            "output_tokens": sum(int(r.get("output_tokens") or 0) for r in rows),
            "cost_usd": round(spend, 4),
            "actual_cost_usd": round(actual_spend, 4),
            "by_relation": by_rel,
            "by_opaque": by_opaque,
            "reasons": dict(Counter(r.get("reason") for r in rows if r["verdict"] != "certified")),
            "contrast_vs_struct": contrast,
        }
        print(
            f"[{stamp()}]   2B-3 {key} DONE: cert={len(cert)}/120 ({100*len(cert)/120:.1f}%), "
            f"disp={len(disp)}, med={methods_summary[key]['median_seconds']}, "
            f"actual_cost=${actual_spend:.2f}",
            flush=True,
        )

    summary = {"module": "2b3_second_backbone_deepseek", "completed_utc": stamp(), "methods": methods_summary}
    write_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-budget-usd", type=float, default=12.0)
    parser.add_argument("--modules", nargs="*", default=["2b1", "2b2", "2b3"])
    args = parser.parse_args()

    from tools.reformmatch_structural import study as v8_study

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_config = v8_study.settings(V8_ROOT)
    ledger_path = OUT_DIR / "budget_ledger.json"

    started = perf_counter()
    combined = {
        "started_utc": stamp(),
        "workers": args.workers,
        "max_budget_usd": args.max_budget_usd,
        "runner_sha256": file_sha256(Path(__file__)),
        "v8_freeze_sha256": file_sha256(V8_ROOT / "freeze.json"),
        "pricing": PRICING,
        "modules": {},
    }
    if "2b1" in args.modules:
        combined["modules"]["hybrid_rescue"] = run_module_2b1_hybrid(args.workers, base_config, ledger_path, args.max_budget_usd)
    if "2b2" in args.modules:
        combined["modules"]["paired_lexical_intervention"] = run_module_2b2_paired_lexical(args.workers, base_config, ledger_path, args.max_budget_usd)
    if "2b3" in args.modules:
        combined["modules"]["second_backbone_deepseek"] = run_module_2b3_deepseek(args.workers, base_config, ledger_path, args.max_budget_usd)

    combined["ledger"] = Phase2BBudgetLedger(ledger_path, args.max_budget_usd).snapshot()
    combined["completed_utc"] = stamp()
    combined["total_wall_seconds"] = round(perf_counter() - started, 2)
    write_json(OUT_DIR / "summary.json", combined)
    print(
        f"[{stamp()}] ALL PHASE 2B MODULES COMPLETED in {combined['total_wall_seconds']}s. "
        f"Total Bedrock spend: ${float(combined['ledger']['total_usd']):.4f} / ${args.max_budget_usd:.2f}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
