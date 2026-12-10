#!/usr/bin/env python3
"""Run pinned SOVER with original prompts, Bedrock chat, cache and query logs."""
from __future__ import annotations
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PIN = "df7e53f58f97b551ded1cb816169bb47f84186da"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    from experiments.equivamap.llm_adapter import MappingLLM
    from experiments.export_for_external_methods import build_problem_info, build_name_map
    from src.equiceval.replay import digest
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "external/baselines/sover_official")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--solver-timeout", type=float, default=180.0,
                        help="Native pair budget including mapping time; expired work stays unresolved")
    parser.add_argument("--refinement-rounds", type=int, choices=(0, 1), default=1)
    parser.add_argument("--budget-usd", type=float, default=20.0,
                        help="Per-run token reservation; upper bound, not an invoice")
    parser.add_argument("--input-rate", type=float, help="USD per million input tokens")
    parser.add_argument("--output-rate", type=float, help="USD per million output tokens")
    args = parser.parse_args()
    if args.solver_timeout <= 0:
        parser.error("solver-timeout must be positive")
    if args.budget_usd <= 0:
        parser.error("budget-usd must be positive")
    if (args.input_rate is None) != (args.output_rate is None):
        parser.error("provide both input-rate and output-rate")
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.source, text=True).strip()
    dirty = subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=args.source, text=True).strip()
    if actual != PIN or dirty:
        parser.error("SOVER source must match the clean pinned commit")

    class ChatLLM(MappingLLM):
        def _call_bedrock(self, prompt):
            messages = json.loads(prompt)
            request = {"modelId": self.model, "messages": [
                {"role": m["role"], "content": [{"text": m["content"]}]}
                for m in messages if m["role"] != "system"],
                "system": [{"text": m["content"]} for m in messages if m["role"] == "system"],
                "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": self.temperature, "topP": self.top_p}}
            response = self._bedrock_client().converse(**request)
            self._last_raw_response = response
            text = "".join(b.get("text", "") for b in response.get("output", {}).get("message", {}).get("content", []))
            usage = response.get("usage") or {}
            return text, {"input_tokens": usage.get("inputTokens", 0), "output_tokens": usage.get("outputTokens", 0)}, response.get("stopReason")

    if args.input_rate is not None:
        from experiments.equivamap import llm_adapter
        llm_adapter.PRICES["openai.gpt-oss-120b-1:0"] = (args.input_rate, args.output_rate)
    args.out.mkdir(parents=True, exist_ok=True)
    llm = ChatLLM(provider="bedrock", model="openai.gpt-oss-120b-1:0", region="us-east-1",
                  cache_dir=args.out / "cache", offline=args.offline, max_attempts=3,
                  budget_usd=args.budget_usd)
    def completion(**kwargs):
        prompt = json.dumps(kwargs["messages"], ensure_ascii=False, sort_keys=True)
        result = llm.complete(prompt, salt="SOVER-native-v1")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=result.text))])
    sys.modules["llm_runtime"] = SimpleNamespace(completion=completion)
    code = args.source / "code"
    mapper = load_module("sover_variable_mapping", code / "Variablemapping_extraction.py")
    refiner = load_module("sover_variable_refinement", code / "Variablemapping_refinement.py")
    verifier = load_module("sover_verifier", code / "Sover_solver_final.py")
    source_hashes = {p.name: __import__('hashlib').sha256(p.read_bytes()).hexdigest()
                     for p in (code / "Variablemapping_extraction.py", code / "Variablemapping_refinement.py", code / "Sover_solver_final.py")}
    payload = json.loads(args.pairs.read_text())
    lock = {"pairs_sha256": __import__('hashlib').sha256(args.pairs.read_bytes()).hexdigest(),
            "source": PIN, "source_hashes": source_hashes, "llm": llm.config(),
            "refinement_rounds": args.refinement_rounds, "solver_timeout_seconds": args.solver_timeout,
            "budget_usd": args.budget_usd, "input_rate": args.input_rate, "output_rate": args.output_rate,
            "adapter_sha256": __import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = args.out / "manifest.json"
    if manifest.exists() and (not args.resume or json.loads(manifest.read_text())["lock"] != lock):
        parser.error("Resume requires identical input and configuration")
    manifest.write_text(json.dumps({"lock": lock, "license": "CC-BY-NC-4.0", "native_relation": "upstream_mapped_feasibility_and_objective_equality",
                                    "scope_note": "upstream declares Real variables; integer input is outside validated native scope"}, indent=2) + "\n")
    journal = args.out / "mappings.jsonl"
    completed = {json.loads(l)["pair_id"] for l in journal.read_text().splitlines()} if journal.exists() else set()
    with journal.open("a") as stream:
        for index, record in enumerate(payload["records"], 1):
            pair_id = record["record_id"]
            if pair_id in completed:
                continue
            infos, name_maps = [], []
            for role in ("reference", "candidate"):
                ir = record[f"{role}_ir"]
                names = build_name_map(ir)
                name_maps.append(names)
                infos.append(build_problem_info(ir, "", names, role))
            a, b = infos
            output = io.StringIO()
            started = __import__('time').monotonic()
            queries = []
            original_solver = verifier.Solver
            deadline = started + args.solver_timeout
            class LoggedSolver:
                def __init__(self):
                    self.solver = original_solver()
                def __getattr__(self, name):
                    return getattr(self.solver, name)
                def check(self, *arguments):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("native_pair_budget_exhausted")
                    self.solver.set(timeout=max(1, int(remaining * 1000)))
                    result = self.solver.check(*arguments)
                    queries.append({"smt2": self.solver.sexpr(), "result": str(result),
                                    "model": str(self.solver.model()) if str(result) == "sat" else None})
                    return result
            verifier.Solver = LoggedSolver
            before_calls, before_input, before_output = llm.calls, llm.input_tokens, llm.output_tokens
            mapping, history, logic, status, error = {}, [], None, "Adapter Error", None
            try:
                with contextlib.redirect_stdout(output):
                    mapping = mapper.get_variable_mapping(a["variables"], b["variables"], a["constraints"], a["objective"], b["constraints"], b["objective"])
                    if not isinstance(mapping, dict):
                        raise ValueError("native_mapping_is_not_an_object")
                    history = [mapping]
                    if time.monotonic() >= deadline:
                        raise TimeoutError("native_pair_budget_exhausted")
                    status, logic = verifier.verify_and_capture(a, b, mapping, {})
                    if status != "Pass" and args.refinement_rounds:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("native_pair_budget_exhausted")
                        corrected = refiner.get_corrected_mappings(
                            a["variables"], a["constraints"], a["objective"],
                            b["variables"], b["constraints"], b["objective"], mapping,
                        )
                        if corrected:
                            if not isinstance(corrected, dict):
                                raise ValueError("native_refinement_is_not_an_object")
                            mapping = corrected
                            history.append(mapping)
                            status, logic = verifier.verify_and_capture(a, b, mapping, {})
                if time.monotonic() >= deadline:
                    raise TimeoutError("native_pair_budget_exhausted")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                status = "Adapter Error"
            finally:
                verifier.Solver = original_solver
            if not isinstance(mapping, dict):
                mapping = {}
            inverse_ref = {v: k for k, v in name_maps[0].items()}
            inverse_cand = {v: k for k, v in name_maps[1].items()}
            raw_mapping = {inverse_ref.get(n, n): [
                ({**term, "variable": inverse_cand.get(term.get("variable"), term.get("variable"))}
                 if isinstance(term, dict) else term)
                for term in terms] if isinstance(terms, list) else terms for n, terms in mapping.items()}
            raw_history = [{inverse_ref.get(n, n): [
                ({**term, "variable": inverse_cand.get(term.get("variable"), term.get("variable"))}
                 if isinstance(term, dict) else term)
                for term in terms] if isinstance(terms, list) else terms for n, terms in attempt.items()}
                for attempt in history]
            types = [v.get("var_type", "continuous").lower() for ir in (record["reference_ir"], record["candidate_ir"]) for v in ir["variables"].values()]
            native_compatible = all(t in {"continuous", "cont", "real"} for t in types)
            native_compatible = native_compatible and all(
                float(v.get("lower_bound", 0)) >= 0
                for ir in (record["reference_ir"], record["candidate_ir"])
                for v in ir["variables"].values()
            )
            raw_verdict = "equivalent" if status == "Pass" else "not_equivalent"
            verdict = raw_verdict if native_compatible and queries and all(q["result"] != "unknown" for q in queries) and status in {"Pass", "Feasibility Mismatch", "Objective Mismatch"} else "unresolved"
            row = {"pair_id": pair_id, "input_sha256": digest([record["reference_ir"], record["candidate_ir"]]),
                   "mapping": raw_mapping, "mapping_history": raw_history,
                   "model_id": llm.model, "native_status": status,
                   "native_raw_verdict": raw_verdict, "native_verdict": verdict, "native_compatible": native_compatible,
                   "parameter_mapping": {}, "smt_queries": queries, "generated_logic": logic,
                   "error": error, "stdout": output.getvalue(), "elapsed_seconds": __import__('time').monotonic() - started,
                   "new_calls": llm.calls - before_calls, "new_input_tokens": llm.input_tokens - before_input,
                   "new_output_tokens": llm.output_tokens - before_output}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush()
            if index % 25 == 0:
                print(f"SOVER {index}/{len(payload['records'])}", flush=True)
    (args.out / "cost.json").write_text(json.dumps({"new_calls": llm.calls, "cache_hits": llm.cache_hits,
                                                 "new_tokens": [llm.input_tokens, llm.output_tokens], "cost": llm.cost_usd()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
