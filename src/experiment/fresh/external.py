"""Pinned external proposers, with separate native and shared-P1 tasks.

No verdict is imported from a historical decision file. Both modes own one
end-to-end clock; only raw, fingerprinted model responses may be cached.
"""
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import contextlib
import io
import json
import sys

from src.equiceval.replay import digest
from src.utils.solver_wrapper import QueryBudget
from .config import ROOT, protocol, fingerprint
from .deadlines import deadline, PhaseTimeout
from .results import result as new_result, accept, abstain
from .verification import verify, replay_proof


def normalize_external_mapping(raw, record):
    # Keep exactly one conversion for fixtures and production.
    from experiments.evaluate_external_proposals import normalize_mapping
    proposal = normalize_mapping(raw, set(record["reference_ir"]["variables"]),
                                 set(record["candidate_ir"]["variables"]))
    return {"direction": "reference_from_candidate", "expressions": proposal.reference_from_candidate}


class Calls:
    def __init__(self, study, config, phase, decision, seconds, client=None):
        from .workflow import read
        self.study, self.config, self.phase = Path(study), config, phase
        self.decision, self.seconds, self.client = decision, seconds, client
        self.started, self.cached_seconds = perf_counter(), 0.0
        self.rates = read(self.study/"pricing.json")
        self.identity = {"model": config["llm"], "pricing": self.rates,
                         "source": digest(Path(__file__).read_text())}

    @property
    def elapsed(self):
        return perf_counter()-self.started+self.cached_seconds

    @property
    def remaining(self):
        return max(0.0, self.seconds-self.elapsed)

    def complete(self, prompt, *, salt="", messages=None):
        from .workflow import read, write
        from src.llm.base import LLMResponse
        from experiments.equivamap.llm_adapter import LLMResult
        key = digest([self.identity, prompt, messages, salt])
        path = self.study/"external_response_cache_v2"/(key+".json")
        if self.remaining <= 0:
            raise PhaseTimeout("pair_time_limit")
        before = perf_counter()
        hit = path.exists()
        if hit:
            saved = read(path)
            if saved.get("key") != key:
                raise ValueError("External response cache fingerprint mismatch")
            response = LLMResponse(**saved["response"])
        else:
            if self.client is None:
                from .collection import budgeted_client
                self.client = budgeted_client(self.study, self.phase, settings=self.config)
            with deadline(self.remaining):
                response = (self.client.call_messages(messages) if messages is not None
                            else self.client.call(prompt))
            write(path, {"key": key, "prompt": prompt, "messages": messages,
                         "response": asdict(response)})
        duration = perf_counter()-before
        if hit:
            self.cached_seconds += max(0.0, response.latency_s-duration)
        cost = ((response.input_tokens*self.rates["input_usd_per_million"] +
                 response.output_tokens*self.rates["output_usd_per_million"])/1e6)
        self.decision["input_tokens"] += response.input_tokens
        self.decision["output_tokens"] += response.output_tokens
        self.decision["cost_usd"] += cost
        self.decision["actual_cost_usd"] += 0.0 if hit else cost
        self.decision["requests"].append({"cache_key": key, "cache_hit": hit,
            "latency_seconds": response.latency_s, "cost_usd": cost,
            "usage_reported": response.request_parameters.get("usage_reported", False)})
        if not response.request_parameters.get("usage_reported", False):
            self.decision["telemetry_complete"] = False
        if self.remaining <= 0:
            raise PhaseTimeout("pair_time_limit")
        return LLMResult(response.raw_text, response.provider, response.model_name,
                         usage={"input_tokens": response.input_tokens, "output_tokens": response.output_tokens},
                         stop_reason=response.stop_reason, latency_s=response.latency_s,
                         from_cache=hit, request_sha256=key)


def _shared(record, raw, calls, decision, config):
    mapping = normalize_external_mapping(raw, record)
    decision["hypotheses"] += 1
    decision["verifier_calls"] += 1
    if calls.remaining <= 0:
        raise PhaseTimeout("pair_time_limit")
    budget = QueryBudget(calls.remaining)
    proof = verify(record["reference_ir"], record["candidate_ir"], mapping, budget, settings=config)
    decision["solver_calls"] += len(budget.calls)
    if proof["verdict"] == "certified" and replay_proof(record["reference_ir"], record["candidate_ir"], proof):
        if calls.remaining > 0:
            accept(decision, proof, calls.elapsed)
            return True
    decision["reason"] = "proposal_not_certified"
    return False  # Refuting one map never proves a global negative.


def _equivamap(record, calls, decision, config, native):
    from experiments.equivamap import driver, prompting
    from .baselines import check_upstream, numeric_ir
    decision["upstream"] = check_upstream()
    typed = {**record, "reference_ir": numeric_ir(record["reference_ir"]),
             "candidate_ir": numeric_ir(record["candidate_ir"])}
    module = prompting.load_upstream()
    if native:
        settings = driver.RunConfig(Path("unused"), calls.study, {},
            k=config["llm"]["equivamap_k"], concurrency=1, solver_time_limit=calls.remaining,
            retry_bad_json=0)
        raw = driver.process_pair(typed, calls, settings, module)
        decision["native"] = raw
        verdicts = [a["verdict"] for a in raw.get("attempts", [])]
        if "equivalent" in verdicts:
            decision.update(verdict="certified", reason="native_quasi_karp_acceptance")
        elif verdicts and all(v == "not_equivalent" for v in verdicts):
            decision.update(verdict="disproved", reason="native_quasi_karp_rejection")
        return
    bundle = prompting.build_bundle(typed)
    for attempt in range(config["llm"]["equivamap_k"]):
        raw, errors = {}, []
        inverse = {v: k for k, v in bundle.reference_names.items()}
        for item in prompting.questionnaire(bundle, module):
            safe = item["reference_variable"]
            response = calls.complete(item["prompt"], salt=f"attempt={attempt}|var={safe}")
            terms, reason, _ = prompting.parse_mapping(response.text, safe, bundle.variables_cand.keys(),
                                                      sentinel_policy="upstream")
            if terms:
                raw[inverse[safe]] = [{"coefficient": t["coefficient"],
                    "variable": bundle.candidate_reverse[t["variable"]]} for t in terms]
            else:
                errors.append(reason)
        decision["proposals"].append({"mapping": raw, "errors": errors, "attempt": attempt})
        try:
            if _shared(record, raw, calls, decision, config):
                return
        except (ValueError, KeyError, TypeError) as exc:
            decision["reason"] = str(exc)


def check_sover():
    import subprocess
    from experiments.run_sover_native import PIN
    source = ROOT/"external/baselines/sover_official"
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=source, text=True).strip()
    if actual != PIN or dirty:
        raise ValueError("SOVER source differs from the clean pinned commit")
    from .workflow import file_hash
    return {"commit": actual, "files": {p.name: file_hash(p) for p in (source/"code").glob("*.py")}}


def _sover(record, calls, decision, config, native):
    from experiments.run_sover_native import load_module
    from experiments.export_for_external_methods import build_problem_info, build_name_map
    from .baselines import numeric_ir
    decision["upstream"] = check_sover()
    if native:
        def compatible(v):
            try:
                return v["var_type"].lower() in {"continuous", "cont", "real"} and Fraction(str(v["lower_bound"])) >= 0
            except (ValueError, ZeroDivisionError):
                return False
        if not all(compatible(v) for ir in (record["reference_ir"], record["candidate_ir"]) for v in ir["variables"].values()):
            decision["reason"] = "outside_sover_native_scope"
            return
    def completion(**kwargs):
        messages = kwargs["messages"]
        response = calls.complete(json.dumps(messages, sort_keys=True), messages=messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response.text))])
    old_runtime = sys.modules.get("llm_runtime")
    sys.modules["llm_runtime"] = SimpleNamespace(completion=completion)
    output = io.StringIO()
    try:
        code = ROOT/"external/baselines/sover_official/code"
        mapper = load_module("fresh_sover_mapper", code/"Variablemapping_extraction.py")
        refiner = load_module("fresh_sover_refiner", code/"Variablemapping_refinement.py")
        verifier = load_module("fresh_sover_native", code/"Sover_solver_final.py") if native else None
        infos, names = [], []
        for side in ("reference", "candidate"):
            ir = numeric_ir(record[side+"_ir"])
            name_map = build_name_map(ir)
            names.append(name_map)
            infos.append(build_problem_info(ir, "", name_map, side))
        a, b = infos
        queries = []
        if native:
            original = verifier.Solver
            class LoggedSolver:
                def __init__(self):
                    self.solver = original()
                def __getattr__(self, key):
                    return getattr(self.solver, key)
                def check(self, *args):
                    if calls.remaining <= 0:
                        raise PhaseTimeout("pair_time_limit")
                    self.solver.set(timeout=max(1, int(1000*calls.remaining)))
                    answer = self.solver.check(*args)
                    queries.append({"smt2": self.solver.sexpr(), "result": str(answer)})
                    return answer
            verifier.Solver = LoggedSolver
        with contextlib.redirect_stdout(output):
            raw = mapper.get_variable_mapping(a["variables"], b["variables"], a["constraints"],
                    a["objective"], b["constraints"], b["objective"])
            for attempt in range(2):
                if not isinstance(raw, dict):
                    raise ValueError("native_mapping_is_not_an_object")
                inverse_ref, inverse_cand = [{v: k for k, v in ns.items()} for ns in names]
                converted = {inverse_ref.get(n, n): [
                    {**t, "variable": inverse_cand.get(t.get("variable"), t.get("variable"))}
                    if isinstance(t, dict) else t for t in terms] if isinstance(terms, list) else terms
                    for n, terms in raw.items()}
                decision["proposals"].append({"mapping": converted, "attempt": attempt})
                if native:
                    status, logic = verifier.verify_and_capture(a, b, raw, {})
                    decision["native"] = {"status": status, "logic": logic, "queries": queries}
                    if queries and all(q["result"] != "unknown" for q in queries):
                        if status == "Pass":
                            decision.update(verdict="certified", reason="native_sover_acceptance")
                            break
                        if status in {"Feasibility Mismatch", "Objective Mismatch"}:
                            decision.update(verdict="disproved", reason="native_sover_rejection")
                else:
                    try:
                        if _shared(record, converted, calls, decision, config):
                            break
                    except (ValueError, KeyError, TypeError) as exc:
                        decision["reason"] = str(exc)
                if attempt == 0:
                    raw = refiner.get_corrected_mappings(a["variables"], a["constraints"], a["objective"],
                                                       b["variables"], b["constraints"], b["objective"], raw)
    finally:
        if old_runtime is None:
            sys.modules.pop("llm_runtime", None)
        else:
            sys.modules["llm_runtime"] = old_runtime
        decision["stdout"] = output.getvalue()


def evaluate(record, method, *, study, phase="main", settings=None, seconds=120, client=None):
    config = protocol(settings)
    if seconds != config["resources"]["llm_comparison_seconds"]:
        raise ValueError("External comparisons require 120 seconds per complete task")
    baseline, mode = method.split("_", 1)
    if baseline not in config["baselines"]["external"] or mode not in {"native", "proposals_p1"}:
        raise ValueError("Unknown external baseline mode")
    native = mode == "native"
    decision = new_result(record, method, scope=(baseline+"_native_contract" if native else "declared_proposals"),
                          evidence_type="native" if native else "exact")
    decision.update(mapping_source=baseline, protocol_sha256=fingerprint(config),
                    projection=None if native else "P1", proposals=[], requests=[])
    if record.get("candidate_ir") is None:
        return abstain(decision, record.get("collection_status", "candidate_absent"), "absent")
    calls = Calls(study, config, phase, decision, seconds, client)
    try:
        with deadline(seconds):
            (_equivamap if baseline == "equivamap" else _sover)(record, calls, decision, config, native)
    except PhaseTimeout:
        abstain(decision, "pair_time_limit")
        decision.update(telemetry_complete=False, actual_cost_usd=None)
    except (ValueError, RuntimeError, OSError, ImportError, KeyError, TypeError) as exc:
        abstain(decision, f"external_error:{type(exc).__name__}:{exc}")
        decision.update(telemetry_complete=False, actual_cost_usd=None)
    decision["elapsed_seconds"], decision["wall_seconds"] = calls.elapsed, perf_counter()-calls.started
    if decision.get("telemetry_complete") is False:
        decision["cost_usd"] = decision["actual_cost_usd"] = None
    if calls.remaining <= 0:
        abstain(decision, "pair_time_limit")
    return decision
