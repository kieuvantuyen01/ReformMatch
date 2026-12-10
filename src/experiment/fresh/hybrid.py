"""LLM-only and Core-then-LLM search through the exact shared P1 verifier."""
from pathlib import Path
from time import perf_counter

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.llm_mapping import LLMMappingProposalProvider
from src.utils.solver_wrapper import QueryBudget
from .config import ROOT, protocol, fingerprint
from .results import result as new_result, accept, abstain
from .verification import verify, replay_proof
from .deadlines import deadline, PhaseTimeout


def provider_for(study, provider_id, config, phase):
    if study is None:
        raise ValueError("A study and verified pricing are required for live LLM calls")
    from .collection import budgeted_client
    from .workflow import read
    study = Path(study)
    pricing = read(study/"pricing.json")
    if provider_id == "qwen3_8b":
        # Optional Qwen is cache-only: no unaccounted external GPU job is started.
        from src.llm.base import LLMClient
        class CacheOnly(LLMClient):
            model_name = "Qwen/Qwen3-8B"
            def call(self, prompt):
                raise RuntimeError("Qwen needs a validated, pre-accounted cache")
        client = CacheOnly()
        revision = config["hybrid"]["qwen_revision"]
    else:
        client, revision = budgeted_client(study, phase, settings=config), None
    return LLMMappingProposalProvider(client, provider_id=provider_id, model_revision=revision,
        prompt_path=ROOT/config["llm"]["prompt_path"], schema_path=ROOT/config["llm"]["schema_path"],
        cache_dir=study/"mapping_cache_v2"/provider_id, max_proposals=config["llm"]["max_proposals"],
        input_usd_per_million_tokens=pricing["input_usd_per_million"],
        output_usd_per_million_tokens=pricing["output_usd_per_million"])


def timed_propose(provider, ref, cand, seconds, *, cache_only=False):
    try:
        with deadline(seconds):
            return (provider.propose_cached if cache_only else provider.propose)(ref, cand)
    except PhaseTimeout as exc:
        raise TimeoutError("llm_time_limit") from exc


def evaluate(record, method, *, seconds=120, settings=None, study=None, providers=None, phase="main"):
    config = protocol(settings)
    if seconds != config["resources"]["llm_comparison_seconds"]:
        raise ValueError("LLM comparisons require the registered 120-second budget")
    started, cached_seconds = perf_counter(), 0.0
    decision = new_result(record, method, scope="declared_proposals")
    decision.update(mapping_source="llm", protocol_sha256=fingerprint(config), projection="P1", proposals=[])
    if record["candidate_ir"] is None:
        return abstain(decision, record.get("collection_status", "candidate_absent"), "absent")
    if method.startswith("hybrid_"):
        from .method import evaluate as core
        try:
            with deadline(config["hybrid"]["core_seconds"]):
                core_result = core(record, "g1_p1_graph_feedback", seconds=config["hybrid"]["core_seconds"], settings=config)
        except PhaseTimeout:
            core_result = abstain(new_result(record, "g1_p1_graph_feedback"), "core_phase_time_limit")
            core_result.update(elapsed_seconds=config["hybrid"]["core_seconds"], telemetry_complete=False)
            for field in ("hypotheses", "pruned", "verifier_calls", "solver_calls", "counterexamples"):
                core_result[field] = None
        decision["core_result"] = {k: core_result[k] for k in ("verdict", "reason", "elapsed_seconds", "first_certificate_seconds")}
        decision["core_telemetry_complete"] = core_result.get("telemetry_complete", True)
        for field in ("hypotheses", "pruned", "verifier_calls", "solver_calls", "counterexamples"):
            decision[field] = core_result[field] or 0
        if core_result["verdict"] in {"certified", "disproved"}:
            decision.update(core_result)
            decision.update(method=method, mapping_source="core", core_eligible=False, certified_rescue=False)
            return decision
        decision.update(core_eligible=True, certified_rescue=False)
    else:
        decision["core_eligible"] = None
    ref, cand = ir_from_dict(record["reference_ir"]), ir_from_dict(record["candidate_ir"])
    provider_ids = ["qwen3_8b", "gpt_oss_120b"] if method == "hybrid_cascade" else [
        "qwen3_8b" if method == "hybrid_qwen" else "gpt_oss_120b"]
    llm_spent = 0.0
    for provider_id in provider_ids:
        remaining = seconds-(perf_counter()-started)-cached_seconds
        allowance = min(config["hybrid"]["llm_max_seconds"]-llm_spent,
                        remaining-config["hybrid"]["verification_reserved_seconds"])
        before = perf_counter()
        try:
            provider = (providers or {}).get(provider_id) or provider_for(study, provider_id, config, phase)
            batch = timed_propose(provider, ref, cand, allowance,
                                  cache_only=provider_id == "qwen3_8b" and not providers)
        except (TimeoutError, ValueError, RuntimeError, OSError) as exc:
            decision["reason"] = str(exc)
            decision.update(telemetry_complete=False, cost_usd=None, actual_cost_usd=None)
            break
        duration = perf_counter()-before
        latency = max(duration, batch.latency_seconds)
        llm_spent += latency
        if batch.cache_hit:
            cached_seconds += max(0.0, latency-duration)
        decision["proposals"].append(batch.to_dict())
        decision["input_tokens"] += batch.input_tokens
        decision["output_tokens"] += batch.output_tokens
        if decision["cost_usd"] is not None:
            decision["cost_usd"] += batch.cost_usd or 0.0
        if decision["actual_cost_usd"] is not None:
            decision["actual_cost_usd"] += 0.0 if batch.cache_hit else batch.cost_usd or 0.0
        if batch.schema_status == "provider_failure" or batch.cost_usd is None:
            decision["telemetry_complete"] = False
            decision["cost_usd"] = decision["actual_cost_usd"] = None
        if latency > allowance or llm_spent > config["hybrid"]["llm_max_seconds"]:
            decision["reason"] = "llm_time_limit"
            break
        if batch.schema_status != "valid":
            decision["reason"] = batch.error_code or batch.schema_status
            continue
        budget = QueryBudget(max(0.0, seconds-(perf_counter()-started)-cached_seconds))
        for proposal in batch.proposals:
            if budget.remaining <= 0:
                break
            mapping = {"direction": "reference_from_candidate", "expressions": proposal.reference_from_candidate}
            decision["hypotheses"] += 1
            try:
                decision["verifier_calls"] += 1
                proof = verify(record["reference_ir"], record["candidate_ir"], mapping, budget, settings=config)
                if proof["verdict"] == "certified" and replay_proof(record["reference_ir"], record["candidate_ir"], proof):
                    elapsed = perf_counter()-started+cached_seconds
                    if elapsed < seconds:
                        accept(decision, proof, elapsed)
                        decision["certified_rescue"] = decision.get("core_eligible") is True
                        break
                decision["reason"] = "proposal_not_certified"
            except (ValueError, KeyError, TypeError) as exc:
                decision["reason"] = str(exc)
        decision["solver_calls"] += len(budget.calls)
        if decision["verdict"] == "certified":
            break
    decision["elapsed_seconds"] = perf_counter()-started+cached_seconds
    decision["wall_seconds"] = perf_counter()-started
    if decision["elapsed_seconds"] >= seconds:
        abstain(decision, "pair_time_limit")
    if decision.get("core_telemetry_complete") is False:
        decision["telemetry_complete"] = False
    return decision
