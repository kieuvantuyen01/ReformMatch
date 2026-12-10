"""Run the ICISN verifier ablation with v5's clock, worker and evidence format."""
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from src.experiment.fresh import exact, method, verification, workflow
from src.experiment.fresh.oracle import audit, audit_emptiness
from src.experiment.fresh.results import accept, abstain, result
from src.utils.solver_wrapper import QueryBudget

from tools import fresh_v5_confirmation as v5
from tools import fresh_v6_data as data
from tools import fresh_v6_verifier as enhanced

ARMS = ("reformmatch_v5", "reformmatch_v6_witness", "reformmatch_v6")
COMPARATORS = ("equivamap", "sover")
SOLVERS = ("equivamap_native", "sover_native")
FULL, OLD = ARMS[-1], ARMS[0]
CONTROL = "basic_checker"
HYBRID = "hybrid_gpt_oss"


def source_files():
    root = v5.ROOT / "tools"
    return {p.name: v5.sha(p) for p in sorted(root.glob("fresh_v6*.py"))} | {
        "fresh_v5_supplied_orsmt.py": v5.sha(root / "fresh_v5_supplied_orsmt.py"),
    }


def settings(study):
    config = v5.read(v5.PROTOCOL)
    # Independent journal; the previous study's reconciled upper bound is
    # verified before activation. All three buckets are hard limits.
    config["budget_usd"] = {"total": 20, "pilot": 4, "main": 15, "reserve": 1}
    selection = study / "selection.json"
    if selection.is_file():
        chosen = v5.read(selection)
        large_max = chosen.get("large_max_variables")
        if large_max is not None:
            config["independent"].update(max_variables=large_max,
                                         selection="ranked_reserves_after_reference_review")
        if chosen.get("review_mode") == data.AGENT_MODE:
            config["independent"].update(reference_review=data.AGENT_MODE,
                                         output_annotation="two_blind_agents_and_agent_adjudication")
    return config


def normalized_record(record, task):
    clean = {k: record[k] for k in ("record_id", "reference_ir", "candidate_ir")}
    if "collection_status" in record:
        clean["collection_status"] = record["collection_status"]
    if task in {"supplied", "region"}:
        clean["supplied_mapping"] = record.get("supplied_mapping")
    return clean


def assessment(record, proof, *, region=False):
    replayed = enhanced.replay(record["reference_ir"], record["candidate_ir"], proof)
    if proof["kind"] not in {"emptiness_mismatch", "pair_emptiness"}:
        oracle = audit(record["reference_ir"], record["candidate_ir"], proof["mapping"])
        expected = oracle["label"]
        if region:
            scope = oracle["profile"].get("feasible_projected")
            return {"replay": replayed, "oracle": oracle, "agreement": scope == proof["profile"]["feasible_projected"]
                    if scope in {"true", "false"} else None}
    else:
        oracle = audit_emptiness(record["reference_ir"], record["candidate_ir"])
        if proof["kind"] == "pair_emptiness" and proof["verdict"] == "certified":
            expected = (True if oracle["reference_nonempty"] is oracle["candidate_nonempty"] is False
                        else False if True in (oracle["reference_nonempty"], oracle["candidate_nonempty"]) else None)
        else:
            expected = oracle["label"]
            if proof["kind"] == "pair_emptiness" and oracle["reference_nonempty"] is oracle["candidate_nonempty"] is not None:
                expected = True
    return {"replay": replayed, "oracle": oracle,
            "agreement": None if expected is None else expected is (proof["verdict"] == "certified")}


def core(record, name, task, budget_seconds, config, study):
    if name in {OLD, CONTROL, HYBRID}:
        mapped = {OLD: "g1_p1_graph_feedback", CONTROL: "g0_p0", HYBRID: HYBRID}[name]
        row = method.evaluate(record, mapped, task=task, seconds=budget_seconds, settings=config, study=study)
    else:
        verifier = enhanced.Verifier(with_binary=name == FULL)
        with patch.object(verification, "verify", verifier.verify), patch.object(verification, "replay_proof", enhanced.replay):
            row = method.evaluate(record, "g1_p1_graph_feedback", task=task, seconds=budget_seconds, settings=config)
        row["verification_paths"] = dict(verifier.paths)
    row["method"] = name
    return row


def proposal_collection(record, name, study, seconds, config, journal):
    from src.experiment.fresh import external
    stream = []

    def capture(pair, raw, calls, decision, unused_config):
        mapping = external.normalize_external_mapping(raw, pair)
        stream.append({"mapping": mapping, "arrival_seconds": calls.elapsed})
        workflow.write(journal, stream)
        return False

    with patch.object(external, "_shared", capture):
        row = external.evaluate(record, f"{name}_proposals_p1", study=study, seconds=seconds, settings=config)
    return {"proposals": stream, "telemetry": row}


def score_proposals(record, name, proposals, seconds, config):
    row = result(record, name, scope="declared_proposals")
    if record["candidate_ir"] is None:
        return abstain(row, record.get("collection_status", "candidate_absent"), "absent")
    verifier = enhanced.Verifier(with_binary=True) if name.endswith("_v6") else None
    verify = verifier.verify if verifier else enhanced.V5_VERIFY
    verification_started = perf_counter()
    previous = 0.0
    for entry in proposals:
        arrival = entry["arrival_seconds"]
        if not previous <= arrival <= seconds:
            raise ValueError("Invalid or unsorted proposal arrival times")
        previous = arrival
        available = seconds - arrival - (perf_counter() - verification_started)
        if available <= 0:
            break
        budget = QueryBudget(available)
        row["hypotheses"] += 1
        row["verifier_calls"] += 1
        try:
            proof = verify(record["reference_ir"], record["candidate_ir"], entry["mapping"], budget, settings=config)
            if (proof["verdict"] == "certified" and enhanced.replay(record["reference_ir"], record["candidate_ir"], proof)
                    and budget.remaining > 0):
                accept(row, proof, min(seconds, arrival + perf_counter() - verification_started))
                break
        except exact.Incomplete as exc:
            row["reason"] = str(exc)
        finally:
            row["solver_calls"] += len(budget.calls)
    row["elapsed_seconds"] = min(seconds, previous + perf_counter() - verification_started)
    if verifier:
        row["verification_paths"] = dict(verifier.paths)
    return row


def worker(conn, operation, args):
    if os.name == "posix":
        os.setsid()
    try:
        import z3
        from src.experiment.fresh import external
        from tools.fresh_v5_supplied_orsmt import audit_pair
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)
        conn.send("ready")
        if operation == "core":
            value = core(**args)
        elif operation == "proposals":
            value = proposal_collection(**args)
        elif operation == "shared":
            value = score_proposals(**args)
        elif operation == "native":
            value = external.evaluate(**args)
        elif operation == "region":
            value = audit_pair(**args)
        elif operation == "v6_region":
            value = enhanced.region_only(**args, budget=QueryBudget(30))
        elif operation == "audit":
            value = assessment(**args)
        elif operation == "emptiness":
            value = enhanced.empty_status(**args, budget=QueryBudget(30))
        elif operation == "nonempty":
            value = audit_emptiness(**args)
        else:
            raise ValueError("Unregistered worker operation " + operation)
        conn.send({"value": value})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def bounded(operation, args, seconds, memory_mb=4096):
    with patch.object(workflow, "child", worker):
        response = workflow.bounded(operation, args, seconds, memory_mb)
    err = response.get("error", "")
    if err and err not in {"worker_wall_clock_limit", "worker_cpu_limit", "worker_memory_limit"}:
        raise RuntimeError(f"{operation}: {err}")
    return response


def checked(record, row, output):
    proof = row.get("proof")
    if row["evidence_type"] == "exact" and row["verdict"] in {"certified", "disproved"}:
        response = bounded("audit", {"record": record, "proof": proof}, 65)
        evidence = response.get("value")
        if evidence is not None and (evidence["replay"] is not True or evidence["agreement"] is False):
            workflow.write(output / "invalidated.json", {"decision": row, "audit": evidence})
            raise ValueError("Independent evidence contradiction: " + row["record_id"])
        if evidence is None or evidence["agreement"] is not True:
            row["unverified_proof"] = proof
            abstain(row, response.get("error", "independent_oracle_unknown"))
        row["independent_audit"] = evidence
        row["oracle_agreement"] = evidence["agreement"] if evidence else None
        row["replay_passed"] = evidence["replay"] is True if evidence else False
    return workflow.serializable_decision(row)


def cached_decision(output, record, name, task, run, *, paid=False):
    key = v5.digest([record["record_id"], name, task])
    path = output / "decisions" / (key + ".json")
    if path.exists():
        row = workflow.read(path)
        if (row["record_id"], row["method"], row["task"]) != (record["record_id"], name, task):
            raise ValueError("Checkpoint identity mismatch")
        return row
    dispatched = output / "dispatches" / (key + ".json")
    if paid and dispatched.exists():
        row = abstain(result(record, name, task), "interrupted_task_not_retried")
        if name in SOLVERS:
            row["evidence_type"] = "native"
    else:
        if paid:
            workflow.write(dispatched, {"record_id": record["record_id"], "method": name})
        answer = run()
        row = answer.get("value")
        if row is None:
            row = abstain(result(record, name, task), answer["error"])
            if name in SOLVERS:
                row["evidence_type"] = "native"
    workflow.write(path, checked(record, row, output))
    return workflow.read(path)


def proposals_for(output, record, name, study, config):
    key = v5.digest([record["record_id"], name])
    directory = output / "proposals"
    path = directory / (key + ".json")
    journal = directory / (key + ".partial.json")
    dispatched = directory / (key + ".dispatch.json")
    if path.exists():
        value = workflow.read(path)
        if (value["record_id"], value["proposer"]) != (record["record_id"], name):
            raise ValueError("Proposal journal identity changed")
        return value
    if dispatched.exists():
        answer = {"error": "interrupted_task_not_retried"}
    else:
        workflow.write(dispatched, {"record_id": record["record_id"], "proposer": name})
        answer = bounded("proposals", dict(record=record, name=name, study=study, seconds=120, config=config,
                                           journal=journal), 120)
    value = answer.get("value") or {"proposals": workflow.read(journal) if journal.exists() else [],
                                   "error": answer["error"]}
    value.update(record_id=record["record_id"], proposer=name)
    workflow.write(path, value)
    return value


def run_rows(records, output, study, *, diagnostic=False):
    import random
    config = settings(study)
    decisions, regions, emptiness, streams = [], [], [], []
    for row in records:
        ref, cand = row["reference_ir"], row["candidate_ir"]
        for task, seconds in ([("supplied", 30)] if diagnostic else [("supplied", 30), ("discovery", 120)]):
            record = normalized_record(row, task)
            variants = list(ARMS) + ([CONTROL] if task == "supplied" else [HYBRID, *SOLVERS])
            random.Random(v5.digest([row["record_id"], task, 20261125])).shuffle(variants)
            queue_by_name = {}
            if task == "discovery":
                for proposer in COMPARATORS:
                    stream = proposals_for(output, record, proposer, study, config)
                    streams.append(stream)
                    for arm in ("v5", "v6"):
                        queue_by_name[f"{proposer}_shared_{arm}"] = stream["proposals"]
                variants.extend(queue_by_name)
            for name in variants:
                if name in queue_by_name:
                    operation = "shared"
                    args = dict(record=record, name=name, proposals=queue_by_name[name], seconds=seconds, config=config)
                elif name in SOLVERS:
                    operation = "native"
                    args = dict(record=record, method=name, study=study, settings=config, seconds=seconds)
                else:
                    operation = "core"
                    args = dict(record=record, name=name, task=task, budget_seconds=seconds, config=config, study=study)
                decisions.append(cached_decision(output, record, name, task, lambda: bounded(operation, args, seconds),
                                                 paid=name in {*SOLVERS, HYBRID}))
        if not diagnostic and cand is not None:
            key = v5.digest(row["record_id"])
            path = output / "regions" / (key + ".json")
            if not path.exists():
                mapping = row.get("supplied_mapping")
                args = dict(reference=ref, candidate=cand)
                independent = bounded("nonempty", args, 65)
                proof = bounded("emptiness", args, 30).get("value")
                validated = None
                if proof:
                    check = checked(normalized_record(row, "region"),
                                    accept(result(row, "pair_emptiness", "region"), proof, 0), output)
                    validated = check["proof"]
                orsmt = bounded("region", dict(**args, mapping=mapping), 30) if mapping else {"error": "missing_supplied_mapping"}
                local = bounded("v6_region", dict(**args, mapping=mapping, settings=config), 30)
                proof = local.get("value")
                local_evidence = {"outcome": "unknown", "reason": local.get("error", "unresolved")}
                if proof and proof["profile"]["feasible_projected"] in {"true", "false"}:
                    verified = bounded("audit", {"record": row, "proof": proof, "region": True}, 65).get("value")
                    if verified and (not verified["replay"] or verified["agreement"] is False):
                        workflow.write(output / "invalidated.json", {"record_id": row["record_id"], "region": proof, "audit": verified})
                        raise ValueError("Independent region evidence contradiction")
                    local_evidence.update(proof=proof, audit=verified)
                    if verified and verified["agreement"] is True:
                        local_evidence["outcome"] = proof["profile"]["feasible_projected"]
                workflow.write(path, {"record_id": row["record_id"], "orsmt": orsmt,
                                     "reformmatch": local_evidence, "emptiness": validated, "independent": independent})
            value = workflow.read(path)
            regions.append({k: value[k] for k in ("record_id", "orsmt", "reformmatch")})
            emptiness.append({k: value[k] for k in ("record_id", "emptiness", "independent")})
    return {"decisions": decisions, "regions": regions, "emptiness": emptiness, "proposal_streams": streams}
