"""Bounded, resumable evaluation for the registered ReformMatch v7 comparisons."""
from collections import Counter, defaultdict
from decimal import Decimal
import os
import random
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import z3

from src.experiment.fresh import exact, workflow
from src.experiment.fresh.analysis import classification, label_for, paired_bootstrap
from src.experiment.fresh.results import accept, abstain, result
from src.utils.solver_wrapper import QueryBudget
from tools import fresh_v6_run as previous
from . import data, verifier

FULL = "reformmatch_v7"
VERIFIER_ONLY = "reformmatch_v7_verifier"
OLD = previous.OLD
V6 = previous.FULL
EXTERNALS = ("sover_shared_v7", "equivamap_shared_v7")
CONTROLS = (OLD, *EXTERNALS)
SUPPLIED = (previous.CONTROL, OLD, V6, FULL)
LOCAL_DISCOVERY = (OLD, V6, VERIFIER_ONLY, FULL)
DISCOVERY = (*LOCAL_DISCOVERY, *EXTERNALS, *previous.SOLVERS, previous.HYBRID)
DESIGN = {"minimum_effect": 0.05, "repeats": 10000, "confidence": 0.95, "external_confidence": 0.975,
          "unit": "ancestor_id", "attempts": 1, "controls": list(CONTROLS),
          "primary": "controlled_nonempty_positive_discovery"}
AUDIT_SECONDS = 65


def propose_and_verify(record, name, proposals, seconds, config):
    row = result(record, name, scope="declared_proposals")
    if record["candidate_ir"] is None:
        return abstain(row, record.get("collection_status", "candidate_absent"), "absent")
    evaluator = verifier.Verifier()
    start, latest = perf_counter(), 0.0
    for entry in proposals:
        arrival = entry["arrival_seconds"]
        if not latest <= arrival <= seconds:
            raise ValueError("Out-of-order or over-budget proposal")
        latest = arrival
        remaining = seconds - arrival - (perf_counter() - start)
        if remaining <= 0:
            break
        budget = QueryBudget(remaining)
        row["hypotheses"] += 1
        row["verifier_calls"] += 1
        try:
            proof = evaluator.verify(record["reference_ir"], record["candidate_ir"], entry["mapping"], budget, settings=config)
            if (proof["verdict"] == "certified" and verifier.replay(record["reference_ir"], record["candidate_ir"], proof)
                    and budget.remaining > 0):
                accept(row, proof, min(seconds, arrival + perf_counter() - start))
                break
        except exact.Incomplete as exc:
            row["reason"] = str(exc)
        finally:
            row["solver_calls"] += len(budget.calls)
    row["elapsed_seconds"] = min(seconds, latest + perf_counter() - start)
    row["verification_paths"] = dict(evaluator.paths)
    return row


def assessment(record, proof):
    if proof["kind"] in {"emptiness_mismatch", "pair_emptiness"}:
        return previous.assessment(record, proof)
    ref, cand, mapping = record["reference_ir"], record["candidate_ir"], proof["mapping"]
    replayed = verifier.replay(ref, cand, proof)
    evidence = data.audit_mapping(ref, cand, mapping)
    expected = evidence["label"]
    return {"replay": replayed, "oracle": evidence,
            "agreement": None if expected is None else expected is (proof["verdict"] == "certified")}


def worker(conn, operation, args):
    if operation not in {"v7_core", "v7_shared", "v7_audit"}:
        previous.worker(conn, operation, args)
        return
    if os.name == "posix":
        os.setsid()
    try:
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)
        conn.send("ready")
        if operation == "v7_core":
            value = verifier.evaluate(**args)
        elif operation == "v7_shared":
            value = propose_and_verify(**args)
        else:
            value = assessment(**args)
        conn.send({"value": value})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def bounded(operation, args, seconds, memory_mb=4096):
    with patch.object(workflow, "child", worker):
        response = workflow.bounded(operation, args, seconds, memory_mb)
    error = response.get("error")
    if error and error not in {"worker_wall_clock_limit", "worker_cpu_limit", "worker_memory_limit"}:
        raise RuntimeError(f"{operation}: {error}")
    return response


def check(record, row, out):
    if row["evidence_type"] != "exact" or row["verdict"] not in {"certified", "disproved"}:
        return row
    reply = bounded("v7_audit", {"record": record, "proof": row["proof"]}, AUDIT_SECONDS)
    evidence = reply.get("value")
    if evidence is not None and (not evidence["replay"] or evidence["agreement"] is False):
        workflow.write(out.parents[1] / "invalidated.json", {"decision": row, "independent": evidence})
        raise ValueError("Independent evidence contradiction: " + row["record_id"])
    row["independent_audit"] = evidence
    row["oracle_agreement"] = evidence["agreement"] if evidence else None
    if not evidence or evidence["agreement"] is not True:
        row["unverified_proof"] = row["proof"]
        abstain(row, reply.get("error", "independent_oracle_unknown"))
    else:
        row["replay_passed"] = True
    return row


def operations(row, method_n, task, seconds, config, study, streams):
    core = {"record": row, "task": task, "budget_seconds": seconds, "config": config, "study": study}
    if method_n in {FULL, VERIFIER_ONLY}:
        return "v7_core", dict(core, indexed=method_n == FULL)
    if method_n in EXTERNALS:
        return "v7_shared", {"record": row, "name": method_n, "config": config,
                             "seconds": seconds, "proposals": streams[method_n]}
    if method_n in previous.SOLVERS:
        return "native", {"record": row, "method": method_n, "settings": config, "study": study, "seconds": seconds}
    return "core", dict(core, name=method_n)


def records_in_shard(records, shard, shards):
    expected = sorted({r["ancestor_id"] for r in records})
    permitted = set(expected[shard::shards])
    return [r for r in records if r["ancestor_id"] in permitted]


def run(records, out, study, config, *, offline=False):
    decisions = []
    with patch.object(previous, "checked", check), patch.object(previous, "bounded", bounded):
        for case in records:
            if (out.parents[1] / "invalidated.json").exists():
                raise ValueError("Independent evidence contradiction suspended this study")
            for row_task, seconds in (("supplied", 30), ("discovery", 120)):
                if row_task == "discovery" and not label_for(case, row_task) and case["cohort"] == "controlled":
                    continue
                row = previous.normalized_record(case, row_task)
                names = SUPPLIED if row_task == "supplied" else LOCAL_DISCOVERY if offline else DISCOVERY
                ordered = list(names)
                random.Random(previous.v5.digest([row["record_id"], row_task, 20261202])).shuffle(ordered)
                streams = {}
                if row_task == "discovery" and not offline:
                    for method in EXTERNALS:
                        key = method.split("_", 1)[0]
                        stream = previous.proposals_for(out, row, key, study, config)
                        streams[method] = stream["proposals"]
                for method_n in ordered:
                    operation, args = operations(row, method_n, row_task, seconds, config, study, streams)
                    execute = lambda: bounded(operation, args, seconds)
                    row_answer = previous.cached_decision(out, row, method_n, row_task, execute,
                                                          paid=method_n in (*previous.SOLVERS, previous.HYBRID))
                    decisions.append(row_answer)
    return decisions


def validate_rows(records, decisions, *, offline=False):
    expected = {(r["record_id"], name, "supplied") for r in records for name in SUPPLIED}
    for r in records:
        if r["cohort"] == "natural" or label_for(r, "discovery") is True:
            expected.update((r["record_id"], method, "discovery") for method in (LOCAL_DISCOVERY if offline else DISCOVERY))
    keys = {(d["record_id"], d["method"], d["task"]) for d in decisions}
    if len(keys) != len(decisions) or keys != expected:
        raise ValueError("Extra, duplicate, or missing pair × method × task outputs")
    for row in decisions:
        if row["evidence_type"] == "exact" and row["verdict"] in {"certified", "disproved"} and not (
                row.get("proof") and row.get("replay_passed") and row.get("oracle_agreement") is True):
            raise ValueError("Independent check unavailable for a decided row")


def analyze(records, decisions, *, offline=False):
    validate_rows(records, decisions, offline=offline)
    ids = {r["record_id"]: r for r in records}
    subsets = set(r["cohort"] for r in records)
    if len(subsets) != 1:
        raise ValueError("Controlled and natural results require separate analyses")
    cohort = next(iter(subsets))
    groups, supplied = defaultdict(list), defaultdict(dict)
    proof_times = defaultdict(list)
    eligible = [r for r in records if label_for(r, "discovery") is True]
    positive_ids = {r["record_id"] for r in eligible}
    discovery = [r for r in decisions if r["task"] == "discovery"]
    for row in decisions:
        key, name, verdict = row["record_id"], row["method"], row["verdict"]
        if row["task"] == "supplied":
            supplied[name][key] = verdict
        elif key in positive_ids:
            groups[name].append((ids[key]["ancestor_id"], verdict))
            if verdict == "certified" and row.get("first_certificate_seconds") is not None:
                proof_times[name].append(row["first_certificate_seconds"])
    coverage = {}
    for name, rows in groups.items():
        per_base = defaultdict(list)
        for base, verdict in rows:
            per_base[base].append(verdict == "certified")
        coverage[name] = {"certified": sum(sum(values) for values in per_base.values()), "pairs": len(rows),
                          "bases": len(per_base), "coverage": mean(mean(values) for values in per_base.values()),
                          "median_seconds": median(proof_times[name]) if proof_times[name] else None}
    labels = [label_for(row, "supplied") for row in records]
    classified = {name: classification(labels, [answers[row["record_id"]] for row in records])
                  for name, answers in supplied.items()}
    if any(row["fp"] or row["fn_decided"] for row in classified.values()):
        raise ValueError("A decided supplied mapping contradicts the independent labels")
    contrasts = {}
    if cohort == "controlled" and not offline:
        for name in CONTROLS:
            confidence = DESIGN["confidence"] if name == OLD else DESIGN["external_confidence"]
            contrasts[name] = paired_bootstrap(
                eligible, discovery, full=FULL, control=name, repeats=DESIGN["repeats"],
                seed=20261202, minimum_effect=DESIGN["minimum_effect"], confidence=confidence)
            contrasts[name]["confidence"] = confidence
    return {"cohort": cohort, "records": len(records), "decisions": len(decisions),
            "positive_bases": len({r["ancestor_id"] for r in eligible}),
            "coverage": coverage, "supplied": classified, "contrasts": contrasts,
            "criterion_met": bool(contrasts) and all(r["clear_improvement"] for r in contrasts.values()),
            "native_outcomes": {m: dict(Counter(r["verdict"] for r in discovery if r["method"] == m))
                                for m in previous.SOLVERS},
            "undecided_reasons": {m: dict(Counter(r["reason"] for r in discovery
                                if r["method"] == m and r["verdict"] == "unknown")) for m in DISCOVERY}}


def cost_totals(study, limits):
    from src.experiment.fresh import collection, costs
    if not (study / "budget.json").is_file():
        return collection.budget_status(study)
    costs.close_bounds(study)
    report = collection.budget_status(study)
    by_phase = {k: Decimal(0) for k in limits if k != "total"}
    for request in workflow.read(study / "budget.json")["requests"].values():
        spent = request["actual_usd"] if request["status"] == "settled" else request["reserved_usd"]
        by_phase[request["phase"]] += Decimal(str(spent))
    if not report["reconciled"] or any(value > limits[name] for name, value in by_phase.items()) or sum(by_phase.values()) > limits["total"]:
        raise ValueError("Request ledger exceeds the approved limit")
    return report | {"upper_by_phase": {name: str(value) for name, value in by_phase.items()}}
