"""Actual pinned EquivaMap driver, native output and separate P1 component run.

Fixtures use fixed synthetic responses to test the adapter, NOT model accuracy.
The metadata-only PublishedLabel adapter is deliberately not used here.
"""
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import json
import math

from .workflow import read, write, file_hash, ROOT


def _verdict(value):
    """Map a baseline's vocabulary without turning abstention into a negative."""
    if value in {"certified", "equivalent"}:
        return "certified"
    if value in {"disproved", "faulty"}:
        return "disproved"
    if value in {"absent"}:
        return "absent"
    # ``unsupported``, ``unresolved`` and adapter failures are all lack of a
    # conclusion for this endpoint.  They must remain visible as unknown.
    return "unknown"


def _common_baseline_result(record, method, details, verdict, elapsed, *, reason=None):
    from .results import result as new_result, abstain
    decision = new_result(record, method, task="supplied", scope="provided_mapping",
                          evidence_type="heuristic")
    decision.update(mapping_source="baseline", verdict=verdict,
                    reason=reason or ("baseline_decision" if verdict in {"certified", "disproved"}
                                      else "baseline_unresolved"),
                    details=details, elapsed_seconds=elapsed,
                    replay_passed=False, telemetry_complete=True)
    if verdict == "absent":
        abstain(decision, reason or "candidate_absent", "absent")
        decision["details"] = details
    return decision


def evaluate_internal(record, method, *, study=None, phase="main", settings=None, seconds=30):
    """Evaluate a supplied-map pair with a pinned heuristic/reimplementation.

    This endpoint deliberately reports the baseline's native decision as a
    heuristic observation.  Only the Core/P1 endpoint can emit an exact proof.
    """
    started = perf_counter()
    if record.get("candidate_ir") is None:
        return _common_baseline_result(record, method, {"reason": "candidate_absent"},
                                       "absent", perf_counter()-started, reason="candidate_absent")
    from src.benchmark.baselines.token_match import ExactMatchBaseline
    from src.benchmark.baselines.canonical_match import CanonicalMatchBaseline
    from src.benchmark.baselines.containment import NaiveContainmentBaseline
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.experiment.adapters.common import Pair
    from src.experiment.adapters.ra_adapter import RAAdapter
    reference, candidate = ir_from_dict(record["reference_ir"]), ir_from_dict(record["candidate_ir"])
    details, native = {}, "unsupported"
    if method == "exact_match":
        answer = ExactMatchBaseline().evaluate(reference, candidate)
        native, details = answer.verdict, answer.details
    elif method == "canonical_match":
        answer = CanonicalMatchBaseline().evaluate(reference, candidate)
        native, details = answer.verdict, answer.details
    elif method == "naive_containment":
        answer = NaiveContainmentBaseline().evaluate(reference, candidate)
        native, details = answer.verdict, answer.details
    elif method == "refai_ahmed_reimplementation":
        if study is None or not Path(study, "ra_threshold.json").exists():
            raise ValueError("Select the Refai--Ahmed threshold on development before running it")
        selected = read(Path(study, "ra_threshold.json"))
        if selected.get("development_sha256") != file_hash(Path(study, "development.json")):
            raise ValueError("Refai--Ahmed threshold is from different development data")
        threshold = float(selected["threshold"])
        pair = Pair(record["record_id"], record.get("family"), record["reference_ir"],
                    record["candidate_ir"], record.get("gold", {}).get("supplied_map"),
                    "feasible_set_and_objective_affine", record.get("supplied_mapping"))
        answer = RAAdapter(tolerance=threshold, seconds=seconds).score(pair)
        native, details = answer.outcome, {**answer.diagnostics, "threshold": threshold}
    else:
        raise ValueError(f"Unknown internal baseline: {method}")
    verdict = _verdict(native)
    details = {**details, "native_verdict": native}
    return _common_baseline_result(record, method, details, verdict,
                                   perf_counter()-started)


def evaluate_external(record, method, *, study=None, phase="main", settings=None, seconds=120, client=None):
    from .external import evaluate
    return evaluate(record, method, study=study, phase=phase, settings=settings, seconds=seconds, client=client)



def measure_ra(record, seconds=30):
    from dataclasses import asdict
    from src.experiment.adapters.common import Pair
    from src.experiment.adapters.ra_adapter import RAAdapter
    adapter = RAAdapter(tolerance=0.0, seconds=seconds)
    pair = Pair(record["record_id"], record.get("family"), record["reference_ir"], record["candidate_ir"],
                None, "feasible_set_and_objective_affine")
    measurement = adapter.measure(pair)
    score = measurement.violation_score(adapter.rule())
    if not math.isfinite(score):
        raise ValueError("Non-finite Refai--Ahmed score")
    return {"score": score, "measurement": asdict(measurement)}


def tune_ra(rows):
    """Base-averaged macro-F1; failed measurements remain abstentions."""
    from collections import defaultdict
    from statistics import mean
    from .analysis import classification
    bases = defaultdict(list)
    for row in rows:
        bases[row["ancestor_id"]].append(row)
    scores = [row["score"] for row in rows if row.get("score") is not None]
    if not scores:
        raise ValueError("No measurable development rows")
    best = None
    for threshold in sorted({0.0, *scores}):
        metrics, f1s, fprs = [], [], []
        for base_rows in bases.values():
            metric = classification([r["label"] for r in base_rows],
                ["unknown" if r.get("score") is None else
                 "disproved" if r["score"] > threshold else "certified" for r in base_rows])
            denominator = metric["equivalent_confirmation"]["denominator"]+metric["tn"]+metric["fn_decided"]
            eq_f1 = 2*metric["tn"]/denominator if denominator else 0.0
            f1s.append(((metric["f1"] or 0.0)+eq_f1)/2)
            fprs.append(metric["fpr"]["value"] or 0.0)
        key = (mean(f1s), -mean(fprs), -threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    return {"threshold": best[1], "base_macro_f1": best[0][0], "base_fpr": -best[0][1],
            "n_bases": len(bases)}


def select_ra_threshold(study, out=None):
    from .workflow import verify_data, bounded, source_hash
    from .config import protocol
    study = Path(study)
    verify_data(study)
    if (study/"freeze.json").exists():
        raise ValueError("Cannot retune a frozen method")
    records = read(study/"development.json")["records"]
    settings, rows = protocol(), []
    for record in records:
        if record["gold"].get("supplied_map") is None:
            rows.append({"record_id":record["record_id"],"ancestor_id":record["ancestor_id"],
                         "label":None,"reason":"independent_label_unknown"})
            continue
        visible = {k: record[k] for k in ("record_id", "reference_ir", "candidate_ir", "family")}
        measured = bounded("ra_measure", {"record": visible, "seconds": 30}, 30,
                           settings["resources"]["memory_mb"])
        row = {"record_id": record["record_id"], "ancestor_id": record["ancestor_id"],
               "label": record["gold"]["supplied_map"], **measured.get("value", {})}
        if "error" in measured:
            row["reason"] = measured["error"]
        from .workflow import diagnostic_json
        rows.append(diagnostic_json(row))
    answer = {"version": "ra-threshold-v2", **tune_ra(rows),
              "objective": settings["baselines"]["ra_threshold_objective"],
              "development_sha256": file_hash(study/"development.json"), "source": source_hash(),
              "n_measured": sum(r.get("score") is not None for r in rows),
              "n_skipped": sum(r.get("score") is None for r in rows),
              "measurements": rows}
    write(out or study/"ra_threshold.json", answer)
    return answer


def numeric_ir(ir):
    """Native Gurobi uses floats; keep both original rational and native inputs."""
    from copy import deepcopy
    data = deepcopy(ir)
    def number(v):
        return float(v) if str(v) in {"inf", "-inf"} else float(Fraction(str(v)))
    for v in data["variables"].values():
        for key in ("lower_bound", "upper_bound"):
            if key in v:
                v[key] = number(v[key])
    for r in data["constraints"]:
        r["coeffs"] = {n: number(v) for n, v in r["coeffs"].items()}
        r["constant"] = number(r["constant"])
    data["objective_coeffs"] = {n: number(v) for n, v in data["objective_coeffs"].items()}
    data["objective_constant"] = number(data.get("objective_constant", 0))
    return data


def check_upstream():
    from experiments.equivamap import prompting
    lock = prompting.prompt_lock()
    expected = next(b for b in read(ROOT/"configs/baselines.lock.json")["baselines"] if b["id"] == "equivamap_official")
    if lock.get("upstream_commit") != expected["commit"]:
        raise ValueError("EquivaMap commit differs from pinned source")
    applied = read(prompting.APPLIED_MANIFEST)
    for name, expected_hash in applied["files"].items():
        if file_hash(ROOT/"third_party/EquivaMap"/name) != expected_hash:
            raise ValueError("EquivaMap source differs from applied manifest")
    return lock


def fixtures(out):
    """Exercise production native/proposal adapters using fixed model responses."""
    from .config import protocol, PROTOCOL
    from .external import evaluate, check_sover
    from .design import model, variable
    from .verification import independent_audit
    from src.llm.base import LLMResponse
    from .workflow import source_hash
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new fixture directory")
    config = protocol()
    upstream = {"equivamap": check_upstream(), "sover": check_sover()}
    write(out/"pricing.json", {"model": config["llm"]["model"],
        "input_usd_per_million": 1.0, "output_usd_per_million": 1.0,
        "source": "synthetic_fixture_not_provider_price", "checked_date": "fixture"})
    class FixedClient:
        def call(self, prompt):
            return LLMResponse(json.dumps({"x": [{"constant": 1, "variable": "y"}]}),
                0.0, 10, 10, config["llm"]["model"], "fixture",
                request_parameters={"usage_reported": True})
        def call_messages(self, messages):
            return self.call(messages)
    files, passed, validated = [], True, set()
    for name, slope in (("identity", 1), ("objective_reversal", -1)):
        reference = model({"x": variable("continuous", 0, 1)}, [], {"x": 1})
        candidate = model({"y": variable("continuous", 0, 1)}, [], {"y": slope})
        record = {"record_id": name, "reference_ir": reference, "candidate_ir": candidate}
        for baseline in config["baselines"]["external"]:
            for mode in ("native", "proposals_p1"):
                method = baseline+"_"+mode
                decision = evaluate(record, method, study=out, client=FixedClient())
                expected = "certified" if slope == 1 else "disproved" if mode == "native" else "unknown"
                ok = decision["verdict"] == expected and bool(decision.get("proposals") or decision.get("native"))
                if mode == "proposals_p1" and slope == 1:
                    checked = independent_audit(record, decision["proof"]) if decision.get("proof") else {}
                    ok = ok and checked.get("replay") is True and checked.get("oracle", {}).get("label") is True
                    decision["independent_audit"] = checked
                passed = passed and ok
                if ok:
                    validated.add(method)
                target = out/(baseline+"_"+mode+"_"+name+".json")
                write(target, {"record": record, "decision": decision, "expected": expected, "passed": ok})
                files.append({"path": str(target), "sha256": file_hash(target)})
    result = {"version": "fresh-external-fixtures-v2", "baseline": "external",
              "passed": passed, "source": source_hash(), "protocol_sha256": file_hash(PROTOCOL),
              "kind": "synthetic_adapter_fixture_not_model_accuracy",
              "upstream": upstream, "validated_methods": sorted(validated), "raw_fixtures": files}
    write(out/"validation.json", result)
    if not passed:
        raise ValueError("External fixture mismatch; inspect validation.json and raw records")
    return result


def _run_baseline(study, out, methods, pilot=False, split=None):
    from .workflow import run
    selected_split = split or ("development" if pilot else "comparison")
    decisions = run(study, out, split=selected_split,
                    task="supplied" if split else "discovery", methods=methods,
                    seconds=30 if split else 120, limit=12 if pilot and not split else None)
    return {"n": len(decisions), "split": selected_split, "methods": methods, "out": str(out)}


def run_equivamap(study, out, pilot=False):
    return _run_baseline(study, out, ["equivamap_native", "equivamap_proposals_p1"], pilot)


def run_sover(study, out, pilot=False):
    return _run_baseline(study, out, ["sover_native", "sover_proposals_p1"], pilot)


def run_internal(study, out, split="development"):
    from .config import protocol
    return _run_baseline(study, out, protocol()["baselines"]["internal"], split=split)
