"""Pinned ORSMT interfaces and an explicitly adapted SOVER proposer.

Native ORSMT checks observable-region/preference relations. It is never relabelled
as an EquiCEval exact certificate. Its discovered coordinate map can separately
be passed through P1. No supplied mapping or gold label enters either search.
"""
from fractions import Fraction
import importlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from .config import ROOT, fingerprint, protocol
from .results import result, accept, abstain
from .verification import verify, replay_proof
from .deadlines import deadline, PhaseTimeout
from src.utils.solver_wrapper import QueryBudget

ORSMT_COMMIT = "bf2d2768b18acb2b45fc44432ac0028ef04efa8b"
METHODS = {"orsmt_native", "orsmt_mappings_p1", "sover_full_ir_linear_p1", "sover_affine_full_ir_p1"}


def fetch_orsmt():
    source = ROOT/"external/baselines/orsmt_official"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(source)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(source), "remote", "add", "origin", "https://github.com/ZRay1213/ORSMT.git"], check=True)
        subprocess.run(["git", "-C", str(source), "fetch", "--depth", "1", "origin", ORSMT_COMMIT], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD"], check=True)
    return check_orsmt()


def check_orsmt():
    source = ROOT/"external/baselines/orsmt_official"
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all", "--", "src"], text=True)
    if revision != ORSMT_COMMIT or dirty.strip():
        raise ValueError("ORSMT differs from the clean pinned release")
    path = str(source/"src")
    if "orsmt" in sys.modules:
        actual = Path(sys.modules["orsmt"].__file__).resolve()
        if not actual.is_relative_to((source/"src").resolve()):
            raise ValueError("A different ORSMT installation is already loaded")
    elif path not in sys.path:
        sys.path.insert(0, path)
    return {"repository": "https://github.com/ZRay1213/ORSMT", "commit": revision}


def to_orsmt(raw):
    check_orsmt()
    from orsmt.ir import Variable, LinearExpr, LinearConstraint, Objective, ModelIR
    def bound(value):
        return None if value is None or str(value) in {"inf", "-inf", "Infinity", "-Infinity"} else Fraction(str(value))
    for v in raw["variables"].values():
        if str(v.get("lower_bound")).lower() in {"inf", "+inf", "infinity", "+infinity"} or str(v.get("upper_bound")).lower() in {"-inf", "-infinity"}:
            raise ValueError("unsupported_infinite_bound_direction")
    kinds = {"int": "integer", "bin": "binary", "cont": "continuous", "real": "continuous"}
    variables = tuple(Variable(n, kinds.get(v["var_type"], v["var_type"]),
                     lb=bound(v.get("lower_bound", 0)), ub=bound(v.get("upper_bound", "inf")))
                     for n, v in raw["variables"].items())
    constraints = tuple(LinearConstraint(r["name"], LinearExpr.from_mapping(r["coeffs"], r.get("constant", 0)),
                        r["sense"], 0) for r in raw["constraints"])
    objective = Objective("min" if raw["objective_sense"] == "minimize" else "max",
                          LinearExpr.from_mapping(raw["objective_coeffs"], raw.get("objective_constant", 0)))
    return ModelIR(variables, constraints, objective, raw.get("problem_name", "model"))


def _mapping_from_alignment(reference, candidate, alignment):
    inverse = {}
    for name in candidate.variable_map:
        family, sep, suffix = name.partition("[")
        if family in alignment.family_map:
            target = alignment.family_map[family]+("["+suffix if sep else "")
            if target in inverse:
                raise ValueError("Non-injective ORSMT family alignment")
            inverse[target] = name
    if set(inverse) != set(reference.variable_map):
        raise ValueError("Incomplete ORSMT reference alignment")
    return {"direction": "reference_from_candidate", "expressions": {
        n: {"coeffs": {inverse[n]: "1"}, "constant": "0"} for n in reference.variable_map}}


def normalize_affine(raw, record, *, allow_offset=True):
    """The adapted proposer schema retains rational offsets without guessing."""
    if not isinstance(raw, dict) or set(raw) != set(record["reference_ir"]["variables"]):
        raise ValueError("incomplete_reference_mapping")
    result = {}
    allowed = set(record["candidate_ir"]["variables"])
    for name, expression in raw.items():
        if not isinstance(expression, dict) or set(expression) != {"coeffs", "constant"} or not isinstance(expression["coeffs"], dict):
            raise ValueError("invalid_affine_schema")
        if set(expression["coeffs"])-allowed:
            raise ValueError("unknown_candidate_variable")
        result[name] = {"coeffs": {n: str(Fraction(str(a))) for n, a in expression["coeffs"].items() if Fraction(str(a))},
                        "constant": str(Fraction(str(expression["constant"])))}
        if not allow_offset and Fraction(result[name]["constant"]):
            raise ValueError("offset_outside_linear_control_grammar")
    return {"direction": "reference_from_candidate", "expressions": result}


def _full_ir(record, decision, config, study, seconds, phase, client):
    from .external import Calls
    calls = Calls(study, config, phase, decision, seconds, client)
    allow_offset = decision["method"] == "sover_affine_full_ir_p1"
    visible = {side: record[side+"_ir"] for side in ("reference", "candidate")}
    prompt = (
        "Map every reference decision variable to an affine expression of candidate variables. "
        "The complete models below include all constraints, objectives, domains and bounds. "
        'Return ONLY JSON {"reference_variable":{"coeffs":{"candidate_variable":"rational"},"constant":"rational"}}. '
        +( "Retain additive offsets. " if allow_offset else "Every additive constant must be zero. ")+
        "Use only declared candidate variables. Return {} if unresolved. "
        "A proposal must cover both feasible domains and preserve a positive-affine objective on their joint domain.\n"
        +json.dumps(visible, sort_keys=True))
    for attempt in range(2):
        try:
            response = calls.complete(prompt, salt=f"{decision['method']}:v1:{attempt}")
        except Exception:
            decision.update(telemetry_complete=False, cost_usd=None, actual_cost_usd=None)
            raise
        decision.update(elapsed_seconds=calls.elapsed, wall_seconds=perf_counter()-calls.started)
        try:
            raw = json.loads(response.text)
            mapping = normalize_affine(raw, record, allow_offset=allow_offset)
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            decision["reason"] = f"invalid_proposal:{exc}"
            decision["proposals"].append({"attempt": attempt, "error": str(exc), "raw": response.text})
            prompt += "\nPrevious response was invalid. Return the requested JSON schema."
            continue
        decision["proposals"].append({"attempt": attempt, "mapping": mapping})
        decision["hypotheses"] += 1
        decision["verifier_calls"] += 1
        budget = QueryBudget(calls.remaining)
        proof = verify(record["reference_ir"], record["candidate_ir"], mapping, budget, settings=config)
        decision["solver_calls"] += len(budget.calls)
        if proof["verdict"] == "certified" and replay_proof(record["reference_ir"], record["candidate_ir"], proof) and calls.remaining > 0:
            accept(decision, proof, calls.elapsed)
            break
        decision["reason"] = "proposal_not_certified"
        prompt += "\nPrevious proposal was not certified. Review all rows and domains.\n"+json.dumps(raw, sort_keys=True)
    decision.update(elapsed_seconds=calls.elapsed, wall_seconds=perf_counter()-calls.started)
    if calls.remaining <= 0:
        abstain(decision, "pair_time_limit")
    return decision


def evaluate(record, method, *, seconds=120, settings=None, study=None, phase="main", client=None):
    config = protocol(settings)
    if method not in METHODS or seconds != 120:
        raise ValueError("Supplementary baselines require their registered 120-second task")
    native = method == "orsmt_native"
    decision = result(record, method, scope="orsmt_aligned_observables" if native else "declared_proposals",
                      evidence_type="native" if native else "exact")
    decision.update(mapping_source=method, protocol_sha256=fingerprint(config), proposals=[], requests=[])
    if record.get("candidate_ir") is None:
        return abstain(decision, record.get("collection_status", "candidate_absent"), "absent")
    started = perf_counter()
    try:
        with deadline(seconds):
            if method in {"sover_full_ir_linear_p1", "sover_affine_full_ir_p1"}:
                decision["implementation"] = "adapted SOVER-inspired full-IR proposer; not official SOVER"
                return _full_ir(record, decision, config, study, seconds, phase, client)
            decision["upstream"] = check_orsmt()
            from orsmt.alignment import align_variable_families
            from orsmt.verify import Verifier
            reference, candidate = to_orsmt(record["reference_ir"]), to_orsmt(record["candidate_ir"])
            alignment = align_variable_families(reference, candidate, semantic_mode="all_variables")
            decision["alignment"] = {"family_map": dict(alignment.family_map), "reason": alignment.reason}
            if not alignment.available:
                return abstain(decision, alignment.reason or "alignment_unresolved")
            if not native:
                mapping = _mapping_from_alignment(reference, candidate, alignment)
                decision.update(hypotheses=1, verifier_calls=1)
                budget = QueryBudget(max(0.0, seconds-(perf_counter()-started)))
                proof = verify(record["reference_ir"], record["candidate_ir"], mapping, budget, settings=config)
                decision["solver_calls"] = len(budget.calls)
                if proof["verdict"] == "certified" and replay_proof(record["reference_ir"], record["candidate_ir"], proof):
                    accept(decision, proof, perf_counter()-started)
                else:
                    abstain(decision, "proposal_not_certified")
            else:
                # Every solver query receives the remaining WHOLE task budget.
                class BudgetedVerifier(Verifier):
                    def _solver(self):
                        self.timeout_ms = max(1, int(1000*(seconds-(perf_counter()-started))))
                        return super()._solver()
                verifier = BudgetedVerifier(timeout_ms=seconds*1000)
                regions = verifier.region_equivalence(alignment.reference, alignment.candidate)
                preference = verifier.preference_equivalence(alignment.reference, alignment.candidate)
                evidence = [*regions, preference]
                decision["native"] = {"contract": "projected_regions_and_preference_order", "evidence": [e.to_dict() for e in evidence],
                    "negative_scope": "current_alignment", "solver_free_replay": False}
                verdicts = [e.verdict.value for e in evidence]
                decision.update(verdict="disproved" if "REFUTED" in verdicts else "certified" if all(v == "CERTIFIED" for v in verdicts) else "unknown",
                                reason="native_orsmt_contract")
    except PhaseTimeout:
        abstain(decision, "pair_time_limit")
    except (ValueError, RuntimeError, KeyError, TypeError, ImportError, OSError, json.JSONDecodeError) as exc:
        abstain(decision, f"supplement_error:{type(exc).__name__}:{exc}")
    finally:
        decision["elapsed_seconds"] = max(decision["elapsed_seconds"], perf_counter()-started)
    if decision["elapsed_seconds"] >= seconds:
        abstain(decision, "pair_time_limit")
    return decision
