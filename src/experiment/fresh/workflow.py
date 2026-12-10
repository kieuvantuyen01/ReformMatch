"""Preparation, immutable locks, bounded workers, journals and report gates."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import time
from .config import PROTOCOL, protocol

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f".{os.getpid()}.tmp")
    with temp.open("w") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def diagnostic_json(value):
    """Lossless tags for non-finite native diagnostics, never model inputs."""
    import math
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": str(value)}
    if isinstance(value, dict):
        return {k: diagnostic_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic_json(v) for v in value]
    return value


def serializable_decision(decision):
    """Do not let a native infinity lose an otherwise completed journal."""
    from .results import abstain
    proof = decision.get("proof")
    if proof is not None:
        try:
            json.dumps(proof, allow_nan=False, default=str)
        except ValueError:
            decision["raw_verdict"] = decision["verdict"]
            decision["rejected_evidence"] = diagnostic_json(proof)
            abstain(decision, "evidence_not_json_serializable")
    for key in list(decision):
        if key not in {"proof", "mapping"}:
            decision[key] = diagnostic_json(decision[key])
    return decision


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def source_hash():
    paths = [p for folder in ("src", "experiments", "configs", "scripts", "prompts", "schemas", "tests")
             for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    from src.equiceval.replay import digest
    return digest({str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)})


def data_builder_hash():
    from src.equiceval.replay import digest
    return digest({name: file_hash(Path(__file__).with_name(name)) for name in ("design.py", "oracle.py", "oracle_lattice.py")})


def status(study):
    from .collection import budget_status, validate_pricing, check_reference_reviews
    study = Path(study)
    result = {"prepared": False, "method_frozen": False, "invalidated": (study/"invalidated.json").exists(),
              "annotations_validated": (study/"natural_gold.json").exists(),
              "natural_collected": len([p for p in (study/"natural_raw").glob("*.json") if ".dispatch." not in p.name]),
              "budget": budget_status(study), "pre_freeze_checks": {}}
    checks = {"data": lambda: verify_data(study), "pricing": lambda: validate_pricing(study),
              "reference_reviews": lambda: check_reference_reviews(study)}
    for name, check in checks.items():
        try:
            check()
            result["pre_freeze_checks"][name] = {"passed": True}
        except (ValueError, KeyError, FileNotFoundError) as exc:
            result["pre_freeze_checks"][name] = {"passed": False, "reason": str(exc)}
    result["prepared"] = result["pre_freeze_checks"]["data"]["passed"]
    gate_names = ("method_fixtures", "development_validation")
    if protocol()["version"] != "equiceval-fresh-study-v4":
        gate_names += ("ra_threshold",)
    for name in gate_names:
        path = study/(name+".json")
        payload = read(path) if path.exists() else {}
        result["pre_freeze_checks"][name] = {"passed": payload.get("source") == source_hash()}
    if (study/"freeze.json").exists():
        try:
            require_freeze(study)
            result["method_frozen"] = True
        except (ValueError, KeyError, FileNotFoundError) as exc:
            result["freeze_error"] = str(exc)
    result["remaining_release_gates"] = protocol()["release_gates"]
    return result


def prepare(destination):
    from .design import controlled, boundaries, natural_tasks
    destination = Path(destination)
    config = protocol()
    if config["version"] == "equiceval-fresh-study-v5":
        from .data_v5 import prepare as prepare_v5
        return prepare_v5(destination, config, PROTOCOL)
    if config["version"] == "equiceval-fresh-study-v4":
        from .independent import prepare as independent_prepare
        return independent_prepare(destination, config, PROTOCOL)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Preparation requires a new directory; never overwrite study data")
    ledger = []
    try:
        seed = config["design"].get("generation_seed", 20261105)
        dev = controlled("development", ledger, seed)
        test = controlled("test", ledger, seed)
        boundary, natural = boundaries(), natural_tasks(seed)
    finally:
        write(destination/"construction_ledger.json", ledger)
    if (len(dev), len(test), len(boundary), len(natural)) != (264, 528, 48, 48):
        raise ValueError("Unexpected cohort size")
    ancestors = [{r["ancestor_id"] for r in records} for records in (dev, test, natural)]
    if any(ancestors[i] & ancestors[j] for i in range(3) for j in range(i)):
        raise ValueError("Ancestor leakage")
    for name, records in (("development", dev), ("test", test), ("boundary", boundary), ("natural_tasks", natural)):
        write(destination/(name+".json"), {"version": "fresh-data-v2", "records": records})
    write(destination/"diagnostic.json", {"version": "fresh-data-v2", "records": [r for r in boundary if r["relation"] == "outside_grammar"]})
    from src.equiceval.replay import digest
    ranked = lambda rs, salt: sorted(rs, key=lambda r: digest([20261105, salt, r["record_id"]]))
    # Balanced preselection, independent of every method outcome.
    positive, negative = [r for r in test if r["gold"]["supplied_map"]], [r for r in test if not r["gold"]["supplied_map"]]
    def balanced(rs, n):
        selected = []
        for family in sorted({r["family"] for r in rs}):
            selected += ranked([r for r in rs if r["family"] == family], "subset")[:n]
        return [r["record_id"] for r in selected]
    selections = {"sensitivity": balanced(positive, 4)+balanced(negative, 4),
                  "equivamap_controlled": (balanced(positive, 4) if config.get("version") == "equiceval-fresh-study-v2"
                        else [r["record_id"] for r in positive]),
                  "equivamap_natural": [r["record_id"] for r in natural if r["prompt_id"] == "direct"]}
    write(destination/"selections.json", selections)
    if config.get("version") == "equiceval-fresh-study-v3":
        write(destination/"controlled_comparison.json", {"version": "fresh-data-v2",
              "records": positive})
    selected = set(selections["sensitivity"])
    write(destination/"sensitivity.json", {"version": "fresh-data-v2",
          "records": [r for r in test if r["record_id"] in selected]})
    # Reference audits precede paid generation. Output annotations are created
    # separately, without exposing evaluator predictions or construction gold.
    for reviewer in ("reviewer1", "reviewer2"):
        write(destination/f"reference_{reviewer}.json", [{"ancestor_id": a, "reviewer": reviewer, "status": None, "notes": ""} for a in sorted(ancestors[2])])
    write(destination/"reference_adjudication.json", [])
    mechanisms = Counter(r.get("mechanism") for r in dev+test)
    write(destination/"preparation.json", {"version": "fresh-preparation-v2", "protocol_sha256": file_hash(PROTOCOL),
          "data_builder_sha256": data_builder_hash(), "counts": {"development": len(dev), "test": len(test), "boundary": len(boundary), "natural_tasks": len(natural)},
          "historical_results_used": False, "construction_passed": True,
          "mechanisms": dict(mechanisms), "output_format": config["design"]["output_format"],
          "files": {name: file_hash(destination/name) for name in ("development.json", "test.json", "boundary.json", "diagnostic.json", "sensitivity.json", "natural_tasks.json", "selections.json", "construction_ledger.json", *(
              ("controlled_comparison.json",) if config.get("version") == "equiceval-fresh-study-v3" else ()))}})
    return read(destination/"preparation.json")


def verify_data(study):
    study = Path(study)
    preparation = read(study/"preparation.json")
    if preparation.get("version") == "fresh-independent-preparation-v2":
        from .data_v5 import verify
        return verify(study, PROTOCOL)
    if preparation.get("version") == "fresh-independent-preparation-v1":
        from .independent import verify_preparation
        return verify_preparation(study, PROTOCOL)
    if preparation.get("version") != "fresh-preparation-v2":
        raise ValueError("Prepare a new v2 study; v1 checkpoints are not compatible")
    if "sensitivity.json" not in preparation["files"]:
        raise ValueError("Prepare new v2 data with the locked 48-pair sensitivity cohort")
    if (preparation["protocol_sha256"] != file_hash(PROTOCOL)
            or preparation.get("data_builder_sha256") != data_builder_hash()):
        raise ValueError("Protocol or data/oracle builder changed; prepare a new study directory")
    for name, expected in preparation["files"].items():
        if file_hash(study/name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    return preparation


def run_pilot(study, out=None):
    """Run a deterministic development smoke pilot before method freeze.

    The pilot exercises every registered Core path and the Hybrid hand-off with
    a local proposer stub.  It never contacts a provider and its output is a
    gate artifact, not a research result.
    """
    from .config import CORE
    from .hybrid import evaluate as hybrid_evaluate
    from .method import evaluate
    from src.equiceval.llm_mapping import MappingProposal, MappingProposalBatch
    study = Path(study)
    verify_data(study)
    records = read(study/"development.json")["records"]
    positive = next((r for r in records if r.get("gold", {}).get("supplied_map") is True), None)
    if positive is None:
        raise ValueError("Development pilot needs one independent positive controlled pair")
    checks = []
    for method in CORE:
        decision = evaluate({k: positive[k] for k in ("record_id", "reference_ir", "candidate_ir", "supplied_mapping")},
                            method, task="supplied", seconds=5)
        checks.append({"method": method, "version": decision.get("version"),
                       "schema": decision.get("version") == "fresh-decision-v2",
                       "verdict": decision["verdict"],
                       "replay": decision.get("verdict") == "certified" and decision.get("replay_passed") is True})

    supplied = positive["supplied_mapping"]
    # The construction relation is reference_from_candidate for this fixture;
    # reject a malformed fixture instead of adapting it silently.
    if supplied.get("direction") != "reference_from_candidate":
        raise ValueError("Pilot fixture must exercise the LLM reference_from_candidate schema")
    proposal = MappingProposal(1, ("pilot_fixture",), supplied["expressions"], tuple())
    class StubProvider:
        def propose(self, ref, cand):
            return MappingProposalBatch(
                provider_id="pilot_stub", model_id="pilot", model_revision="local",
                proposal_schema_version="equiceval-llm-mapping-proposal-v2",
                prompt_template_sha256="pilot", request_prompt_sha256="pilot",
                raw_response_sha256="pilot", request_fingerprint_sha256="pilot",
                proposals=(proposal,), schema_status="valid", error_code=None,
                input_tokens=0, output_tokens=0, latency_seconds=0.0,
                cost_usd=0.0, cache_key="pilot", cache_hit=True)
    stub = StubProvider()
    fixture_settings = protocol()
    fixture_settings["hybrid"]["core_seconds"] = .001
    for llm_method in ("llm_gpt_oss", "hybrid_gpt_oss"):
        decision = hybrid_evaluate({k: positive[k] for k in ("record_id", "reference_ir", "candidate_ir")},
                                   llm_method, seconds=120,
                                   settings=fixture_settings, providers={"gpt_oss_120b": stub},
                                   phase="pilot")
        checks.append({"method": llm_method, "version": decision.get("version"),
                       "schema": decision.get("version") == "fresh-decision-v2",
                       "verdict": decision["verdict"],
                       "replay": decision.get("verdict") == "certified" and decision.get("replay_passed") is True,
                       "stub_provider": True})
    passed = all(c["schema"] and c["replay"] for c in checks)
    answer = {"version": "fresh-pilot-v2", "passed": passed, "source": source_hash(),
              "data_sha256": file_hash(study/"development.json"), "record_id": positive["record_id"],
              "checks": checks, "provider_calls": 0, "paid_calls": 0,
              "notes": "Local correctness fixtures with a 1 ms Core hand-off fixture; no LLM accuracy claim.",
              "live_development_validated": False}
    write(out or study/"pilot_validation.json", answer)
    if not passed:
        raise ValueError("Development pilot failed; do not freeze methods")
    return answer


def audit_prepared_data(study, out=None):
    if protocol()["version"] == "equiceval-fresh-study-v5":
        from .campaign import audit_data
        return audit_data(study, out)
    """Check that the locked generators exercise the declared mechanisms."""
    study = Path(study)
    verify_data(study)
    if protocol()["version"] == "equiceval-fresh-study-v4":
        from .supplement import audit_data
        return audit_data(study, out)
    from .oracle import audit
    dev = read(study/"development.json")["records"]
    test = read(study/"test.json")["records"]
    boundary = read(study/"boundary.json")["records"]
    all_controlled = dev + test
    expected = {"three_variable_weighted_map": 1, "inequality_elimination": 1,
                "finite_lattice_projection": 1}
    mechanisms = Counter(r.get("mechanism") for r in all_controlled)
    if any(mechanisms[name] < count for name, count in expected.items()):
        raise ValueError("Prepared data lacks a required nontrivial mechanism")
    for record in all_controlled:
        oracle = audit(record["reference_ir"], record["candidate_ir"], record["supplied_mapping"])
        if oracle.get("label") is None or oracle.get("label") != record["gold"].get("supplied_map"):
            raise ValueError("Controlled record does not match the independent oracle")
    inequality = [r for r in all_controlled if r.get("mechanism") == "inequality_elimination"]
    if not inequality or not all(any("aux" in row.get("coeffs", {}) and row.get("sense") != "=="
                   for row in r["candidate_ir"]["constraints"]) and not any(
                   "aux" in row.get("coeffs", {}) and row.get("sense") == "=="
                   for row in r["candidate_ir"]["constraints"]) for r in inequality):
        raise ValueError("Continuous projection cases are equality-only")
    lattice = [r for r in all_controlled if r.get("mechanism") == "finite_lattice_projection"]
    if not any(any(v.get("is_auxiliary") and v.get("var_type") in {"integer", "binary"}
                   for v in r["candidate_ir"]["variables"].values()) for r in lattice):
        raise ValueError("Integer projection cases lack an enumerated auxiliary")
    if not all(any(len(e["coeffs"]) == 3 for e in r["supplied_mapping"]["expressions"].values())
               for r in all_controlled if r.get("mechanism") == "three_variable_weighted_map"):
        raise ValueError("Weighted affine cases do not exercise three-variable mappings")
    holes = [r for r in boundary if r["relation"] == "integer_holes"]
    if len(holes) != 6 or any(audit(r["reference_ir"], r["candidate_ir"], r["supplied_mapping"])["label"] is not False for r in holes):
        raise ValueError("Integer-hole diagnostics lack independent negative evidence")
    answer = {"version": "fresh-data-audit-v2", "passed": True,
              "preparation_sha256": file_hash(study/"preparation.json"),
              "counts": {"development": len(dev), "test": len(test), "boundary": len(boundary)},
              "mechanisms": dict(mechanisms), "oracles_recomputed": len(all_controlled)+len(holes), "oracle_unknowns": sum(
                  r.get("gold", {}).get("supplied_map") is None for r in all_controlled)}
    write(out or study/"data_audit.json", answer)
    return answer


def validate_method_fixtures(study, out=None):
    if protocol()["version"] == "equiceval-fresh-study-v5":
        from .campaign import method_fixtures
        return method_fixtures(study, out)
    """Record the local fixture validation required by the freeze gate."""
    if protocol()["version"] == "equiceval-fresh-study-v4":
        from .supplement import method_fixtures
        return method_fixtures(study, out)
    study = Path(study)
    pilot = run_pilot(study)
    registered = protocol()["registered_methods"]
    seen = {row["method"] for row in pilot["checks"] if row.get("schema") and row.get("replay")}
    if not set(registered) <= seen:
        raise ValueError("Registered method fixture validation is incomplete")
    import sys
    import xml.etree.ElementTree as ET
    junit = study/"method_fixture_tests.xml"
    tests = ["tests/test_fresh_study.py", "tests/test_fresh_v2_contract.py", "tests/test_fresh_v2_pipeline.py"]
    if protocol()['version'] == 'equiceval-fresh-study-v3':
        tests.append('tests/test_fresh_v3_search.py')
        tests.append('tests/test_solver_wrapper.py::test_lp_worker_uses_one_native_thread')
    completed = subprocess.run([sys.executable, "-m", "pytest", "-q", *tests, "--junitxml", str(junit.resolve())],
        cwd=ROOT, text=True, capture_output=True)
    (study/"method_fixture_tests.log").write_text(completed.stdout+completed.stderr)
    if completed.returncode or not junit.exists():
        raise ValueError("Mandatory adversarial fixtures failed; inspect method_fixture_tests.log")
    suites = ET.parse(junit).getroot()
    if any(int(s.get(k, 0)) for s in suites.iter("testsuite") for k in ("failures", "errors", "skipped")):
        raise ValueError("Mandatory fixtures must pass without skips")
    answer = {"version": "fresh-method-fixtures-v2", "passed": True,
              "source": source_hash(), "data_sha256": file_hash(study/"development.json"),
              "validated_methods": registered, "pilot_sha256": file_hash(study/"pilot_validation.json"),
              "junit": str(junit.resolve()), "junit_sha256": file_hash(junit)}
    write(out or study/"method_fixtures.json", answer)
    return answer


def validate_development_runs(study, directories):
    """Require actual development tables before opening the held-out study."""
    from .collection import budget_status
    config = protocol()
    required = set(config["registered_methods"]) | set(config["baselines"]["internal"])
    required |= {baseline+"_"+mode for baseline in config["baselines"]["external"]
                 for mode in ("native", "proposals_p1")}
    observed, inputs = set(), []
    for directory in map(Path, directories):
        report = analyze(study, directory)
        lock = read(directory/"manifest.json")
        if lock["split"] != "development" or lock["shard"] != [1, 0]:
            raise ValueError("Only complete, unsharded/merged development runs qualify")
        rows = read(directory/"decisions.json")
        if any(str(d.get("reason", "")).startswith(("external_error", "TypeError", "worker_initialization", "interrupted_task")) for d in rows):
            raise ValueError("Development run has unresolved integration errors")
        for method in lock["methods"]:
            if method.startswith(("llm_", "hybrid_")):
                ds = [d for d in rows if d["method"] == method]
                if not any(d.get("proposals") and all(p.get("schema_status") == "valid" for p in d["proposals"]) for d in ds):
                    raise ValueError("Validate live/cached model proposals on development before freeze")
        observed.update(lock["methods"])
        inputs.append({"directory": str(directory.resolve()),
                       "manifest_sha256": file_hash(directory/"manifest.json"),
                       "decisions_sha256": file_hash(directory/"decisions.json"),
                       "summary_sha256": file_hash(directory/"summary.json")})
    if required-observed:
        raise ValueError("Missing development method tables: "+", ".join(sorted(required-observed)))
    if not budget_status(study)["reconciled"]:
        raise ValueError("Reconcile pilot request reservations before freeze")
    result = {"version": "fresh-development-validation-v2", "passed": True, "source": source_hash(),
              "data_sha256": file_hash(Path(study)/"development.json"),
              "validated_methods": sorted(observed), "runs": inputs}
    write(Path(study)/"development_validation.json", result)
    return result


def freeze(study, baseline_fixture, *, scope="all"):
    if protocol()["version"] == "equiceval-fresh-study-v5":
        from .campaign import freeze
        return freeze(study, baseline_fixture, scope=scope)
    if protocol()["version"] == "equiceval-fresh-study-v4":
        from .supplement import freeze as supplement_freeze
        return supplement_freeze(study, baseline_fixture, scope=scope)
    study = Path(study)
    verify_data(study)
    if (study/"freeze.json").exists():
        raise ValueError("Freeze already exists; create a new study version")
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", "src", "experiments", "configs", "scripts", "prompts", "schemas", "tests"], cwd=ROOT, text=True)
    if dirty.strip():
        raise ValueError("Commit source and tests before method freeze")
    fixture = read(baseline_fixture)
    config = protocol()
    if scope not in {"all", "controlled"} or (scope == "controlled" and config['version'] != 'equiceval-fresh-study-v3'):
        raise ValueError("Controlled-only freeze requires the explicit v3 protocol")
    external = {b+"_"+mode for b in config["baselines"]["external"] for mode in ("native", "proposals_p1")}
    if (fixture.get("version") != "fresh-external-fixtures-v2" or fixture.get("passed") is not True
            or not fixture.get("raw_fixtures") or fixture.get("source") != source_hash()
            or not external <= set(fixture.get("validated_methods", []))):
        raise ValueError("Current production-path fixtures are required for both external baseline modes")
    for item in fixture["raw_fixtures"]:
        fixture_path = ROOT / item["path"]
        if file_hash(fixture_path) != item["sha256"]:
            raise ValueError("Baseline fixture hash mismatch")
    method_fixtures = read(study/"method_fixtures.json")
    from .collection import check_reference_reviews
    if scope == "all":
        check_reference_reviews(study)
    data_audit = read(study/"data_audit.json")
    if (data_audit.get("passed") is not True
            or data_audit.get("preparation_sha256") != file_hash(study/"preparation.json")
            or fixture.get("protocol_sha256") != file_hash(PROTOCOL)
            or method_fixtures.get("passed") is not True
            or method_fixtures.get("source") != source_hash()
            or set(config["registered_methods"])-set(method_fixtures.get("validated_methods", []))):
        raise ValueError("All registered methods need current shared-verifier fixtures")
    if file_hash(method_fixtures["junit"]) != method_fixtures.get("junit_sha256"):
        raise ValueError("Method fixture test artifact changed")
    development = read(study/"development_validation.json")
    if development.get("passed") is not True or development.get("source") != source_hash():
        raise ValueError("Validate complete development method tables before freeze")
    pricing = read(study/"pricing.json")
    if pricing.get("model") != config["llm"]["model"] or not pricing.get("source") or not pricing.get("checked_date"):
        raise ValueError("Verified pricing and model must be recorded before freeze")
    from math import isfinite
    if any(not isfinite(pricing.get(k, 0)) or pricing.get(k, 0) <= 0 for k in ("input_usd_per_million", "output_usd_per_million")):
        raise ValueError("Invalid pricing")
    pilot = read(study/"pilot_validation.json")
    if pilot.get("passed") is not True or pilot.get("source") != source_hash():
        raise ValueError("Complete and validate the development pilot before freeze")
    ra = read(study/"ra_threshold.json")
    if (ra.get("version") != "ra-threshold-v2" or ra.get("source") != source_hash()
            or ra.get("development_sha256") != file_hash(study/"development.json")):
        raise ValueError("Refai--Ahmed threshold must be selected on current development data")
    lock = {"version": "fresh-freeze-v2", "scope": scope, "created_utc": datetime.now(timezone.utc).isoformat(),
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": source_hash(), "data": read(study/"preparation.json"),
            "baseline_fixture": fixture, "baseline_fixture_path": str(Path(baseline_fixture).resolve()),
            "baseline_fixture_sha256": file_hash(baseline_fixture),
            "method_fixtures": method_fixtures,
            "data_audit": data_audit,
            "locked_files": {n: file_hash(study/n) for n in ("pricing.json", "ra_threshold.json", "data_audit.json", "pilot_validation.json", "method_fixtures.json", "development_validation.json", *(
                ("reference_reviewer1.json", "reference_reviewer2.json", "reference_adjudication.json") if scope == "all" else ()))},
            "registered_externally": False}
    write(study/"freeze.json", lock)
    return lock


def require_freeze(study):
    if protocol()["version"] == "equiceval-fresh-study-v5":
        from .campaign import require_freeze
        return require_freeze(study)
    study = Path(study)
    verify_data(study)
    lock = read(study/"freeze.json")
    if lock.get("version") == "fresh-supplement-freeze-v1":
        from .supplement import require_freeze as supplement_require_freeze
        return supplement_require_freeze(study)
    if lock.get("version") != "fresh-freeze-v2" or lock["source_sha256"] != source_hash() or lock["data"] != read(study/"preparation.json"):
        raise ValueError("Source/data differs from method freeze")
    if any(file_hash(study/n) != sha for n, sha in lock["locked_files"].items()):
        raise ValueError("A frozen review, model price, pilot or baseline setting changed")
    if file_hash(lock["baseline_fixture_path"]) != lock["baseline_fixture_sha256"]:
        raise ValueError("Frozen baseline fixture changed")
    for item in lock["baseline_fixture"]["raw_fixtures"]:
        if file_hash(ROOT/item["path"]) != item["sha256"]:
            raise ValueError("Frozen raw baseline fixture changed")
    from .baselines import check_upstream
    from .external import check_sover
    if lock["baseline_fixture"]["upstream"] != {"equivamap": check_upstream(), "sover": check_sover()}:
        raise ValueError("Pinned external baseline source changed")
    if (study/"invalidated.json").exists():
        raise ValueError("Study invalidated by independent evidence contradiction")
    return lock


def child(conn, operation, payload):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "posix":
        os.setsid()
    try:
        # Consistent warm-up boundary: imports happen before the timed task.
        from .method import evaluate
        from .verification import independent_audit
        if payload.get("settings", {}).get("version") in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
            from .recent_baselines import check_orsmt
            check_orsmt()
            __import__("orsmt.verify")
        import z3
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)
        conn.send("ready")
        if operation == "evaluate":
            value = evaluate(**payload)
        elif operation == "ra_measure":
            from .baselines import measure_ra
            value = measure_ra(**payload)
        elif operation == "external":
            from .baselines import evaluate_external
            value = evaluate_external(**payload)
        elif operation == "internal":
            from .baselines import evaluate_internal
            value = evaluate_internal(**payload)
        elif operation == "supplement":
            from .recent_baselines import evaluate as supplement_evaluate
            value = supplement_evaluate(**payload)
        else:
            record, decision = payload["record"], payload["decision"]
            value = independent_audit(record, decision["proof"])
        conn.send({"value": value})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def bounded(operation, payload, seconds, memory_mb):
    import psutil
    context = mp.get_context("spawn")
    parent, endpoint = context.Pipe()
    process = context.Process(target=child, args=(endpoint, operation, payload))
    process.start()
    endpoint.close()
    try:
        if not parent.poll(60) or parent.recv() != "ready":
            return {"error": "worker_initialization_failed"}
        started = time.monotonic()
        peak = 0
        root_times = psutil.Process(process.pid).cpu_times()
        initial_cpu = root_times.user+root_times.system
        cpu_by_pid = {}
        while True:
            if time.monotonic()-started >= seconds:
                return {"error": "worker_wall_clock_limit", "peak_rss": peak}
            try:
                root = psutil.Process(process.pid)
                children = root.children(recursive=True)
                rss = 0
                for item in [root, *children]:
                    try:
                        rss += item.memory_info().rss
                        consumed = item.cpu_times()
                        cpu_by_pid[item.pid] = max(cpu_by_pid.get(item.pid, 0), consumed.user+consumed.system)
                    except psutil.NoSuchProcess:
                        continue
                peak = max(peak, rss)
            except psutil.NoSuchProcess:
                if parent.poll(.05):
                    return {**parent.recv(), "peak_rss": peak}
                break
            if peak > memory_mb*1024**2:
                return {"error": "worker_memory_limit", "peak_rss": peak}
            cpu_seconds = max(0.0, sum(cpu_by_pid.values())-initial_cpu)
            if cpu_seconds >= seconds:
                return {"error": "worker_cpu_limit", "peak_rss": peak, "cpu_seconds": cpu_seconds}
            if parent.poll(.02):
                answer = parent.recv()
                if time.monotonic()-started >= seconds:
                    return {"error": "worker_wall_clock_limit", "peak_rss": peak}
                return {**answer, "peak_rss": peak, "cpu_seconds": cpu_seconds}
            if not process.is_alive():
                if parent.poll(.05):
                    return {**parent.recv(), "peak_rss": peak}
                break
        return {"error": "worker_exited"}
    except (EOFError, OSError):
        return {"error": "worker_exited"}
    finally:
        try:
            descendants = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            descendants = []
        for descendant in descendants:
            try:
                descendant.terminate()
            except psutil.NoSuchProcess:
                pass
        if process.is_alive():
            process.terminate()
        process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)
        for descendant in descendants:
            try:
                if descendant.is_running():
                    descendant.kill()
            except psutil.NoSuchProcess:
                pass
        parent.close()


def run(study, out, split="development", task="discovery", methods=None, seconds=30, limit=None, shard_count=1, shard_index=0):
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out/".runner.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another runner owns this output directory; use separate shards") from exc
        return _run(study, out, split, task, methods, seconds, limit, shard_count, shard_index)


def _run(study, out, split="development", task="discovery", methods=None, seconds=30, limit=None, shard_count=1, shard_index=0):
    from .method import VARIANTS
    from .config import LLM_METHODS
    from .collection import attach_gold
    from .results import result as new_result, abstain
    from src.equiceval.replay import digest
    config = protocol()
    development_split = split in {"development", "development_identity", "development_comparison"}
    if config["version"] == "equiceval-fresh-study-v5" and development_split:
        from .campaign import register_round
        register_round(study)
    if config["version"] == "equiceval-fresh-study-v4" and split not in {"development", "natural", "comparison"}:
        raise ValueError("V4 evaluates external natural outputs; the old controlled confirmation is immutable")
    study, out = Path(study), Path(out)
    verify_data(study)
    if task not in {"supplied", "discovery"} or split not in {"development_identity", "development_comparison", "development", "test", "boundary", "natural", "comparison", "controlled_comparison", "sensitivity", "diagnostic"}:
        raise ValueError("Unknown split or task")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Limit must be positive")
    if (study/"invalidated.json").exists() or (out/"invalidated.json").exists():
        raise ValueError("An invalidated study/run cannot be resumed")
    if split not in {"development", "development_identity", "development_comparison"}:
        frozen = require_freeze(study)
        if frozen.get("scope") == "controlled" and split in {"natural", "comparison"}:
            raise ValueError("Controlled-only freeze does not authorize natural evaluation")
        if limit:
            raise ValueError("No post-freeze ad hoc test truncation")
    if split in {"natural", "comparison"}:
        from .collection import validate_collected
        validate_collected(study, split)
        if config["version"] in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
            from .collection import validate_annotations
            validate_annotations(study)
    if seconds not in {5, 30, 120}:
        raise ValueError("Use a preregistered 5/30/120 second budget")
    if not 0 <= shard_index < shard_count:
        raise ValueError("Invalid shard")
    records = read(study/(split+".json"))["records"]
    if len({r["record_id"] for r in records}) != len(records):
        raise ValueError("Duplicate input record IDs")
    records = attach_gold(records, study, required=task == "supplied" and split in {"natural", "comparison"})
    if task == "discovery" and split in {"development", "test"}:
        records = [r for r in records if r["gold"].get("discovery_positive")]
    if limit:
        records = records[:limit]
    if split in {"comparison", "controlled_comparison"} and (seconds != 120 or task != "discovery"):
        raise ValueError("Comparison cohort requires discovery and 120 seconds for every method")
    if split == "test" and seconds != 30:
        raise ValueError("Use split=sensitivity to compare the same 48 pairs at 5/30/120 seconds")
    cohort_ids = [r["record_id"] for r in records]
    records = [r for i, r in enumerate(records) if i % shard_count == shard_index]
    if not records:
        raise ValueError("No records selected")
    methods = list(methods or VARIANTS)
    internal = set(config["baselines"]["internal"])
    external = {name+suffix for name in config["baselines"]["external"] for suffix in ("_native", "_proposals_p1")}
    allowed = set(config["registered_methods"]) | internal | external
    supplementary = set(config.get("supplementary_methods", []))
    allowed |= supplementary
    if not methods or len(methods) != len(set(methods)) or set(methods)-allowed:
        raise ValueError("Unknown/empty method set")
    if config["version"] == "equiceval-fresh-study-v5" and not development_split:
        from .campaign import register_confirmation
        register_confirmation(study, out, split, task, methods, seconds, shard_count, shard_index)
    if set(methods) & (LLM_METHODS | external | supplementary) and (seconds != 120 or task != "discovery"):
        raise ValueError("LLM/baseline comparison requires discovery and 120 seconds")
    if set(methods) & internal and task != "supplied":
        raise ValueError("Heuristic baselines use the supplied-map classification task")
    if "refai_ahmed_reimplementation" in methods:
        ra = read(study/"ra_threshold.json")
        if ra.get("version") != "ra-threshold-v2" or ra.get("development_sha256") != file_hash(study/"development.json"):
            raise ValueError("Run ra-threshold on the current development data")
    settings_files = [n for n in ("pricing.json", "ra_threshold.json") if (study/n).exists()]
    adapted = {"sover_full_ir_linear_p1", "sover_affine_full_ir_p1"}
    if set(methods) & (LLM_METHODS | external | adapted):
        from .collection import validate_pricing
        validate_pricing(study, config)
    lock = {"source": source_hash(), "data": file_hash(study/(split+".json")), "protocol": file_hash(PROTOCOL),
            "version": "fresh-run-v2", "split": split, "task": task, "methods": methods, "seconds": seconds, "memory_mb": config["resources"]["memory_mb"],
            "annotations": file_hash(study/"natural_gold.json") if task == "supplied" and split in {"natural", "comparison"} else None,
            "settings": {n: file_hash(study/n) for n in settings_files},
            "cohort_records": cohort_ids, "records": [r["record_id"] for r in records], "shard": [shard_count, shard_index]}
    manifest = out/"manifest.json"
    if config["version"] in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
        from .supplement import execution_environment
        lock["runtime"] = execution_environment()
    if manifest.exists() and read(manifest) != lock:
        raise ValueError("Resume requires identical source, data, methods and budget")
    write(manifest, lock)
    checkpoints = out/"checkpoints"
    for record in records:
        order = methods.copy()
        random.Random(digest([20261105, record["record_id"]])).shuffle(order)
        for method in order:
            checkpoint = checkpoints/(digest([record["record_id"], method])+".json")
            if checkpoint.exists():
                validate_checkpoint(read(checkpoint), record["record_id"], method, lock, record)
                continue
            visible = {k: record[k] for k in ("record_id", "reference_ir", "candidate_ir")}
            if "family" in record:
                visible["family"] = record["family"]
            if "collection_status" in record:
                visible["collection_status"] = record["collection_status"]
            if task == "supplied":
                visible["supplied_mapping"] = record.get("supplied_mapping")
            operation = "supplement" if method in supplementary else "internal" if method in internal else "external" if method in external else "evaluate"
            payload = {"record": visible, "method": method, "seconds": seconds, "settings": config}
            if operation == "evaluate":
                payload.update(task=task, study=str(study), phase="pilot" if development_split else "main")
            else:
                payload.update(study=str(study), phase="pilot" if development_split else "main")
            dispatch = out/"dispatches"/(checkpoint.stem+".json")
            paid = method in LLM_METHODS | external | adapted
            if paid and dispatch.exists():
                response = {"error": "interrupted_task_not_retried"}
            else:
                if paid:
                    write(dispatch, {"record_id": record["record_id"], "method": method,
                                     "manifest_sha256": digest(lock), "started_utc": datetime.now(timezone.utc).isoformat()})
                response = bounded(operation, payload, seconds, config["resources"]["memory_mb"])
            decision = response.get("value")
            if decision is None:
                kind = "native" if method.endswith("_native") else "heuristic" if method in internal else "exact"
                decision = abstain(new_result(visible, method, task, evidence_type=kind), response["error"])
                decision.update(telemetry_complete=False, elapsed_seconds=seconds)
                for key in ("solver_calls", "verifier_calls", "hypotheses", "pruned", "counterexamples", "input_tokens", "output_tokens", "cost_usd", "actual_cost_usd"):
                    decision[key] = None
            decision["peak_rss_bytes"] = response.get("peak_rss")
            decision["worker_cpu_seconds"] = response.get("cpu_seconds")
            if decision.get("evidence_type") == "exact" and decision["verdict"] in {"certified", "disproved"}:
                checked = bounded("audit", {"record": visible, "decision": decision}, config["resources"]["audit_seconds"], config["resources"]["memory_mb"])
                value = checked.get("value") or {}
                gold = value.get("oracle", {}).get("label")
                decision["independent_audit"] = checked
                decision["replay_passed"] = value.get("replay") is True
                decision["oracle_agreement"] = gold is (decision["verdict"] == "certified") if gold is not None else None
                if checked.get("error"):
                    decision["raw_verdict"] = decision["verdict"]
                    decision.update(verdict="unknown", reason="independent_audit:"+checked["error"])
                elif not decision["replay_passed"] or decision["oracle_agreement"] is False:
                    write(out/"invalidated.json", decision)
                    if split not in {"development", "development_identity", "development_comparison"}:
                        write(study/"invalidated.json", {"run": str(out), "record_id": record["record_id"], "reason": "evidence_contradiction"})
                    raise RuntimeError("Evidence contradiction: stop claims and inspect invalidated.json")
                elif gold is None:
                    decision["raw_verdict"] = decision["verdict"]
                    decision.update(verdict="unknown", reason="independent_oracle_unknown")
            decision = serializable_decision(decision)
            decision["manifest_sha256"] = digest(lock)
            decision["proof_sha256"] = digest(decision["proof"]) if decision.get("proof") else None
            write(checkpoint, decision)
            print(f"{record['record_id']} {method}: {decision['verdict']} ({decision.get('reason')})", flush=True)
    decisions = [read(checkpoints/(digest([r["record_id"], m])+".json")) for r in records for m in methods]
    validate_run_inputs(study, lock)
    for decision in decisions:
        validate_checkpoint(decision, decision["record_id"], decision["method"], lock,
                            next(r for r in records if r["record_id"] == decision["record_id"]))
    write(out/"decisions.json", decisions)
    write(out/"completion.json", {"completed": True, "records": len(records), "decisions": len(decisions), "manifest_sha256": file_hash(manifest), "decisions_sha256": file_hash(out/"decisions.json")})
    return decisions


def validate_run_inputs(study, lock):
    study = Path(study)
    verify_data(study)
    if (lock.get("version") != "fresh-run-v2" or lock.get("source") != source_hash()
            or lock.get("protocol") != file_hash(PROTOCOL)
            or lock.get("data") != file_hash(study/(lock["split"]+".json"))):
        raise ValueError("Run source, protocol or input changed")
    for name, expected in lock.get("settings", {}).items():
        if file_hash(study/name) != expected:
            raise ValueError("Run setting changed: "+name)
    if lock.get("annotations") and file_hash(study/"natural_gold.json") != lock["annotations"]:
        raise ValueError("Supplied-map annotations changed during/after the run")
    if lock["split"] not in {"development", "development_identity", "development_comparison"}:
        require_freeze(study)
    if lock["split"] in {"natural", "comparison"}:
        from .collection import validate_collected
        validate_collected(study, lock["split"])


def analyze(study, run_dir):
    from .analysis import summarize, paired_bootstrap, markdown_report
    from .collection import attach_gold
    config = protocol()
    study, run_dir = Path(study), Path(run_dir)
    if (study/"invalidated.json").exists() or (run_dir/"invalidated.json").exists():
        raise ValueError("Contradicted study/run cannot be analyzed for claims")
    lock, completion = read(run_dir/"manifest.json"), read(run_dir/"completion.json")
    validate_run_inputs(study, lock)
    if completion["manifest_sha256"] != file_hash(run_dir/"manifest.json") or completion["decisions_sha256"] != file_hash(run_dir/"decisions.json"):
        raise ValueError("Run artifacts changed")
    records = {r["record_id"]: r for r in attach_gold(read(study/(lock["split"]+".json"))["records"], study,
               required=lock["split"] in {"natural", "comparison"})}
    decisions = read(run_dir/"decisions.json")
    expected = {(i, m) for i in lock["records"] for m in lock["methods"]}
    if len(decisions) != len(expected) or {(d["record_id"], d["method"]) for d in decisions} != expected:
        raise ValueError("Missing, duplicate or unexpected decisions")
    for decision in decisions:
        validate_checkpoint(decision, decision["record_id"], decision["method"], lock, records[decision["record_id"]])
    methods = summarize([records[i] for i in lock["records"]], decisions, lock["task"])
    report = {"split": lock["split"], "task": lock["task"], "methods": methods,
              "confirmatory_eligible": False, "annotation_sha256": file_hash(study/"natural_gold.json") if (study/"natural_gold.json").exists() else None,
              "paper_ready": False, "remaining_release_gates": config["release_gates"]}
    from .collection import budget_status
    report["budget"] = budget_status(study)
    if config["version"] in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
        report["authoritative_endpoint"] = config["primary"]
        report["study_role"] = "independent_supplement_not_replacement_for_v3"
        from .independent import generation_summary
        report["generation"] = generation_summary(study)
        if lock["split"] in {"natural", "comparison"} and lock["task"] == "discovery":
            p = config["primary"]
            rs = [records[i] for i in lock["records"]]
            paired = {p["full"], p["control"]} <= set(lock["methods"])
            positives = sum(r.get("gold", {}).get("discovery_positive") is True for r in rs)
            positive_bases = len({r["ancestor_id"] for r in rs if r.get("gold", {}).get("discovery_positive") is True})
            if paired and positive_bases >= p["minimum_positive_bases_for_inference"]:
                report["primary"] = paired_bootstrap(rs, decisions, full=p["full"], control=p["control"],
                    repeats=p["bootstrap_repeats"], seed=config["seed"], minimum_effect=p["minimum_effect"],
                    confidence=p["confidence"], cohorts=("natural",))
                report["confirmatory_eligible"] = lock["shard"] == [1, 0] and set(lock["records"]) == set(records)
            else:
                report["primary"] = {"status": "not_estimable", "positive_labelled_pairs": positives,
                                     "positive_labelled_bases": positive_bases,
                                     "paired_methods_present": paired}
            report["primary_conditions"] = "Conditioned on independently positive-labelled outputs and observed LLM responses; all-input and label coverage reported separately."
    if lock["split"] in {"development", "test"} and lock["task"] == "discovery" and {"g1_p1_graph_feedback", "g1_p1_fixed_no_feedback"} <= set(lock["methods"]):
        report["primary"] = paired_bootstrap([records[i] for i in lock["records"]], decisions,
            repeats=config["primary"]["bootstrap_repeats"], seed=config["seed"],
            minimum_effect=config["primary"]["minimum_effect"], confidence=config["primary"]["confidence"])
        all_positive = {r["record_id"] for r in records.values() if r.get("gold", {}).get("discovery_positive")}
        report["confirmatory_eligible"] = lock["split"] == "test" and lock["seconds"] == 30 and lock["shard"] == [1, 0] and set(lock["records"]) == all_positive
    if lock["task"] == "discovery" and lock["seconds"] == 120 and "g1_p1_graph_feedback" in lock["methods"]:
        report["hybrid_vs_core120"] = {}
        for method in lock["methods"]:
            if method.startswith("hybrid_"):
                for cohort in ("controlled", "natural"):
                    rs = [records[i] for i in lock["records"] if records[i]["cohort"] == cohort]
                    if any(r.get("gold", {}).get("discovery_positive") is True for r in rs):
                        effect = paired_bootstrap(rs, decisions, full=method, control="g1_p1_graph_feedback",
                            repeats=config["primary"]["bootstrap_repeats"], cohorts=(cohort,))
                        effect["exploratory"] = True
                        report["hybrid_vs_core120"][method+":"+cohort] = effect
    if config["version"] == "equiceval-fresh-study-v5":
        from .campaign import enhance_report
        enhance_report(study, lock, [records[i] for i in lock["records"]], decisions, report)
    frozen_development = config["version"] == "equiceval-fresh-study-v5" and lock["split"] in {
        "development", "development_identity", "development_comparison"} and (study/"freeze.json").exists()
    write(run_dir/("reanalysis.json" if frozen_development else "summary.json"), report)
    (run_dir/("report_reanalysis.md" if frozen_development else "report.md")).write_text(markdown_report(report))
    return report


def merge_shards(study, directories, out):
    """Merge only a complete disjoint shard family from the same locked run."""
    from src.equiceval.replay import digest
    study, out = Path(study), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Shard merge needs a new output directory")
    if not directories:
        raise ValueError("No shard directories")
    locks, decisions, seen = [], [], set()
    base = None
    for directory in map(Path, directories):
        lock, completion = read(directory/"manifest.json"), read(directory/"completion.json")
        validate_run_inputs(study, lock)
        if ((directory/"invalidated.json").exists() or completion.get("completed") is not True
                or completion["manifest_sha256"] != file_hash(directory/"manifest.json")
                or completion["decisions_sha256"] != file_hash(directory/"decisions.json")):
            raise ValueError("Incomplete, invalidated or changed shard")
        common = {k: v for k, v in lock.items() if k not in {"records", "shard"}}
        if base is not None and base != common:
            raise ValueError("Shards differ in method, cohort, source, settings or budget")
        base = common
        count, index = lock["shard"]
        if lock["records"] != lock["cohort_records"][index::count]:
            raise ValueError("Shard membership differs from its declared index")
        rows = read(directory/"decisions.json")
        expected = {(i, m) for i in lock["records"] for m in lock["methods"]}
        if len(rows) != len(expected) or {(d["record_id"], d["method"]) for d in rows} != expected:
            raise ValueError("Missing or duplicate decisions in shard")
        for row in rows:
            validate_checkpoint(row, row["record_id"], row["method"], lock)
            key = row["record_id"], row["method"]
            if key in seen:
                raise ValueError("Overlapping shards")
            seen.add(key)
        locks.append(lock)
        decisions.extend(rows)
    count = locks[0]["shard"][0]
    if len(locks) != count or {tuple(l["shard"]) for l in locks} != {(count, i) for i in range(count)}:
        raise ValueError("Missing or repeated shard index")
    merged = {**base, "records": base["cohort_records"], "shard": [1, 0]}
    for row in decisions:
        row["source_manifest_sha256"] = row["manifest_sha256"]
        row["manifest_sha256"] = digest(merged)
    positions = {r: i for i, r in enumerate(merged["records"])}
    decisions.sort(key=lambda d: (positions[d["record_id"]], merged["methods"].index(d["method"])))
    write(out/"manifest.json", merged)
    write(out/"shard_provenance.json", [{"directory": str(p), "manifest_sha256": digest(l)}
                                      for p, l in zip(directories, locks)])
    write(out/"decisions.json", decisions)
    write(out/"completion.json", {"completed": True, "records": len(merged["records"]),
        "decisions": len(decisions), "manifest_sha256": file_hash(out/"manifest.json"),
        "decisions_sha256": file_hash(out/"decisions.json")})
    return {"merged": len(locks), "decisions": len(decisions), "out": str(out)}


def validate_checkpoint(decision, record_id, method, lock, record=None):
    from src.equiceval.replay import digest
    from .results import VERDICTS, PROFILE_FIELDS
    if (decision.get("version") != "fresh-decision-v2" or decision.get("record_id") != record_id
            or decision.get("method") != method or decision.get("manifest_sha256") != digest(lock)
            or decision.get("task") != lock["task"] or decision.get("verdict") not in VERDICTS
            or decision.get("evidence_type") not in {"exact", "native", "heuristic"}
            or set(decision.get("profile", {})) != set(PROFILE_FIELDS)
            or decision.get("proof_sha256") != (digest(decision["proof"]) if decision.get("proof") else None)):
        raise ValueError("Checkpoint differs from v2 manifest or proof")
    if decision.get("evidence_type") == "exact" and decision["verdict"] in {"certified", "disproved"}:
        if not decision.get("proof") or decision.get("replay_passed") is not True or decision.get("oracle_agreement") is not True:
            raise ValueError("An exact decision lacks successful independent validation")
        if record is not None:
            from .verification import replay_proof
            if not replay_proof(record["reference_ir"], record["candidate_ir"], decision["proof"]):
                raise ValueError("Saved exact certificate failed solver-free replay")
