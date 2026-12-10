"""Release gates for the independent v4 supplement, separate from v3."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import platform
from importlib.metadata import version, PackageNotFoundError
import xml.etree.ElementTree as ET

from .config import ROOT, protocol
from .workflow import read, write, file_hash, source_hash, verify_data


def execution_environment():
    packages = {}
    for name in ("numpy", "scipy", "highspy", "z3-solver", "pyscipopt", "psutil"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not_installed"
    return {"python": platform.python_version(), "system": platform.system(),
            "machine": platform.machine(), "packages": packages}


def audit_data(study, out=None):
    study = Path(study)
    preparation = verify_data(study)
    sources = read(study/"source_records.json")
    tasks = read(study/"natural_tasks.json")["records"]
    test = {s["ancestor_id"] for s in sources if s["split"] == "test"}
    dev = {s["ancestor_id"] for s in sources if s["split"] == "development"}
    if len(test) != 24 or len(dev) != 8 or test & dev or len(tasks) != 48:
        raise ValueError("Independent groups/counts differ")
    if {t["ancestor_id"] for t in tasks} != test or any(sum(t["ancestor_id"] == a for t in tasks) != 2 for a in test):
        raise ValueError("Every independent test base needs exactly two one-shot tasks")
    from .independent import model_identity
    if len({model_identity(s["reference_ir"]) for s in sources}) != len(sources):
        raise ValueError("Duplicate reference model across selected groups")
    result = {"version": "independent-data-audit-v1", "passed": True,
        "source": source_hash(), "preparation_sha256": file_hash(study/"preparation.json"),
        "source_hashes_verified": True, "test_bases": 24, "development_bases": 8,
        "natural_outputs_planned": 48, "human_reference_reviews": "pending_separate_gate",
        "selection_used_method_outcomes": False, "lp_import": "HiGHS numerical LP import, exact rational interpretation of imported decimals"}
    write(out or study/"data_audit.json", result)
    return result


def method_fixtures(study, out=None):
    study = Path(study)
    verify_data(study)
    from .recent_baselines import check_orsmt, METHODS
    upstream = check_orsmt()
    tests = ["tests/test_fresh_study.py", "tests/test_fresh_v2_contract.py", "tests/test_fresh_v2_pipeline.py",
             "tests/test_fresh_v3_search.py", "tests/test_fresh_independent.py", "tests/test_fresh_recent_baselines.py",
             "tests/test_solver_wrapper.py::test_lp_worker_uses_one_native_thread"]
    if protocol()["version"] == "equiceval-fresh-study-v5":
        tests.extend(["tests/test_fresh_v5.py", "tests/test_fresh_budget_durability.py"])
    junit = study/"supplement_fixture_tests.xml"
    completed = subprocess.run([sys.executable, "-m", "pytest", "-q", *tests, "--junitxml", str(junit.resolve())],
        cwd=ROOT, capture_output=True, text=True)
    (study/"supplement_fixture_tests.log").write_text(completed.stdout+completed.stderr)
    if completed.returncode or not junit.exists():
        raise ValueError("Supplement fixtures failed; inspect supplement_fixture_tests.log")
    suites = ET.parse(junit).getroot()
    if any(int(s.get(k, 0)) for s in suites.iter("testsuite") for k in ("failures", "errors", "skipped")):
        raise ValueError("Every mandatory fixture must run without failures or skips")
    result = {"version": "independent-method-fixtures-v1", "passed": True, "source": source_hash(),
        "validated_methods": [*protocol()["registered_methods"], *sorted(METHODS)],
        "orsmt": upstream, "junit": junit.name, "junit_sha256": file_hash(junit), "paid_calls": 0}
    write(out or study/"method_fixtures.json", result)
    return result


def validate_development(study, runs):
    """Read completed journals; an adapter pilot is not a performance claim."""
    from .workflow import analyze
    study = Path(study)
    required = {"g1_p1_graph_feedback", "llm_gpt_oss", "hybrid_gpt_oss", "equivamap_native", "equivamap_proposals_p1",
                "sover_native", "sover_proposals_p1", "orsmt_native", "orsmt_mappings_p1", "sover_full_ir_linear_p1", "sover_affine_full_ir_p1"}
    expected = {r["record_id"] for r in read(study/"development.json")["records"]}
    observed, inputs = set(), []
    for run in map(Path, runs):
        manifest = read(run/"manifest.json")
        if manifest["split"] != "development" or manifest["seconds"] != 120 or set(manifest["records"]) != expected:
            raise ValueError("Development tables require every external development base at 120 seconds")
        report = analyze(study, run)
        observed.update(report["methods"])
        inputs.append({"path": str(run.resolve().relative_to(study.resolve())), "manifest_sha256": file_hash(run/"manifest.json"),
                       "decisions_sha256": file_hash(run/"decisions.json"), "summary_sha256": file_hash(run/"summary.json")})
    if required-observed:
        raise ValueError("Missing development methods: "+", ".join(sorted(required-observed)))
    result = {"version": "independent-development-validation-v1", "passed": True,
              "source": source_hash(), "methods": sorted(observed), "inputs": inputs,
              "interpretation": "Published-model identity adapter pilot; not LLM formulation-generation accuracy."}
    write(study/"development_validation.json", result)
    return result


def freeze(study, baseline_fixture, *, scope="all"):
    from .collection import check_reference_reviews, validate_pricing
    from .baselines import check_upstream
    from .external import check_sover
    from .recent_baselines import check_orsmt
    from . import workflow
    study = Path(study)
    verify_data(study)
    if scope != "all" or (study/"freeze.json").exists():
        raise ValueError("Independent v4 freeze is all-cohort and one-shot")
    check_reference_reviews(study)
    validate_pricing(study)
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", "src", "experiments", "configs", "scripts", "prompts", "schemas", "tests"], cwd=ROOT, text=True)
    if dirty.strip():
        raise ValueError("Commit source and tests before the independent method freeze")
    for name in ("data_audit", "method_fixtures", "development_validation"):
        value = read(study/(name+".json"))
        if value.get("passed") is not True or value.get("source") != source_hash():
            raise ValueError("Current gate required: "+name)
    methods = read(study/"method_fixtures.json")
    if file_hash(study/methods["junit"]) != methods["junit_sha256"]:
        raise ValueError("Fixture test result changed")
    fixture = read(baseline_fixture)
    required = {b+"_"+mode for b in ("equivamap", "sover") for mode in ("native", "proposals_p1")}
    if (fixture.get("passed") is not True or fixture.get("source") != source_hash()
            or fixture.get("protocol_sha256") != file_hash(workflow.PROTOCOL)
            or not required <= set(fixture.get("validated_methods", []))):
        raise ValueError("Current official-baseline production fixtures required")
    for item in fixture.get("raw_fixtures", []):
        if file_hash(ROOT/item["path"]) != item["sha256"]:
            raise ValueError("Official baseline raw fixture changed")
    for run in read(study/"development_validation.json")["inputs"]:
        for name in ("manifest", "decisions", "summary"):
            if file_hash(study/run["path"]/(name+".json")) != run[name+"_sha256"]:
                raise ValueError("Validated development artifacts changed")
    history = read(study/"budget_history.json")["requests"]
    current = read(study/"budget.json")["requests"]
    if any(current.get(k) != v for k, v in history.items()):
        raise ValueError("Historical charges/reservations were changed or omitted")
    from .collection import budget_status
    if protocol()["version"] == "equiceval-fresh-study-v5":
        if not budget_status(study)["reconciled"]:
            raise ValueError("Every missing-usage request needs a validated cost interval")
        write(study/"cost_bounds_at_freeze.json", read(study/"cost_bounds.json"))
    if protocol()["version"] != "equiceval-fresh-study-v5" and any(v["status"] != "settled" for k, v in current.items() if k not in history):
        raise ValueError("Reconcile new development reservations before freeze")
    locked = ("pricing.json", "data_audit.json", "method_fixtures.json", "development_validation.json",
              "reference_reviewer1.json", "reference_reviewer2.json", "reference_adjudication.json")
    if protocol()["version"] == "equiceval-fresh-study-v5":
        locked += ("cost_bounds_at_freeze.json", "ra_threshold.json")
        if (study/"accounting_amendment.json").exists():
            locked += ("accounting_amendment.json", "campaign_rounds_at_freeze.json")
    result = {"version": "fresh-supplement-freeze-v1", "scope": "all", "source_sha256": source_hash(),
              "created_utc": datetime.now(timezone.utc).isoformat(), "data": read(study/"preparation.json"),
              "primary": protocol()["primary"], "prior_confirmation": "immutable_v3_controlled",
              "locked_files": {n: file_hash(study/n) for n in locked},
              "baseline_fixture_path": str(Path(baseline_fixture).resolve().relative_to(study.resolve())), "baseline_fixture_sha256": file_hash(baseline_fixture),
              "fixture_file_hashes": {str((ROOT/item["path"]).resolve().relative_to(study.resolve())): item["sha256"]
                                      for item in fixture["raw_fixtures"]},
              "upstream": {"equivamap": check_upstream(), "sover": check_sover(), "orsmt": check_orsmt()},
              "registered_externally": False}
    write(study/"freeze.json", result)
    return result


def require_freeze(study):
    from .baselines import check_upstream
    from .external import check_sover
    from .recent_baselines import check_orsmt
    study = Path(study)
    verify_data(study)
    lock = read(study/"freeze.json")
    if lock["source_sha256"] != source_hash() or lock["data"] != read(study/"preparation.json"):
        raise ValueError("Independent method/source/data changed after freeze")
    if any(file_hash(study/name) != value for name, value in lock["locked_files"].items()):
        raise ValueError("Frozen independent reviews/configuration changed")
    if file_hash(study/lock["baseline_fixture_path"]) != lock["baseline_fixture_sha256"]:
        raise ValueError("Frozen official fixture changed")
    if any(file_hash(study/name) != value for name, value in lock["fixture_file_hashes"].items()):
        raise ValueError("Frozen raw baseline fixture changed")
    expected = {"equivamap": check_upstream(), "sover": check_sover(), "orsmt": check_orsmt()}
    if lock["upstream"] != expected or lock["primary"] != protocol()["primary"]:
        raise ValueError("Frozen baseline/endpoint changed")
    if (study/"invalidated.json").exists():
        raise ValueError("Invalidated study")
    return lock
