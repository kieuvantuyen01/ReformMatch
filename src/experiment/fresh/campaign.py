"""V5 campaign gates, finite development rounds and multiple comparisons."""
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import tarfile

from .config import ROOT, protocol
from .workflow import read, write, file_hash, source_hash, verify_data

DEV_SPLITS = {"development", "development_identity", "development_comparison"}
COMPARISON_METHODS = {"g1_p1_graph_feedback", "llm_gpt_oss", "hybrid_gpt_oss",
    "equivamap_native", "equivamap_proposals_p1", "sover_native", "sover_proposals_p1",
    "orsmt_native", "orsmt_mappings_p1", "sover_full_ir_linear_p1", "sover_affine_full_ir_p1"}

ACCOUNTING_PATCH_FILES = {
    "src/experiment/fresh/collection.py", "src/experiment/fresh/costs.py",
    "src/experiment/fresh/campaign.py", "src/experiment/fresh/supplement.py",
    "tests/test_fresh_budget_durability.py"}


def accounting_amendment(study, registry, source):
    """One explicit, source-bound exception; no extra performance tuning."""
    import hashlib
    path = Path(study)/"accounting_amendment.json"
    if not path.exists() or len(registry["rounds"]) != 3:
        raise ValueError("Three development versions exhausted; no automatic extra round")
    value = read(path)
    previous = registry["rounds"][-1]
    if (value.get("version") != "fresh-accounting-amendment-v1" or value.get("approved_by") != "user"
            or not value.get("approval_text") or value.get("additional_versions") != 1
            or value.get("purpose") != "accounting_durability_verification"
            or value.get("source") != source
            or value.get("prior_sources") != [r["source"] for r in registry["rounds"]]
            or (Path(study)/"freeze.json").exists()):
        raise ValueError("Accounting amendment does not authorize this source/version")
    snapshot = Path(study)/previous["source_snapshot"]
    if file_hash(snapshot) != previous["source_snapshot_sha256"]:
        raise ValueError("Prior source snapshot changed")
    with tarfile.open(snapshot) as archive:
        before = {m.name:hashlib.sha256(archive.extractfile(m).read()).hexdigest()
                  for m in archive.getmembers() if m.isfile()}
    after = {str(p.relative_to(ROOT)):file_hash(p)
             for folder in ("src","experiments","configs","scripts","prompts","schemas","tests")
             for p in (ROOT/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    changes = {name:{"before":before.get(name),"after":after.get(name)}
               for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    if not changes or set(changes)-ACCOUNTING_PATCH_FILES or changes != value.get("changes"):
        raise ValueError("Accounting amendment cannot change the method, data, prompts or endpoint")
    return {"accounting_amendment_sha256":file_hash(path), "purpose":value["purpose"]}


def register_round(study):
    config = protocol()
    path = ROOT/config["evaluation"]["round_ledger"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        registry = read(path) if path.exists() else {"version": "fresh-development-rounds-v1", "rounds": []}
        source = source_hash()
        existing = next((r for r in registry["rounds"] if r["source"] == source), None)
        if existing:
            return existing
        extra = {}
        if len(registry["rounds"]) >= config["evaluation"]["max_development_rounds"]:
            extra = accounting_amendment(study, registry, source)
        snapshot = Path(study)/"campaign_sources"/f"round_{len(registry['rounds'])+1}.tar.gz"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(snapshot,"w:gz") as archive:
            for folder in ("src","experiments","configs","scripts","prompts","schemas","tests"):
                for item in sorted((ROOT/folder).rglob("*")):
                    if item.is_file() and "__pycache__" not in item.parts:
                        archive.add(item,arcname=str(item.relative_to(ROOT)),recursive=False)
        if source_hash() != source:
            raise ValueError("Source changed while creating the development snapshot")
        entry = {"round": len(registry["rounds"])+1, "source": source, "study": str(Path(study).resolve()),
                 "source_snapshot":str(snapshot.relative_to(Path(study))), "source_snapshot_sha256":file_hash(snapshot),
                 "started_utc": datetime.now(timezone.utc).isoformat(), **extra}
        registry["rounds"].append(entry);write(path, registry)
        return entry


def register_confirmation(study, out, split, task, methods, seconds, shard_count, shard_index):
    """Each method/cohort/budget may have one shard family; resume stays put."""
    study = Path(study)
    canonical = "natural" if split in {"natural", "comparison"} else split
    path = study/"confirmation_registry.json"
    with path.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        registry = read(path) if path.exists() else {"version":"fresh-confirmation-registry-v1", "tasks":{}}
        updates = {}
        for method in methods:
            key = ":".join(map(str,(canonical,task,seconds,method)))
            previous = registry["tasks"].get(key,{"shard_count":shard_count,"outputs":{}})
            outputs = dict(previous["outputs"])
            destination = str(Path(out).resolve())
            if previous["shard_count"] != shard_count or str(shard_index) in outputs and outputs[str(shard_index)] != destination:
                raise ValueError("Confirmation task already dispatched elsewhere; only exact resume is allowed")
            outputs[str(shard_index)] = destination
            updates[key] = {"shard_count":shard_count,"outputs":outputs}
        registry["tasks"].update(updates);write(path,registry)
    return registry


def audit_data(study, out=None):
    from .supplement import audit_data as external_audit
    study = Path(study)
    value = external_audit(study, out)
    dev = read(study/"development.json")["records"]
    test = read(study/"test.json")["records"]
    if len(test) != 528 or len({r["ancestor_id"] for r in test}) != 48:
        raise ValueError("V5 controlled test size differs")
    if {r["ancestor_id"] for r in dev} & {r["ancestor_id"] for r in test}:
        raise ValueError("V5 controlled ancestor leakage")
    if len(read(study/"development_comparison.json")["records"]) != 24:
        raise ValueError("Paid development subset differs")
    value.update(version="fresh-v5-data-audit", controlled_pairs=528, controlled_bases=48,
                 controlled_seed=protocol()["design"]["controlled_seed"], source=source_hash())
    write(out or study/"data_audit.json", value)
    return value


def method_fixtures(study, out=None):
    from .supplement import method_fixtures as fixtures
    return fixtures(study, out)


def familywise_comparison(records, decisions, config, *, cohorts):
    from .analysis import paired_bootstrap
    p = config["primary"];controls = p["controls"]
    observed = {d["method"] for d in decisions}
    if not {p["full"], *controls} <= observed:
        return {"status": "not_estimable", "reason": "missing_registered_comparison_methods", "clear_improvement": False}
    positives = [r for r in records if r.get("cohort") in cohorts and r.get("gold", {}).get("discovery_positive") is True]
    bases = {r["ancestor_id"] for r in positives}
    if len(bases) < p["minimum_positive_bases_for_inference"]:
        return {"status": "not_estimable", "reason": "insufficient_positive_base_clusters", "positive_bases": len(bases), "clear_improvement": False}
    confidence = 1-(1-p["confidence"])/len(controls)
    effects = {}
    for control in controls:
        common = dict(full=p["full"], control=control, repeats=p["bootstrap_repeats"], seed=config["seed"],
                      minimum_effect=p["minimum_effect"], cohorts=cohorts)
        nominal = paired_bootstrap(records, decisions, confidence=p["confidence"], **common)
        adjusted = paired_bootstrap(records, decisions, confidence=confidence, **common)
        effects[control] = {"difference": nominal["difference"], "ci95": nominal["ci95"],
            "adjusted_ci": adjusted["ci95"], "adjusted_confidence": confidence,
            "clear_improvement": adjusted["clear_improvement"], "n_bases": nominal["n_bases"], "n_pairs": nominal["n_pairs"]}
    return {"status": "estimated", "full": p["full"], "multiplicity": "bonferroni", "family_confidence": p["confidence"],
            "minimum_effect": p["minimum_effect"], "comparisons": effects,
            "clear_improvement": all(v["clear_improvement"] for v in effects.values()),
            "power": "not_established", "interpretation": "Conditional on positive-labelled outputs and observed LLM responses; bootstrap intervals are approximate."}


def enhance_report(study, lock, records, decisions, report):
    from .costs import close_bounds
    from .collection import budget_status
    close_bounds(study)
    report["budget"] = budget_status(study)
    config = protocol()
    report.update(study_version=config["version"], study_role="v5_new_confirmation_after_development")
    if lock["split"] == "development" and lock["task"] == "discovery" and "primary" in report:
        report["graph_ablation"] = report.pop("primary")
        report["graph_ablation"]["exploratory"] = True
    if lock["task"] == "discovery" and lock["seconds"] == 120 and lock["split"] in {"natural", "comparison", "development_comparison", "controlled_comparison"}:
        report["primary"] = familywise_comparison(records, decisions, config,
            cohorts=("natural",) if lock["split"] in {"natural", "comparison"} else ("external", "controlled"))
        report["confirmatory_eligible"] = lock["split"] in {"natural", "comparison"} and lock["shard"] == [1, 0]
        if lock["split"] not in {"natural", "comparison"}:
            report["primary"]["exploratory"] = True
    report["paper_ready"] = False


def validate_development(study, runs):
    from .workflow import analyze, validate_run_inputs
    study = Path(study)
    if (study/"freeze.json").exists():
        raise ValueError("Frozen development validation is immutable; inspect status or reanalysis instead")
    verify_data(study)
    found, identities, inputs, comparison = set(), set(), [], None
    ablation_complete = False
    internal_complete = False
    for directory in map(Path, runs):
        lock = read(directory/"manifest.json");validate_run_inputs(study, lock)
        if lock["split"] not in DEV_SPLITS or lock["shard"] != [1, 0]:
            raise ValueError("Validate complete merged development tables")
        if lock["split"] in {"development_identity", "development_comparison"} and lock["seconds"] != 120:
            raise ValueError("Identity and baseline development tasks require 120 seconds")
        report = analyze(study, directory)
        if lock["split"] == "development_identity":
            rows = read(directory/"decisions.json")
            identities.update(d["record_id"] for d in rows if d["method"] == "g1_p1_graph_feedback" and d["verdict"] == "certified" and d.get("oracle_agreement") is True and d.get("replay_passed"))
        if lock["split"] == "development_comparison":
            expected = {r["record_id"] for r in read(study/"development_comparison.json")["records"]}
            if set(lock["records"]) != expected:raise ValueError("Incomplete fixed paid-development subset")
            found.update(report["methods"]);comparison = report.get("primary")
        if lock["split"] == "development" and lock["task"] == "discovery":
            from .config import CORE
            expected = {r["record_id"] for r in read(study/"development.json")["records"] if r.get("gold",{}).get("discovery_positive") is True}
            if lock["seconds"] != 30 or set(lock["records"]) != expected or not set(CORE) <= set(lock["methods"]):
                raise ValueError("Core ablation needs every positive development pair and all seven 30-second discovery arms")
            ablation_complete = True
        if lock["split"] == "development" and lock["task"] == "supplied":
            expected = {r["record_id"] for r in read(study/"development.json")["records"]}
            if lock["seconds"] == 30 and set(lock["records"]) == expected and set(protocol()["baselines"]["internal"]) <= set(lock["methods"]):
                internal_complete = True
        inputs.append({"path":str(directory.resolve().relative_to(study.resolve())),
            **{name+"_sha256": file_hash(directory/(name+".json")) for name in ("manifest", "decisions", "summary")}})
    expected_ids = {r["record_id"] for r in read(study/"development_identity.json")["records"]}
    if identities != expected_ids:raise ValueError("Core must independently certify all eight development identities")
    if not COMPARISON_METHODS <= found:raise ValueError("Missing registered live-development methods")
    if not ablation_complete:raise ValueError("Missing seven-arm Core discovery ablation; supplied-mapping classification is a separate task")
    if not internal_complete:raise ValueError("Missing development classification table for internal baselines and Refai--Ahmed")
    # Development selects a version; its intervals are exploratory after tuning.
    # Formal adjusted-CI success is reserved for the single locked test.
    advantage = bool(comparison and comparison.get("comparisons") and all(
        v["difference"] >= protocol()["primary"]["minimum_effect"] for v in comparison["comparisons"].values()))
    value = {"version":"fresh-v5-development-validation", "passed":True, "source":source_hash(),
             "identity_certified":len(identities), "methods":sorted(found), "inputs":inputs,
             "core_discovery_ablation_complete":ablation_complete,
             "internal_classification_complete":internal_complete,
             "development_superiority":comparison, "development_effect_threshold_met":advantage, "ready_to_freeze":advantage}
    write(study/"development_validation.json",value)
    return value


def freeze(study, baseline_fixture, *, scope="all"):
    from .supplement import freeze as freeze_external
    study = Path(study)
    # Reference reviews remain a first-class gate; never create human answers.
    from .collection import check_reference_reviews
    check_reference_reviews(study)
    development = read(study/"development_validation.json")
    if not development.get("ready_to_freeze") or development.get("identity_certified") != 8 or not development.get("core_discovery_ablation_complete") or not development.get("internal_classification_complete"):
        raise ValueError("Development has not met the preselected superiority/readiness gates")
    threshold = read(study/"ra_threshold.json")
    if threshold.get("source") != source_hash() or threshold.get("development_sha256") != file_hash(study/"development.json"):
        raise ValueError("Select the Refai--Ahmed threshold on current development data before freeze")
    from .costs import close_bounds
    close_bounds(study)
    registry = read(ROOT/protocol()["evaluation"]["round_ledger"])
    if len(registry["rounds"]) > 3:
        if (len(registry["rounds"]) != 4 or registry["rounds"][-1]["source"] != source_hash()
                or accounting_amendment(study, {**registry,"rounds":registry["rounds"][:3]}, source_hash())
                .get("accounting_amendment_sha256") != registry["rounds"][-1].get("accounting_amendment_sha256")):
            raise ValueError("Only the single approved accounting verification version may freeze")
    write(study/"campaign_rounds_at_freeze.json",registry)
    return freeze_external(study, baseline_fixture, scope=scope)


def require_freeze(study):
    from .supplement import require_freeze as require_external
    return require_external(study)
