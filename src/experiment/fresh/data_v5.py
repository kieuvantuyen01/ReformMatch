"""Versioned controlled data and external development transformations for v5."""
from copy import deepcopy
from fractions import Fraction as Q
from math import isfinite
import random
from pathlib import Path

from .workflow import ROOT, read, write, file_hash
from .design import controlled, boundaries, model, variable, row
from .oracle import audit
from .independent import prepare as prepare_external, verify_preparation, model_identity


def transform(reference, relation):
    names = sorted(reference["variables"])
    translate = dict(zip(names, [f"v_{i:03d}" for i in range(len(names))]))
    mapping = {"direction": "reference_from_candidate", "expressions": {
        n: {"coeffs": {translate[n]: "1"}, "constant": "0"} for n in names}}
    if relation == "coordinate_affine":
        if reference["variables"][names[0]]["var_type"].lower() in {"integer", "int", "binary", "bin"}:
            mapping["expressions"][names[0]]["coeffs"][translate[names[0]]] = "-1"
        else:
            mapping["expressions"][names[0]]["coeffs"][translate[names[0]]] = "1/2"
    if relation == "sparse_affine" and len(names) >= 3:
        mapping["expressions"][names[0]]["coeffs"].update({translate[names[1]]: "2", translate[names[2]]: "-1"})
    variables = {translate[n]: variable("integer" if reference["variables"][n]["var_type"].lower() in {"integer", "int", "binary", "bin"} else "continuous", "-inf", "inf") for n in names}
    candidate = model(variables, [], {}, "external-development")
    source = deepcopy(reference["constraints"])
    for n, v in reference["variables"].items():
        lower, upper = v["lower_bound"], v["upper_bound"]
        if v["var_type"].lower() in {"binary", "bin"}:
            lower = max(Q(0), Q(str(lower))) if str(lower) != "-inf" else Q(0)
            upper = min(Q(1), Q(str(upper))) if str(upper) != "inf" else Q(1)
        if str(lower) != "-inf":source.append(row({n: -1}, lower))
        if str(upper) != "inf":source.append(row({n: 1}, -Q(str(upper))))
    def substitute(a, b):
        coeffs, constant = {}, Q(str(b))
        for n, value in a.items():
            e = mapping["expressions"][n]
            constant += Q(str(value))*Q(e["constant"])
            for y, w in e["coeffs"].items():
                coeffs[y] = coeffs.get(y, Q(0))+Q(str(value))*Q(w)
        return {n: str(a) for n, a in coeffs.items() if a}, str(constant)
    for i, r in enumerate(source):
        a, b = substitute(r["coeffs"], r["constant"])
        candidate["constraints"].append(row(a, b, r["sense"], f"q_{i}"))
    candidate["objective_coeffs"], candidate["objective_constant"] = substitute(reference["objective_coeffs"], reference.get("objective_constant", 0))
    candidate["objective_sense"] = reference["objective_sense"]
    if relation == "continuous_projection":
        candidate["variables"]["aux"] = variable("continuous", "-inf", "inf", True)
        original = next((r for r in candidate["constraints"] if r["sense"] == "<=" and r["coeffs"]), None)
        if original is None:
            candidate["constraints"].append(row({"aux": -1}))
        else:
            n = sorted(original["coeffs"])[0];a = Q(original["coeffs"].pop(n));original["coeffs"]["aux"] = str(a)
            candidate["constraints"].append(row({n: 1, "aux": -1} if a > 0 else {n: -1, "aux": 1}, name="aux_interval"))
    if relation == "objective_rows":
        candidate["objective_coeffs"] = {n: str(2*Q(a)) for n, a in candidate["objective_coeffs"].items()}
        candidate["objective_constant"] = str(2*Q(candidate["objective_constant"])+3)
    if relation == "rename":
        random.Random(20261115).shuffle(candidate["constraints"])
    negative = deepcopy(candidate)
    # A known changed objective is labelled only when the independent oracle decides.
    negative["objective_coeffs"] = {n: str(-Q(a)) for n, a in negative["objective_coeffs"].items()}
    return candidate, negative, mapping


def prepare(destination, config, protocol_path):
    destination = Path(destination)
    preparation = prepare_external(destination, config, protocol_path)
    identities = read(destination/"development.json")["records"]
    write(destination/"development_identity.json", {"version": "fresh-data-v5", "records": identities})
    ledger, external = [], []
    for identity in identities:
        for relation in ("rename", "coordinate_affine", "sparse_affine", "continuous_projection", "objective_rows"):
            positive, negative, mapping = transform(identity["reference_ir"], relation)
            for label, candidate in ((True, positive), (False, negative)):
                oracle = audit(identity["reference_ir"], candidate, mapping, timeout_ms=5000)
                record_id = identity["ancestor_id"]+":"+relation+(":positive" if label else ":perturbed")
                if oracle["label"] is not label:
                    ledger.append({"record_id": record_id, "expected": label, "oracle": oracle,
                        "reference_ir": identity["reference_ir"], "candidate_ir": candidate,
                        "supplied_mapping": mapping, "reason": "independent_oracle_unknown_or_disagreement"})
                external.append({"record_id": record_id, "ancestor_id": identity["ancestor_id"], "family": "Bench4Opt",
                    "cohort": "external", "split": "development", "relation": relation,
                    "reference_ir": identity["reference_ir"], "candidate_ir": candidate, "supplied_mapping": mapping,
                    "construction_expected_supplied_map": label,
                    "gold": {"scope": "provided_mapping", "supplied_map": oracle["label"],
                        "discovery_positive": oracle["label"] is True, "global_negative": None, "oracle": oracle}})
    seed = config["design"]["controlled_seed"]
    try:
        dev = controlled("development", ledger, seed)
        test = controlled("test", ledger, seed)
    finally:
        write(destination/"construction_ledger.json", ledger)
    if (len(dev), len(test)) != (264, 528):raise ValueError("Controlled v5 size differs")
    # Refuse exact canonical reference overlap with historical and external cohorts.
    test_models = {model_identity(r["reference_ir"]) for r in test}
    for path in (ROOT/"data/results/fresh_v3_20261114/study/test.json",):
        if path.exists() and test_models & {model_identity(r["reference_ir"]) for r in read(path)["records"]}:
            raise ValueError("New controlled test duplicates a historical reference")
    if test_models & {model_identity(r["reference_ir"]) for r in dev+identities}:
        raise ValueError("Reference partition leakage")
    comparison = [r for r in external if r["relation"] in config["development"]["comparison_relations"] and r["record_id"].endswith(":positive")]
    if len(comparison) != 24 or any(not r["gold"]["discovery_positive"] for r in comparison):
        raise ValueError("Fixed paid-development pairs lack independently positive answers; inspect ledger")
    files = {"development": dev+external, "development_comparison": comparison, "test": test,
             "controlled_comparison": [r for r in test if r["gold"]["discovery_positive"]], "boundary": boundaries()}
    for name, records in files.items():write(destination/(name+".json"), {"version": "fresh-data-v5", "records": records})
    # A fixed 48-pair budget cohort balanced over families and labels.
    selected = []
    for family in sorted({r["family"] for r in test}):
        for label in (False, True):
            selected += sorted([r for r in test if r["family"] == family and r["gold"]["supplied_map"] is label], key=lambda r:r["record_id"])[:4]
    write(destination/"sensitivity.json", {"version": "fresh-data-v5", "records": selected})
    files.update(development_identity=identities, sensitivity=selected)
    preparation.update(version="fresh-independent-preparation-v2", campaign_builder_sha256=file_hash(Path(__file__)))
    preparation["counts"].update(controlled_development=264, controlled_test=528, external_development=len(external), paid_development=24)
    preparation["files"].update({name+".json":file_hash(destination/(name+".json")) for name in files})
    preparation["files"]["construction_ledger.json"] = file_hash(destination/"construction_ledger.json")
    write(destination/"preparation.json", preparation)
    from .costs import close_bounds
    close_bounds(destination)
    return preparation


def verify(study, protocol_path):
    p = read(Path(study)/"preparation.json")
    if p.get("version") != "fresh-independent-preparation-v2" or p.get("campaign_builder_sha256") != file_hash(Path(__file__)):
        raise ValueError("V5 data generator changed; create a new study version")
    # Reuse source/receipt checks while preserving the versioned original record.
    if p["protocol_sha256"] != file_hash(protocol_path):raise ValueError("V5 protocol changed")
    from .workflow import data_builder_hash
    if p["data_builder_sha256"] != data_builder_hash():raise ValueError("V5 oracle/data builder changed")
    from . import independent
    if p["importer_sha256"] != file_hash(Path(independent.__file__)):raise ValueError("External importer changed")
    if any(file_hash(Path(study)/n) != h for n,h in p["files"].items()):raise ValueError("Prepared v5 input changed")
    if any(file_hash(ROOT/n) != h for n,h in p["reader_sources"].items()):raise ValueError("LP reader changed")
    if set(p["source_groups"]["test"]) & set(p["source_groups"]["development"]):raise ValueError("Source leakage")
    return p
