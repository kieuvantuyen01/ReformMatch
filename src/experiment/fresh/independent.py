"""Pinned Bench4Opt ingestion and a separate, unrun supplementary study.

Only data and LP text are read. Published Python programs are never executed.
Selection uses source structure and hashes, never any evaluator outcome.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.request import urlopen

from src.equiceval.replay import digest
from .workflow import ROOT, read, write, file_hash, data_builder_hash

DATASET = "ZiweiZhu0513/bench4opt"
REVISION = "7864b928776b9a190fbb24d398a0c6c3e418c429"
INDEX_SHA256 = "a2fa53bb341fbf1fd756bcf94b8be89395c9a4de41e7a876143cd2cdbf89bee4"


def source_path(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or path.parts[0] not in {"lp_code", "lp_data"}:
        raise ValueError("Unsafe source path")
    return str(path)


def fetch(destination):
    """Fetch the immutable source release; no provider or generated-code calls."""
    destination = Path(destination)
    def download(name):
        path = destination/name
        if not path.exists():
            with urlopen(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}", timeout=60) as response:
                raw = response.read(32*1024*1024+1)
            if len(raw) > 32*1024*1024:
                raise ValueError("Source file exceeds download limit")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        return name, file_hash(path)
    download("test.jsonl")
    if file_hash(destination/"test.jsonl") != INDEX_SHA256:
        raise ValueError("Bench4Opt index hash differs from the pinned release")
    rows = [json.loads(line) for line in (destination/"test.jsonl").read_text().splitlines()]
    names = sorted({source_path(r[k]) for r in rows for k in ("reference_lp_path", "data_path")})
    names += ["README.md"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = dict(pool.map(download, names))
    files["test.jsonl"] = INDEX_SHA256
    receipt = {"dataset": DATASET, "revision": REVISION, "license": "CC-BY-4.0", "rows": len(rows),
               "files": files, "source": f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}"}
    if (destination/"source.json").exists() and read(destination/"source.json") != receipt:
        raise ValueError("Downloaded source differs from the previous receipt")
    write(destination/"source.json", receipt)
    return receipt


def normalize_model(ir):
    """Retain unbounded domains as JSON strings, without imposing new bounds."""
    ir = deepcopy(ir)
    ir["metadata"] = {"source": "Bench4Opt", "lp_import": "HiGHS numerical parse"}
    for v in ir["variables"].values():
        if v.get("provenance") == "equivaformulation":
            v["provenance"] = "Bench4Opt LP"
        for key in ("lower_bound", "upper_bound"):
            value = v[key]
            v[key] = str(value) if not isfinite(float(value)) else str(Fraction(str(value)))
    for r in ir["constraints"]:
        r["coeffs"] = {n: str(Fraction(str(a))) for n, a in r["coeffs"].items()}
        r["constant"] = str(Fraction(str(r["constant"])))
    ir["objective_coeffs"] = {n: str(Fraction(str(a))) for n, a in ir["objective_coeffs"].items()}
    ir["objective_constant"] = str(Fraction(str(ir["objective_constant"])))
    return ir


def model_identity(ir):
    """Ignore names of models/rows, row order, and descriptive metadata."""
    variables = {n: {k: v[k] for k in ("var_type", "lower_bound", "upper_bound")} for n, v in ir["variables"].items()}
    constraints = sorted([{"coeffs": r["coeffs"], "constant": r["constant"], "sense": r["sense"]}
                          for r in ir["constraints"]], key=digest)
    return digest({"variables": variables, "constraints": constraints,
                   "objective": [ir["objective_sense"], ir["objective_coeffs"], ir["objective_constant"]]})


def require_linear_lp(path):
    """HiGHS can read QPs; never silently discard their Hessian on LP export."""
    import highspy
    from src.benchmark.equivaformulation import _sanitize_lp_names
    with tempfile.TemporaryDirectory() as directory:
        sanitized = Path(directory)/"reference.lp"
        sanitized.write_text(_sanitize_lp_names(Path(path).read_text()))
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        if highs.readModel(str(sanitized)) != highspy.HighsStatus.kOk:
            raise ValueError("source_LP_parse_failure")
        imported = highs.getModel()
        if any(imported.hessian_.value_):
            raise ValueError("quadratic_objective_outside_linear_scope")
        if set(imported.lp_.integrality_)-{highspy.HighsVarType.kContinuous, highspy.HighsVarType.kInteger}:
            raise ValueError("nonstandard_variable_domain_outside_linear_scope")


def inventory(source, max_variables=64, max_rows=512):
    from src.benchmark.equivaformulation import lp_to_canonical_ir
    from src.benchmark.verified_evaluation import ir_to_dict
    source = Path(source)
    receipt = read(source/"source.json")
    if receipt.get("revision") != REVISION or receipt.get("dataset") != DATASET:
        raise ValueError("Unpinned source")
    if any(file_hash(source/name) != value for name, value in receipt["files"].items()):
        raise ValueError("Source receipt hash mismatch")
    rows = [json.loads(line) for line in (source/"test.jsonl").read_text().splitlines()]
    groups, ledger = defaultdict(list), []
    for row in rows:
        entry = {"source_id": row["id"], "reference_lp_path": row["reference_lp_path"],
                 "criterion": "source_format_and_size_only"}
        try:
            require_linear_lp(source/source_path(row["reference_lp_path"]))
            ir = normalize_model(ir_to_dict(lp_to_canonical_ir(source/source_path(row["reference_lp_path"]))))
            variables, constraints = len(ir["variables"]), len(ir["constraints"])
            if not 1 <= variables <= max_variables or constraints > max_rows:
                raise ValueError("outside_declared_size_envelope")
            if not row.get("problem") or not isinstance(read(source/source_path(row["data_path"])), dict):
                raise ValueError("missing_problem_or_parameter_object")
            identity = model_identity(ir)
            groups[identity].append({"source": row, "reference_ir": ir})
            entry.update(status="eligible", identity=identity, variables=variables, constraints=constraints)
        except (ValueError, KeyError, RuntimeError, TypeError) as exc:
            entry.update(status="excluded_before_method_run", reason=str(exc))
        ledger.append(entry)
    return groups, ledger, receipt


def prepare(destination, config, protocol_path):
    """24 external bases / 48 future outputs, independent of the toy generator."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Independent preparation requires a new directory")
    spec = config["independent"]
    groups, ledger, receipt = inventory(spec["source_root"], spec["max_variables"], spec["max_rows"])
    # Balance source size without consulting proof/LLM outcomes. Abstract-level
    # duplicates with the same normalized reference stay in one source group.
    buckets = defaultdict(list)
    for identity, rows in groups.items():
        size = len(rows[0]["reference_ir"]["variables"])
        bucket = "small" if size <= 4 else "medium" if size <= 16 else "large"
        buckets[bucket].append(identity)
    for values in buckets.values():
        values.sort(key=lambda key: digest([config["seed"], key]))
    ordered = []
    while any(buckets.values()):
        for bucket in ("small", "medium", "large"):
            if buckets[bucket]:
                ordered.append(buckets[bucket].pop(0))
    n_test, n_dev = spec["test_bases"], spec["development_bases"]
    if len(ordered) < n_test+n_dev:
        raise ValueError("Insufficient independent source groups; never silently shrink the cohort")
    # Both partitions are selected before any method runs. Development groups
    # are disjoint from all test references and their abstract-level duplicates.
    chosen = {"test": ordered[:n_test], "development": ordered[n_test:n_test+n_dev]}
    tasks, development, sources = [], [], []
    source = Path(spec["source_root"])
    for split, identities in chosen.items():
        for identity in identities:
            members = sorted(groups[identity], key=lambda r: (bool(r["source"].get("wp_type")), r["source"]["id"]))
            item = members[0]
            row, reference = item["source"], item["reference_ir"]
            ancestor = "bench4opt:"+identity[:20]
            text = row["problem"]+"\n\nParameter data (JSON):\n"+json.dumps(read(source/row["data_path"]), sort_keys=True)
            provenance = {"dataset": DATASET, "revision": REVISION, "license": "CC-BY-4.0", "source_id": row["id"],
                "source_group": identity, "source_member_ids": [m["source"]["id"] for m in members],
                "description_sha256": digest(row["problem"]), "reference_lp_path": row["reference_lp_path"],
                "reference_lp_sha256": receipt["files"][row["reference_lp_path"]],
                "parameter_path": row["data_path"], "parameter_sha256": receipt["files"][row["data_path"]]}
            sources.append({"ancestor_id": ancestor, "split": split, "source": provenance,
                            "text": text, "reference_ir": reference})
            if split == "test":
                for style in ("direct", "alternative"):
                    tasks.append({"record_id": ancestor+":"+style, "ancestor_id": ancestor,
                        "family": "Bench4Opt", "prompt_id": style, "text": text, "reference_ir": reference,
                        "source": provenance, "reference_audit": "pending_two_reviewers", "split": "test", "cohort": "natural"})
            else:
                # A label-free adapter pilot. This is a published-model identity
                # fixture, not a claim about independent LLM modelling accuracy.
                mapping = {"direction": "reference_from_candidate", "expressions": {
                    n: {"coeffs": {n: "1"}, "constant": "0"} for n in reference["variables"]}}
                development.append({"record_id": ancestor+":identity", "ancestor_id": ancestor,
                    "family": "Bench4Opt", "cohort": "external", "split": "development", "relation": "source_identity_fixture",
                    "reference_ir": reference, "candidate_ir": deepcopy(reference), "supplied_mapping": mapping,
                    "source": provenance, "gold": {"supplied_map": True, "discovery_positive": True, "global_negative": None,
                    "scope": "provided_mapping", "basis": "identical_published_IR"}})
    files = {"development.json": {"version": "independent-data-v1", "records": development},
             "test.json": {"version": "independent-data-v1", "records": []},
             "natural_tasks.json": {"version": "independent-data-v1", "records": tasks},
             "source_records.json": sources, "source_inventory.json": ledger,
             "source_receipt.json": receipt, "selections.json": {"equivamap_controlled": [],
             "equivamap_natural": [r["record_id"] for r in tasks]}}
    for name, value in files.items():
        write(destination/name, value)
    history = Path(spec["history_budget"])
    budget = read(history)
    # Import request IDs once, including unresolved reservations. The live
    # ledger remains mutable; its starting snapshot and source hash are locked.
    write(destination/"budget.json", budget)
    write(destination/"budget_history.json", {"source": str(history), "sha256": file_hash(history),
          "requests": budget["requests"]})
    files["budget_history.json"] = None
    ancestors = sorted({r["ancestor_id"] for r in tasks})
    roster = read(spec["reviewer_roster"])
    for reviewer in ("reviewer1", "reviewer2"):
        write(destination/f"reference_{reviewer}.json", [{"ancestor_id": a, "reviewer": roster[reviewer], "status": None, "notes": ""} for a in ancestors])
    write(destination/"reviewer_roster.json", roster)
    files["reviewer_roster.json"] = None
    write(destination/"reference_adjudication.json", [])
    write(destination/"reference_packets.json", [{k: r[k] for k in ("ancestor_id", "text", "reference_ir", "source")}
          for r in sources if r["split"] == "test"])
    files["reference_packets.json"] = None
    preparation = {"version": "fresh-independent-preparation-v1", "protocol_sha256": file_hash(protocol_path),
        "data_builder_sha256": data_builder_hash(), "importer_sha256": file_hash(Path(__file__)),
        "reader_sources": {name: file_hash(ROOT/name) for name in (
            "src/benchmark/equivaformulation.py", "src/benchmark/verified_evaluation.py")},
        "counts": {"development_bases": n_dev, "test_bases": n_test, "natural_tasks": len(tasks)},
        "source_groups": chosen, "historical_results_used": False, "selection_used_method_outcomes": False,
        "reference_review_status": "pending", "dataset": receipt["dataset"], "revision": REVISION,
        "source_size_buckets": dict(Counter("small" if len(r["reference_ir"]["variables"]) <= 4 else
            "medium" if len(r["reference_ir"]["variables"]) <= 16 else "large" for r in tasks[::2])),
        "files": {name: file_hash(destination/name) for name in files},
        "scope": "Public external references; no claim of model pretraining decontamination or unseen-family generalization."}
    write(destination/"preparation.json", preparation)
    review_index = ["# Rà reference độc lập — Sơn và Hoàng", "",
        "Hai người điền riêng reference_reviewer1.json (Sơn) và reference_reviewer2.json (Hoàng).",
        "Mỗi bài cần đối chiếu mô tả, dữ liệu số, miền biến, ràng buộc và mục tiêu. Điền status pass/fail và notes; không suy từ kết quả evaluator.", "",
        "Nguồn Bench4Opt, ZiweiZhu0513 và cộng sự (ORGEval), CC-BY-4.0. Phiên bản và SHA-256 nằm trong source_receipt.json.", "",
        "| Bài | Nguồn | Số biến | Số hàng | Phiếu |", "|---|---|---:|---:|---|"]
    for s in sources:
        if s["split"] != "test":
            continue
        name = s["ancestor_id"].replace(":", "_")
        folder = destination/"review_packets"/name
        write(folder/"reference_ir.json", s["reference_ir"])
        folder.joinpath("reference.lp").write_bytes(source.joinpath(s["source"]["reference_lp_path"]).read_bytes())
        folder.joinpath("reference.md").write_text("# "+s["ancestor_id"]+"\n\n"+s["text"]+
            "\n\n## Reference để đối chiếu\n\n[LP gốc](reference.lp) · [JSON nhập từ LP](reference_ir.json)\n\n"+
            "Kiểm tra bản nhập số từ LP, dấu ràng buộc, cận và kiểu biến; mô tả gốc có thể có lỗi cần ghi lại.\n")
        review_index.append(f'| {s["ancestor_id"]} | {s["source"]["source_id"]} | {len(s["reference_ir"]["variables"])} | '
            f'{len(s["reference_ir"]["constraints"])} | [Mở](review_packets/{name}/reference.md) |')
    (destination/"REVIEW.md").write_text("\n".join(review_index)+"\n")
    return preparation


def verify_preparation(study, protocol_path):
    study = Path(study)
    p = read(study/"preparation.json")
    if (p.get("version") != "fresh-independent-preparation-v1" or p["protocol_sha256"] != file_hash(protocol_path)
            or p["data_builder_sha256"] != data_builder_hash() or p["importer_sha256"] != file_hash(Path(__file__))):
        raise ValueError("Independent source/protocol/importer changed; prepare a new version")
    if any(file_hash(study/name) != expected for name, expected in p["files"].items()):
        raise ValueError("Independent prepared data changed")
    if any(file_hash(ROOT/name) != expected for name, expected in p["reader_sources"].items()):
        raise ValueError("Independent LP/IR reader changed; prepare a new version")
    if set(p["source_groups"]["test"]) & set(p["source_groups"]["development"]):
        raise ValueError("Source group leakage")
    return p


def generation_summary(study):
    """Keep input failures in the assigned-output denominator."""
    study = Path(study)
    tasks = read(study/"natural_tasks.json")["records"]
    statuses, input_tokens, output_tokens, missing_usage = Counter(), 0, 0, 0
    for task in tasks:
        path = study/"natural_raw"/(task["record_id"].replace(":", "_")+".json")
        if not path.exists():
            statuses["not_dispatched_or_pending"] += 1
            continue
        raw = read(path)
        statuses[raw["status"]] += 1
        response = raw.get("response", {})
        if response.get("request_parameters", {}).get("usage_reported") is not True:
            missing_usage += 1
        input_tokens += response.get("input_tokens", 0)
        output_tokens += response.get("output_tokens", 0)
    return {"assigned_outputs": len(tasks), "assigned_bases": len({t["ancestor_id"] for t in tasks}),
            "statuses": dict(statuses), "observed_input_tokens": input_tokens,
            "observed_output_tokens": output_tokens, "missing_usage": missing_usage,
            "format": "optimization_IR_JSON", "python_execution_accuracy": "not_applicable"}
