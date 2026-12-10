"""One-shot natural outputs, blind annotation and a shared reserved-cost ledger.

Pricing is explicit study input, never silently copied from historical runs.
Reservations survive transport errors and process termination. All students
must share the same ledger file (or partition the $100 budget in advance).
"""
from dataclasses import asdict
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from .workflow import read, write, file_hash, require_freeze, PROTOCOL
from .config import protocol


class BudgetLedger:
    def __init__(self, path, limits=None):
        self.path = Path(path)
        self.limits = limits or protocol()["budget_usd"]
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def transact(self, update):
        # The lock must survive replacing the ledger inode. Serialize and fsync
        # a separate file before replacing anything a reader can observe.
        with self.path.with_suffix(self.path.suffix+".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            history = self.path.parent/"budget_history.json"
            if self.path.exists():
                data = json.loads(self.path.read_text())
            elif history.exists():
                raise ValueError("Imported budget ledger is missing; recover before dispatch")
            else:
                data = {"version": "fresh-budget-v1", "requests": {}}
            if history.exists():
                imported = json.loads(history.read_text())["requests"]
                if any(data["requests"].get(k) != v for k, v in imported.items()):
                    raise ValueError("Imported budget requests changed or missing; recover before dispatch")
            result = update(data)
            payload = (json.dumps(data, indent=2)+"\n").encode()
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=".budget_", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, self.path)
                descriptor = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            return result

    def reserve(self, phase, upper_usd, metadata):
        if phase not in {"pilot", "main", "reserve"} or Decimal(str(upper_usd)) <= 0:
            raise ValueError("Invalid budget reservation")
        def update(data):
            def spent(row):
                return Decimal(str(row.get("actual_usd", row["reserved_usd"])))
            total = sum((spent(v) for v in data["requests"].values()), Decimal(0))
            subtotal = sum((spent(v) for v in data["requests"].values() if v["phase"] == phase), Decimal(0))
            amount = Decimal(str(upper_usd))
            cap = self.limits[phase]
            if not amount.is_finite() or total+amount > self.limits["total"] or subtotal+amount > cap:
                raise ValueError("LLM budget cap reached before dispatch")
            key = str(uuid.uuid4())
            data["requests"][key] = {"phase": phase, "reserved_usd": str(amount), "status": "reserved", "metadata": metadata}
            return key
        return self.transact(update)

    def settle(self, key, actual, response):
        def update(data):
            entry = data["requests"][key]
            if not Decimal(str(actual)).is_finite() or Decimal(str(actual)) < 0:
                raise ValueError("Invalid billed cost")
            if entry["status"] != "reserved":
                raise ValueError("Reservation already settled")
            if Decimal(str(actual)) > Decimal(entry["reserved_usd"]):
                raise ValueError("Usage exceeded conservative reservation; reconcile billing before more calls")
            entry.update(status="settled", actual_usd=str(actual), response=response)
        return self.transact(update)


def require_mutable_pricing(study):
    """Imported historic charges are not a dispatch under the new pricing."""
    study = Path(study)
    if (study/"freeze.json").exists():
        raise ValueError("Pricing locked once requests start or method is frozen")
    if (study/"budget.json").exists():
        if protocol()["version"] not in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"} or not (study/"budget_history.json").exists():
            raise ValueError("Pricing locked once requests start or method is frozen")
        from .workflow import verify_data
        verify_data(study)
        if read(study/"budget.json")["requests"] != read(study/"budget_history.json")["requests"]:
            raise ValueError("Pricing locked after the first new-study request")


def validate_pricing(study, settings=None):
    from math import isfinite
    config = protocol(settings)
    pricing = read(Path(study)/"pricing.json")
    if (pricing.get("model") != config["llm"]["model"] or not pricing.get("source")
            or not pricing.get("checked_date") or any(
                not isinstance(pricing.get(k), (int, float)) or not isfinite(pricing[k]) or pricing[k] <= 0
                for k in ("input_usd_per_million", "output_usd_per_million"))):
        raise ValueError("Verified model pricing, positive rates, source and date are required")
    return pricing


def budget_status(study):
    path = Path(study)/"budget.json"
    if not path.exists():
        return {"reconciled": True, "requests": 0, "charged_usd": 0.0, "reserved_unsettled_usd": 0.0}
    if protocol()["version"] == "equiceval-fresh-study-v5":
        from .costs import status
        return status(study, read(path))
    rows = read(path)["requests"]
    pending = [key for key, row in rows.items() if row.get("status") != "settled"]
    return {"reconciled": not pending, "requests": len(rows), "unsettled_requests": pending,
            "charged_usd": sum(float(r.get("actual_usd", 0)) for r in rows.values()),
            "reserved_unsettled_usd": sum(float(rows[k]["reserved_usd"]) for k in pending)}


def budgeted_client(study, phase, *, max_tokens=None, settings=None):
    from src.llm.bedrock import BedrockClient
    study = Path(study)
    config = protocol(settings)
    pricing = validate_pricing(study, config)
    model = config["llm"]
    if pricing["model"] != model["model"]:
        raise ValueError("Pricing/model mismatch")
    rates = [Decimal(str(pricing[k])) for k in ("input_usd_per_million", "output_usd_per_million")]
    if any(not x.is_finite() or x <= 0 for x in rates):
        raise ValueError("Invalid token rates")
    client = BedrockClient(model_id=model["model"], max_tokens=max_tokens or model["max_tokens"],
                           region_name=model["region"], technical_retries=0)
    ledger = BudgetLedger(study/"budget.json", config["budget_usd"])
    class Budgeted:
        model_name = client.model_name
        provider = client.provider
        temperature = client.temperature
        top_p = client.top_p
        max_tokens = client.max_tokens
        region_name = client.region_name
        technical_retries = model["technical_retries"]

        def call(self, prompt):
            return self._dispatch(prompt, lambda: client.call(prompt))

        def call_messages(self, messages):
            serialized = json.dumps(messages, sort_keys=True, ensure_ascii=False)
            return self._dispatch(serialized, lambda: client.call_messages(messages))

        def _dispatch(self, prompt, request):
            # UTF-8 bytes + a fixed overhead is deliberately conservative for
            # this text-only tokenizer; keep unresolved reservations if usage
            # metadata is unavailable. This is an accounting cap, not an AWS
            # invoice guarantee or account-level service quota.
            upper = (Decimal(len(prompt.encode("utf-8"))+4096)*rates[0]+
                     Decimal(client.max_tokens)*rates[1])/Decimal(10**6)
            started = time.perf_counter()
            for attempt in range(model["technical_retries"]+1):
                from hashlib import sha256
                key = ledger.reserve(phase, upper, {"model": model["model"], "prompt_sha256": sha256(prompt.encode()).hexdigest(), "attempt": attempt,
                                                    "pricing_sha256": file_hash(study/"pricing.json")})
                write(study/"requests"/(key+".json"), {"prompt": prompt, "model": model, "attempt": attempt})
                try:
                    response = request()
                except Exception as exc:
                    write(study/"requests"/(key+".error.json"), {"type": type(exc).__name__, "reason": str(exc)[:500]})
                    if attempt < model["technical_retries"] and client._technical_failure(exc):
                        time.sleep(2**attempt)
                        continue
                    raise
                path = study/"requests"/(key+".response.json")
                write(path, asdict(response))
                actual = (Decimal(response.input_tokens)*rates[0]+Decimal(response.output_tokens)*rates[1])/Decimal(10**6)
                if response.request_parameters.get("usage_reported"):
                    ledger.settle(key, actual, {"path": str(path), "sha256": file_hash(path)})
                response.latency_s = time.perf_counter()-started
                return response
    return Budgeted()


def check_reference_reviews(study):
    study = Path(study)
    tasks = read(study/"natural_tasks.json")["records"]
    expected = {t["ancestor_id"] for t in tasks}
    reviewers = []
    identities = []
    for file in ("reference_reviewer1.json", "reference_reviewer2.json"):
        rows = read(study/file)
        if len(rows) != len(expected) or {r["ancestor_id"] for r in rows} != expected:
            raise ValueError("Incomplete reference audit")
        if any(not r.get("reviewer") or r["reviewer"] in {"reviewer1", "reviewer2"} or r["status"] not in {"pass", "fail"} for r in rows):
            raise ValueError("Reference reviews require actual reviewer identifiers and pass/fail decisions")
        identity = {r["reviewer"] for r in rows}
        if len(identity) != 1:
            raise ValueError("One identified reviewer per audit file")
        identities.append(next(iter(identity)))
        reviewers.append({r["ancestor_id"]: r for r in rows})
    if len(set(identities)) != 2:
        raise ValueError("Two different independent reviewers required")
    roster_path = study/"reviewer_roster.json"
    if roster_path.exists() and identities != [read(roster_path)[k] for k in ("reviewer1", "reviewer2")]:
        raise ValueError("Reference reviewers differ from the user-assigned roster")
    adjudication = {r["ancestor_id"]: r for r in read(study/"reference_adjudication.json")}
    for ancestor in expected:
        a, b = [x[ancestor]["status"] for x in reviewers]
        if a == b == "pass":
            continue
        item = adjudication.get(ancestor, {})
        if item.get("status") != "pass" or not item.get("adjudicator") or item["adjudicator"] in identities or not item.get("notes"):
            raise ValueError(f"Reference requires supervisor adjudication/correction: {ancestor}")
    return True


def natural_prompt(task):
    style = "Use a direct formulation." if task["prompt_id"] == "direct" else "You may use an alternative formulation and auxiliary variables where useful."
    return (task["text"]+"\n"+style+" Return exactly one JSON optimization model with keys problem_name, variables (object keyed by variable name; each has var_type, lower_bound, upper_bound), "
            "constraints (array of name, coeffs, constant, sense), objective_sense, objective_coeffs, objective_constant. "
            "objective_sense must be exactly \"minimize\" or \"maximize\". Each constraint sense must be exactly \"<=\", \">=\", or \"==\". "
            "constant is the additive constant in sum(coeffs*variables)+constant sense 0; do not put the right-hand side there. "
            "For example, x0 + x1 == 1 has coeffs {\"x0\": \"1\", \"x1\": \"1\"}, constant \"-1\", sense \"==\". "
            "Use rational strings for exact numbers and inf/-inf strings for infinite bounds. No prose.")


def _canonical_natural_enums(candidate):
    """Accept common provider spellings before the strict IR validator."""
    objective = str(candidate["objective_sense"]).strip().lower()
    if objective.startswith("min"):
        candidate["objective_sense"] = "minimize"
    elif objective.startswith("max"):
        candidate["objective_sense"] = "maximize"
    variable_types = {
        "i": "integer", "int": "integer", "integer": "integer",
        "b": "binary", "bin": "binary", "binary": "binary",
        "c": "continuous", "cont": "continuous", "continuous": "continuous", "real": "continuous",
    }
    for spec in candidate["variables"].values():
        key = str(spec["var_type"]).strip().lower()
        if key in variable_types:
            spec["var_type"] = variable_types[key]
    constraint_senses = {
        "<=": "<=", "le": "<=", "leq": "<=", "l": "<=",
        ">=": ">=", "ge": ">=", "geq": ">=", "g": ">=",
        "==": "==", "=": "==", "eq": "==", "e": "==",
    }
    for row in candidate["constraints"]:
        key = str(row["sense"]).strip().lower()
        if key in constraint_senses:
            row["sense"] = constraint_senses[key]


def parse_natural_model(raw_text):
    """A parsed JSON object is not yet a supported linear optimization model."""
    from src.benchmark.verified_evaluation import ir_from_dict
    from .exact import validate_input
    def reject_constant(value):
        raise ValueError("Non-finite JSON literal: "+value)
    candidate = json.loads(raw_text, parse_constant=reject_constant)
    required = {"problem_name", "variables", "constraints", "objective_sense", "objective_coeffs", "objective_constant"}
    if not isinstance(candidate, dict) or not required <= set(candidate) or set(candidate)-required-{"metadata"}:
        raise ValueError("Invalid optimization model fields")
    if not isinstance(candidate["variables"], dict) or not candidate["variables"]:
        raise ValueError("Expected a nonempty variable object")
    for name, spec in candidate["variables"].items():
        if (not isinstance(name, str) or not name or not isinstance(spec, dict)
                or not {"var_type", "lower_bound", "upper_bound"} <= set(spec)
                or set(spec)-{"var_type", "lower_bound", "upper_bound", "is_auxiliary"}
                or not isinstance(spec["var_type"], str)
                or spec["lower_bound"] is None or spec["upper_bound"] is None):
            raise ValueError("Invalid variable declaration")
    if not isinstance(candidate["constraints"], list) or any(
            not isinstance(r, dict) or set(r) != {"name", "coeffs", "constant", "sense"}
            or not isinstance(r["coeffs"], dict) or not isinstance(r["name"], str)
            for r in candidate["constraints"]):
        raise ValueError("Invalid linear constraint declaration")
    if (not isinstance(candidate["problem_name"], str) or not isinstance(candidate["objective_coeffs"], dict)
            or not isinstance(candidate.get("metadata", {}), dict)):
        raise ValueError("Invalid model objective or metadata")
    _canonical_natural_enums(candidate)
    ir = ir_from_dict(candidate)
    validate_input(ir)
    return candidate


def collect_natural(study):
    study = Path(study)
    frozen = require_freeze(study)
    if frozen.get("scope") == "controlled":
        raise ValueError("Natural collection requires an all-cohort freeze and independent reference reviews")
    check_reference_reviews(study)
    client = budgeted_client(study, "main", max_tokens=protocol()["llm"].get("generation_max_tokens"))
    tasks = read(study/"natural_tasks.json")["records"]
    for task in tasks:
        target = study/"natural_raw"/(task["record_id"].replace(":", "_")+".json")
        if target.exists():
            continue
        # Record dispatch before calling: an interrupted cell is never
        # resampled as a new model output on resume.
        dispatched = target.with_suffix(".dispatch.json")
        if dispatched.exists():
            write(target, {"record_id": task["record_id"], "status": "provider_interrupted", "candidate_ir": None})
            continue
        write(dispatched, {"record_id": task["record_id"], "prompt": natural_prompt(task)})
        output = {"record_id": task["record_id"], "candidate_ir": None}
        try:
            response = client.call(natural_prompt(task))
            output["response"] = asdict(response)
        except Exception as exc:
            output.update(status="provider_error", error=f"{type(exc).__name__}: {exc}")
            write(target, output)
            continue
        try:
            candidate = parse_natural_model(response.raw_text)
            output.update(status="parsed", candidate_ir=candidate)
        except (ValueError, KeyError, TypeError) as exc:
            output.update(status="parse_error", error=str(exc))
        write(target, output)
    return annotation_packets(study)


def export_collected(study):
    """Fixed preselected comparison IDs, retaining provider/parse failures."""
    study = Path(study)
    frozen = require_freeze(study)
    if frozen.get("scope") == "controlled":
        raise ValueError("Natural export requires an all-cohort freeze")
    tasks = read(study/"natural_tasks.json")["records"]
    natural = []
    for task in tasks:
        raw = read(study/"natural_raw"/(task["record_id"].replace(":", "_")+".json"))
        natural.append({**task, "candidate_ir": raw["candidate_ir"], "collection_status": raw["status"],
                        "gold": {"supplied_map": None, "global_negative": None}})
    selected = read(study/"selections.json")
    controlled = [r for r in read(study/"test.json")["records"] if r["record_id"] in selected["equivamap_controlled"]]
    comparison = controlled+[r for r in natural if r["record_id"] in selected["equivamap_natural"]]
    for name, records in (("natural", natural), ("comparison", comparison)):
        destination = study/(name+".json")
        payload = {"version": "fresh-collected-v2", "records": records,
                   "source_tasks_sha256": file_hash(study/"natural_tasks.json"),
                   "raw_files": {str(p.relative_to(study)): file_hash(p) for p in sorted((study/"natural_raw").glob("*.json"))}}
        if destination.exists() and read(destination) != payload:
            raise ValueError("Collected cohort already locked with different raw outputs")
        write(destination, payload)
    return {"natural": len(natural), "comparison": len(comparison)}


def validate_collected(study, split):
    study = Path(study)
    payload = read(study/(split+".json"))
    if (payload.get("version") != "fresh-collected-v2"
            or payload.get("source_tasks_sha256") != file_hash(study/"natural_tasks.json")):
        raise ValueError("Collected data is not from the current v2 task set")
    for name, expected in payload["raw_files"].items():
        if file_hash(study/name) != expected:
            raise ValueError("A collected raw response changed: "+name)
    tasks = {r["record_id"]: r for r in read(study/"natural_tasks.json")["records"]}
    selection = read(study/"selections.json")
    expected_ids = set(tasks) if split == "natural" else set(selection["equivamap_controlled"]+selection["equivamap_natural"])
    records = payload["records"]
    if len(records) != len(expected_ids) or {r["record_id"] for r in records} != expected_ids:
        raise ValueError("Collected cohort differs from the preselected IDs")
    controlled = {r["record_id"]: r for r in read(study/"test.json")["records"]}
    for record in records:
        record_id = record["record_id"]
        if record_id in tasks:
            raw = read(study/"natural_raw"/(record_id.replace(":", "_")+".json"))
            if (record["candidate_ir"] != raw["candidate_ir"] or record["collection_status"] != raw["status"]
                    or any(record.get(k) != v for k, v in tasks[record_id].items())):
                raise ValueError("Collected model differs from the recorded one-shot output")
        elif record != controlled[record_id]:
            raise ValueError("Comparison controlled input changed")
    return True


def annotation_packets(study):
    study = Path(study)
    tasks = read(study/"natural_tasks.json")["records"]
    rows, packets = [], []
    for task in tasks:
        raw = read(study/"natural_raw"/(task["record_id"].replace(":", "_")+".json"))
        packet = {k: task[k] for k in ("record_id", "ancestor_id", "text", "reference_ir")}
        packet.update(candidate_ir=raw["candidate_ir"], raw_response=(raw.get("response") or {}).get("raw_text"), collection_status=raw["status"])
        packets.append(packet)
        rows.append({"record_id": task["record_id"], "reviewer": None, "feasible_projected": None,
                     "objective_affine": None, "optimal_value": None, "optimizer_set": None,
                     "supplied_mapping": None, "global_negative": None, "notes": "", "status": None})
    write(study/"blind_packets.json", packets)
    for name in ("annotations_reviewer1.json", "annotations_reviewer2.json"):
        if not (study/name).exists():
            from copy import deepcopy
            assigned = deepcopy(rows)
            roster_path = study/"reviewer_roster.json"
            if roster_path.exists():
                identity = read(roster_path)["reviewer1" if "reviewer1" in name else "reviewer2"]
                for item in assigned:
                    item["reviewer"] = identity
            write(study/name, assigned)
    if not (study/"adjudications.json").exists():
        write(study/"adjudications.json", [])
    return {"packets": len(packets), "evaluator_predictions_included": False}


def validate_annotations(study):
    study = Path(study)
    packets = read(study/"blind_packets.json")
    expected = {r["record_id"] for r in packets}
    reviews, identities = [], []
    fields = ("feasible_projected", "objective_affine", "optimal_value", "optimizer_set")
    allowed = {"true", "false", "unknown", "unsupported", "not_applicable", "absent"}
    for name in ("annotations_reviewer1.json", "annotations_reviewer2.json"):
        rows = read(study/name)
        if len(rows) != len(expected) or {r["record_id"] for r in rows} != expected:
            raise ValueError("Missing/duplicate annotation")
        if any(not r.get("reviewer") or r.get("status") != "complete" or any(r.get(f) not in allowed for f in fields) for r in rows):
            raise ValueError("Incomplete independent annotation")
        ids = {r["reviewer"] for r in rows}
        if len(ids) != 1:
            raise ValueError("One reviewer per file")
        identities.append(next(iter(ids)))
        reviews.append({r["record_id"]: r for r in rows})
    if len(set(identities)) != 2:
        raise ValueError("Independent reviewers must differ")
    roster_path = study/"reviewer_roster.json"
    if roster_path.exists() and identities != [read(roster_path)[k] for k in ("reviewer1", "reviewer2")]:
        raise ValueError("Annotation reviewers differ from the user-assigned roster")
    adjudications = read(study/"adjudications.json")
    final = {r["record_id"]: r for r in adjudications}
    if len(final) != len(adjudications) or not set(final) <= expected:
        raise ValueError("Invalid adjudication IDs")
    agreed = []
    for record_id in sorted(expected):
        a, b = [r[record_id] for r in reviews]
        compare = (*fields, "supplied_mapping", "global_negative")
        if all(a.get(f) == b.get(f) for f in compare):
            agreed.append(a)
        else:
            resolved = final.get(record_id, {})
            if resolved.get("adjudicator") in identities or not resolved.get("adjudicator") or not resolved.get("notes") or any(resolved.get(f) not in allowed for f in fields):
                raise ValueError(f"Supervisor adjudication required: {record_id}")
            agreed.append(resolved)
    for row in agreed:
        if (protocol()["version"] in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"} and not row.get("supplied_mapping")
                and row.get("global_negative") is not True
                and any(row[field] in {"true", "false"} for field in ("feasible_projected", "objective_affine"))):
            raise ValueError("Scoped feasible/objective labels need an independently chosen mapping")
        if row["feasible_projected"] == row["objective_affine"] == "true" and not row.get("supplied_mapping"):
            raise ValueError("A positive equivalence annotation needs its independently chosen map")
        if row.get("supplied_mapping"):
            from .oracle import audit
            packet = next(p for p in packets if p["record_id"] == row["record_id"])
            if packet["candidate_ir"] is None:
                raise ValueError("Absent/invalid candidate cannot have a semantic map")
            answer = audit(packet["reference_ir"], packet["candidate_ir"], row["supplied_mapping"])
            for field, actual in answer.get("profile", {}).items():
                if actual in {"true", "false"} and row.get(field) in {"true", "false"} and actual != row[field]:
                    raise ValueError("Annotation semantic profile conflicts with the independent oracle")
            expected = True if row["feasible_projected"] == row["objective_affine"] == "true" else False if "false" in (row["feasible_projected"], row["objective_affine"]) else None
            if expected is not None and answer["label"] is not expected:
                # Independent human labels may cover a wider domain than the
                # bounded oracle. Never let an oracle contradiction pass, and
                # never relabel a genuine oracle UNKNOWN as a checked result.
                human_only = (protocol()["version"] in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}
                              and answer["label"] is None and bool(row.get("notes"))
                              and (bool(row.get("adjudicator")) or all(
                                  review[row["record_id"]].get("notes") for review in reviews)))
                if not human_only:
                    raise ValueError("Annotation mapping conflicts with the independent oracle")
                row.update(label_basis="independent_human_reviews_or_adjudication",
                           oracle_status="unknown", oracle_reason=answer)
        if row.get("global_negative") is True:
            from .oracle import audit_emptiness
            packet = next(p for p in packets if p["record_id"] == row["record_id"])
            if packet["candidate_ir"] is None or audit_emptiness(packet["reference_ir"], packet["candidate_ir"])["label"] is not False:
                raise ValueError("Global negative requires independently checked emptiness mismatch")
    write(study/"natural_gold.json", {"records": agreed,
          "sources": {n: file_hash(study/n) for n in ("blind_packets.json", "annotations_reviewer1.json", "annotations_reviewer2.json", "adjudications.json")}})
    return {"complete": True, "records": len(agreed), "reviewers": identities}


def attach_gold(records, study, *, required=False):
    """Join adjudicated labels without writing them into proposer inputs."""
    from copy import deepcopy
    study = Path(study)
    records = deepcopy(records)
    if not any(r["cohort"] == "natural" for r in records):
        return records
    if not (study/"natural_gold.json").exists():
        if required:
            raise ValueError("Natural analysis requires validated independent annotations")
        return records
    gold = read(study/"natural_gold.json")
    if any(file_hash(study/name) != sha for name, sha in gold["sources"].items()):
        raise ValueError("Annotations changed after validation")
    lookup = {r["record_id"]: r for r in gold["records"]}
    packets = {p["record_id"]: p for p in read(study/"blind_packets.json")}
    for record in records:
        if record["cohort"] != "natural":
            continue
        row = lookup[record["record_id"]]
        packet = packets[record["record_id"]]
        if record["candidate_ir"] != packet["candidate_ir"] or record["reference_ir"] != packet["reference_ir"]:
            raise ValueError("Annotated candidate differs from the evaluated candidate")
        supplied = row.get("supplied_mapping")
        label = (True if row["feasible_projected"] == row["objective_affine"] == "true" else
                 False if "false" in (row["feasible_projected"], row["objective_affine"]) else None) if supplied else None
        record["gold"] = {"scope": "provided_mapping", "supplied_map": label,
                          "discovery_positive": label is True, "global_negative": row.get("global_negative"),
                          "profile": {k: row[k] for k in ("feasible_projected", "objective_affine", "optimal_value", "optimizer_set")}}
        if supplied:
            record["supplied_mapping"] = supplied
    return records
