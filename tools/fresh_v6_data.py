"""Disjoint, outcome-blind Bench4Opt selection for the ICISN revision."""
from collections import defaultdict
import json

from src.benchmark.equivaformulation import lp_to_canonical_ir
from src.benchmark.verified_evaluation import ir_to_dict
from src.experiment.fresh import collection, independent
from src.experiment.fresh.oracle import audit_emptiness
from tools import fresh_v5_confirmation as v5

SEED = 20261125
SIZE = 12
REVIEWERS = {"reviewer1": "Sơn", "reviewer2": "Hoàng"}
AGENT_REVIEWERS = {"reviewer1": "equiceval-review-a", "reviewer2": "equiceval-review-b"}
AGENT_JUDGE = "equiceval-adjudicator"
AGENT_MODE = "agents_with_archived_references"


def reference_bucket(variables, large_max=64):
    if large_max not in (64, 128):
        raise ValueError("Unsupported upper bound for the large stratum")
    if 5 <= variables <= 16:
        return "5–16"
    if 17 <= variables <= large_max:
        return f"17–{large_max}"
    raise ValueError("Reference is outside the selected size strata")


def tasks_for(references):
    return [dict(record, record_id=f"{record['ancestor_id']}:{prompt}", prompt_id=prompt,
                 family="Bench4Opt", cohort="natural", reference_audit="pending_two_reviewers")
            for record in references for prompt in ("direct", "alternative")]


def load_reference(row, identity, members, source, receipt):
    lp, parameters = (independent.source_path(row[k]) for k in ("reference_lp_path", "data_path"))
    for name in (lp, parameters):
        if v5.sha(source / name) != receipt["files"][name]:
            raise ValueError("Bench4Opt file changed: " + name)
    independent.require_linear_lp(source / lp)
    model = independent.normalize_model(ir_to_dict(lp_to_canonical_ir(source / lp)))
    if independent.model_identity(model) != identity:
        raise ValueError("Bench4Opt identity changed: " + row["id"])
    provenance = dict(dataset=receipt["dataset"], revision=receipt["revision"], license=receipt["license"],
                      source_id=row["id"], source_group=identity, source_member_ids=members,
                      reference_lp_path=lp, reference_lp_sha256=receipt["files"][lp],
                      parameter_path=parameters, parameter_sha256=receipt["files"][parameters])
    text = row["problem"] + "\n\nParameter data (JSON):\n" + json.dumps(v5.read(source / parameters), sort_keys=True)
    return dict(ancestor_id="bench4opt:" + identity[:20], split="test", source=provenance,
                text=text, reference_ir=model)


def prepare(previous, source, study):
    if study.exists() and any(study.iterdir()):
        raise ValueError("V6 preparation requires an empty study directory")
    earlier = v5.read(previous / "preparation.json")
    historical = {identity for values in earlier["source_groups"].values() for identity in values}
    revision = v5.read(previous / "reference_revision.json")
    for row in revision["replacements"]:
        historical.update(row[key]["source_group"] for key in ("removed_source", "replacement_source"))
    historical.update(row["ancestor_id"].split(":")[-1] for row in revision["reserve_rejections"])
    receipt = v5.read(previous / "source_receipt.json")
    if receipt != v5.read(source / "source.json") or v5.sha(source / "test.jsonl") != receipt["files"]["test.jsonl"]:
        raise ValueError("Bench4Opt revision or index differs from v5")
    index = {row["id"]: row for row in map(json.loads, (source / "test.jsonl").read_text().splitlines())}
    groups = defaultdict(list)
    for row in v5.read(previous / "source_inventory.json"):
        if row["status"] == "eligible" and row["identity"] not in historical and row["identity"][:20] not in historical:
            groups[row["identity"]].append(row)
    by_size = {"5–16": [], "17–64": []}
    ledger, references = [], []
    for identity, rows in sorted(groups.items(), key=lambda item: (v5.digest([SEED, item[0]]), item[0])):
        n = rows[0]["variables"]
        if n < 5:
            continue
        bucket = reference_bucket(n)
        members = sorted((x["source_id"] for x in rows), key=lambda k: (bool(index[k].get("wp_type")), k))
        packet = load_reference(index[members[0]], identity, members, source, receipt)
        ir = packet["reference_ir"]
        nonempty = audit_emptiness(ir, ir)["reference_nonempty"]
        ledger.append({"ancestor_id": packet["ancestor_id"], "bucket": bucket, "reference_nonempty": nonempty})
        if nonempty is True:
            by_size[bucket].append(dict(packet, bucket=bucket))
    if any(len(pool) < SIZE for pool in by_size.values()):
        raise ValueError("Fewer than 12 nonempty references in a size stratum")
    for bucket in by_size:
        references.extend(by_size[bucket][:SIZE])
    tasks = tasks_for(references)
    v5.write(study / "selection.json", {"seed": SEED, "prior_source_groups": sorted(historical),
                                       "reference_eligibility": ledger, "requested_per_stratum": SIZE})
    v5.write(study / "reference_packets.json", references)
    v5.write(study / "reference_reserves.json", {k: rows[SIZE:] for k, rows in by_size.items()})
    v5.write(study / "natural_tasks.json", {"version": "reformmatch-v6-tasks", "records": tasks})
    v5.write(study / "reviewer_roster.json", REVIEWERS)
    for key, reviewer in REVIEWERS.items():
        rows = [dict(ancestor_id=p["ancestor_id"], reviewer=reviewer, status=None, notes="") for p in references]
        v5.write(study / f"reference_{key}.json", rows)
    v5.write(study / "reference_adjudication.json", [])
    return {"references": len(references), "outputs_planned": len(tasks),
            "nonempty_candidates": {k: len(v) for k, v in by_size.items()}}


def validate_references(study):
    refs = v5.read(study / "reference_packets.json")
    tasks = v5.read(study / "natural_tasks.json")["records"]
    if len(refs) != 24 or len({p["ancestor_id"] for p in refs}) != 24 or len(tasks) != 48:
        raise ValueError("Unexpected number of references or tasks")
    pairs = {(t["ancestor_id"], t["prompt_id"]): t for t in tasks}
    selection = v5.read(study / "selection.json")
    agent_mode = selection.get("review_mode") == AGENT_MODE
    if agent_mode:
        if v5.read(study / "reviewer_roster.json") != AGENT_REVIEWERS:
            raise ValueError("Agent annotation roster differs from the selected protocol")
    else:
        collection.check_reference_reviews(study)
    large_max = selection.get("large_max_variables", 64)
    intake_path = study / "reference_review_intake.json"
    if intake_path.exists() or large_max == 128 or agent_mode:
        intake = v5.read(intake_path)
        review_names = {f"reference_{k}.json" for k in REVIEWERS} | {"reference_adjudication.json"}
        if (intake.get("review_mode") != selection.get("review_mode")
                or intake["large_max_variables"] != large_max or intake["approved_reference_digest"] != v5.digest(refs)
                or intake["approved_review_digests"] != {name: v5.digest(v5.read(study / name)) for name in review_names}):
            raise ValueError("Assembled references or reviews differ from the approved intake")
        if agent_mode:
            # Validate the signed rows, including human votes retained in each role.
            from tools.fresh_v6_reference_review import indexed, review_decision, reviews
            ids = {p["ancestor_id"] for p in refs}
            votes = []
            for role, agent in AGENT_REVIEWERS.items():
                sheet = v5.read(study / f"reference_{role}.json")
                keyed = indexed(sheet, ids)
                if keyed.keys() != ids:
                    raise ValueError("Incomplete mixed reference sheet")
                for actor in (agent, REVIEWERS[role]):
                    reviews([r for r in sheet if r["reviewer"] == actor], actor, ids)
                if any(r["reviewer"] not in (agent, REVIEWERS[role]) or r["status"] is None for r in sheet):
                    raise ValueError("Unexpected or pending reference vote")
                votes.append(keyed)
            scopes = indexed(intake["reference_scope_notes"], ids)
            judges = indexed(v5.read(study / "reference_adjudication.json"), ids)
            for key in ids:
                if review_decision(*(sheet[key]["status"] for sheet in votes), judges.get(key), key in scopes) != "accepted":
                    raise ValueError("Selected reference has no final acceptance: " + key)
    allowed = {x["ancestor_id"]: x["bucket"] for x in selection["reference_eligibility"]
               if x["reference_nonempty"] is True}
    prior = selection["prior_source_groups"]
    for p in refs:
        key = p["ancestor_id"]
        source_group = p["source"]["source_group"]
        if (key != "bench4opt:" + source_group[:20] or source_group in prior or source_group[:20] in prior
                or allowed.get(key) != p["bucket"] or p["bucket"] != reference_bucket(len(p["reference_ir"]["variables"]), large_max)
                or len(p["reference_ir"]["constraints"]) > 512):
            raise ValueError("Reference fails frozen source selection: " + key)
        for prompt in ("direct", "alternative"):
            t = pairs.get((key, prompt), {})
            if any(t.get(k) != p[k] for k in ("reference_ir", "text", "source", "bucket")):
                raise ValueError("Reference review packet differs from its generation task: " + key)
    if any(sum(p["bucket"] == b for p in refs) != SIZE for b in ("5–16", f"17–{large_max}")):
        raise ValueError("Reference quotas differ")


def replace_reference(study, ancestor):
    if (study / "freeze.json").exists() or (study / "natural_raw").exists():
        raise ValueError("Reference replacements require the pre-freeze stage")
    if (study / "reference_review_intake.json").exists():
        raise ValueError("Use the returned review sheets to assemble a new study revision")
    refs = v5.read(study / "reference_packets.json")
    removed = next((p for p in refs if p["ancestor_id"] == ancestor), None)
    if removed is None:
        raise ValueError("Reference is absent: " + ancestor)
    approvals = v5.read(study / "reference_adjudication.json")
    approval = next((r for r in approvals if r.get("ancestor_id") == ancestor and r.get("status") == "fail"), None)
    if not approval or not approval.get("notes") or approval.get("adjudicator") in {None, "", *REVIEWERS.values()}:
        raise ValueError("A supervisor's recorded rejection is required")
    reserves = v5.read(study / "reference_reserves.json")
    if not reserves[removed["bucket"]]:
        raise ValueError("No independently feasible reserve remains in this stratum")
    replacement = reserves[removed["bucket"]].pop(0)
    tasks = v5.read(study / "natural_tasks.json")
    for i, task in enumerate(tasks["records"]):
        if task["ancestor_id"] == ancestor:
            prompt = task["prompt_id"]
            tasks["records"][i] = dict(replacement, record_id=f"{replacement['ancestor_id']}:{prompt}",
                                        prompt_id=prompt, family="Bench4Opt", cohort="natural",
                                        reference_audit="pending_two_reviewers")
    replacements = study / "reference_replacements.json"
    history = v5.read(replacements) if replacements.exists() else []
    history.append({"removed": removed["source"], "replacement": replacement["source"], "reason": approval})
    v5.write(replacements, history)
    v5.write(study / "reference_packets.json", [replacement if r["ancestor_id"] == ancestor else r for r in refs])
    v5.write(study / "natural_tasks.json", tasks)
    v5.write(study / "reference_reserves.json", reserves)
    v5.write(study / "reference_adjudication.json", [r for r in approvals if r["ancestor_id"] != ancestor])
    for key, reviewer in REVIEWERS.items():
        path = study / f"reference_{key}.json"
        rows = v5.read(path)
        v5.write(path, [dict(ancestor_id=replacement["ancestor_id"], reviewer=reviewer, status=None, notes="")
                        if row["ancestor_id"] == ancestor else row for row in rows])
    return history[-1]
