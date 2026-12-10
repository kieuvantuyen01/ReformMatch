"""Check a review batch once, then reuse decisions for the same reference files."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.experiment.fresh.oracle import audit_emptiness
from tools import fresh_v5_confirmation as v5, fresh_v6_data as data

PACKET_DIR = "consolidated_review"
RETURN_NAMES = (*(f"followup_{key}.json" for key in data.REVIEWERS), "supervisor_scope.json")
# Digests of the three delegated scope rulings recorded before agent intake.
ARCHIVED_SCOPE_DIGESTS = {
    "bench4opt:78d044b3d36745baef0a": "bcace86549c91ac2b166e3b979ed725cf6a301f62c28ffb7d813578cc866fb49",
    "bench4opt:5b5a29f51bdc47aa28d8": "e399862b8d8efc35aafa56ca23de90deb94f0d73d7f2c4298843b8a91dfc661a",
    "bench4opt:0cab3ece5ad74572f274": "ab97331a56d8ab98aca8f087e80123820e95536f543f1e895fab91ffae015354",
}


def indexed(rows, permitted=None):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of review rows")
    result = {}
    for row in rows:
        key = row["ancestor_id"]
        if key in result or (permitted is not None and key not in permitted):
            raise ValueError("Duplicate or unlisted reference: " + key)
        result[key] = row
    return result


def reviews(rows, reviewer, permitted):
    result = indexed(rows, permitted)
    for key, row in result.items():
        if (row["reviewer"] != reviewer or row["status"] not in (None, "pass", "fail")
                or not isinstance(row["notes"], str)):
            raise ValueError("Invalid reviewer, status or notes: " + key)
        if row["status"] == "fail" and not row["notes"].strip():
            raise ValueError("A rejection requires a reason: " + key)
    return result


def zero_optimum(ir, evidence):
    if set(evidence["all_zero_point"]) != set(ir["variables"]) or any(evidence["all_zero_point"].values()):
        return False
    if any(Fraction(str(v["lower_bound"])) > 0 for v in ir["variables"].values()
           if v["lower_bound"] != "-inf"):
        return False
    if any(Fraction(str(v["upper_bound"])) < 0 for v in ir["variables"].values()
           if v["upper_bound"] != "inf"):
        return False
    comparisons = {"<=": lambda x: x <= 0, ">=": lambda x: x >= 0, "==": lambda x: x == 0}
    return (ir["objective_sense"] == "minimize" and Fraction(str(ir["objective_constant"])) == 0
            and Fraction(str(evidence["all_zero_objective"])) == 0
            and all(Fraction(str(a)) >= 0 and str(ir["variables"][n]["lower_bound"]) != "-inf"
                    and Fraction(str(ir["variables"][n]["lower_bound"])) >= 0
                    for n, a in ir["objective_coeffs"].items())
            and all(comparisons[r["sense"]](Fraction(str(r["constant"]))) for r in ir["constraints"]))


def packet_inputs(study, stage, previous, source):
    files = {"original": study / "reference_packets.json", "selection": study / "selection.json",
             "reserves": study / "reference_reserves.json", "pricing": study / "pricing.json",
             "intake": stage / "reference_intake.json", "expanded": stage / "expanded_reference_preview.json",
             "probe": stage / "expanded_pool_probe.json", "receipt": previous / "source_receipt.json",
             "source_receipt": source / "source.json", "index": source / "test.jsonl",
             "initial_review_evidence": study / "reference_review_20261129/evidence.json"}
    for key in data.REVIEWERS:
        files[f"received_{key}"] = stage / f"received_reference_{key}.json"
    batch = stage / PACKET_DIR
    for name in ("README.md", "selection_preview.json", "technical_exclusions.json", "v6_review_one_round.zip",
                 *RETURN_NAMES[:2]):
        files[name] = batch / name
    files.update({p.name: p for p in sorted((batch / "cases").glob("*.md"))})
    return files


def check_case(path, packet, indexed_row, source):
    # Check the actual text, parameters and LP included in the students' ZIP.
    content = path.read_text()
    problem, _, rest = content.partition("\n## Đề bài\n\n")[2].partition("\n## Dữ liệu\n\n")
    parameters, _, tail = rest.partition("\n## LP công bố\n\n")
    lp = tail.partition("```text\n")[2].split("\n```", 1)[0]
    if (packet["ancestor_id"] not in content or problem.rstrip() != indexed_row["problem"].rstrip()
            or json.loads(parameters.partition("```json\n")[2].split("\n```", 1)[0])
            != v5.read(source / packet["source"]["parameter_path"])
            or lp.rstrip() != (source / packet["source"]["reference_lp_path"]).read_text().rstrip()):
        raise ValueError("Case text differs from the pinned reference: " + path.name)


def screen(study, stage, previous, source):
    files = packet_inputs(study, stage, previous, source)
    hashes = {name: v5.sha(path) for name, path in files.items()}
    seal_path = stage / PACKET_DIR / "review_batch.json"
    if seal_path.exists() and v5.read(seal_path)["input_sha256"] != hashes:
        raise ValueError("Review packet changed after screening")
    original = indexed(v5.read(files["original"]))
    intake, preview, probe = (v5.read(files[k]) for k in ("intake", "selection_preview.json", "probe"))
    receipt = v5.read(files["receipt"])
    if (hashes["receipt"] != hashes["source_receipt"] or hashes["index"] != receipt["files"]["test.jsonl"]
            or preview["source_revision"] != probe["source_revision"] or probe["source_revision"] != receipt["revision"]
            or preview["unchanged_packet_sha256"] != hashes["original"] or intake["original_packets_sha256"] != hashes["original"]):
        raise ValueError("Source revision or original reviewed packet differs")
    retained, removed = intake["retained"], indexed(intake["removed"], original)
    if len(retained) != len(set(retained)) or set(retained) != original.keys() - removed.keys():
        raise ValueError("Intake must account for each original reference once")
    scopes = indexed(intake["conditional_reference_scopes"], retained)
    old_review_evidence = v5.read(files["initial_review_evidence"])["reviewers"]
    followup = preview["required_human_followup"]
    for key, reviewer in data.REVIEWERS.items():
        old = reviews(v5.read(files[f"received_{key}"]), reviewer, original)
        if set(old) != original.keys() or next(r["sha256"] for r in old_review_evidence if r["name"] == reviewer) != hashes[f"received_{key}"]:
            raise ValueError("Original received review differs: " + reviewer)
        if set(followup.get(key, ())) != {a for a in retained if old[a]["status"] is None}:
            raise ValueError("The follow-up must request only missing decisions on retained cases")
    reserves = v5.read(files["reserves"])
    expanded = indexed(v5.read(files["expanded"]))
    pool = indexed(sum(reserves.values(), []) + list(expanded.values()))
    excluded = indexed(v5.read(files["technical_exclusions.json"]), pool)
    if sorted(e["source_id"] for e in excluded.values()) != preview["excluded_before_sampling"]:
        raise ValueError("Preview and technical exclusions differ")
    eligible_expanded = [p["identity"] for p in probe["candidates"] if p["reference_nonempty"] is True]
    if eligible_expanded != [p["source"]["source_group"] for p in expanded.values()]:
        raise ValueError("Expanded queue differs from pinned selection order")
    ordered = [p["ancestor_id"] for p in reserves["5–16"][:7] + reserves["17–64"] + list(expanded.values())
               if p["ancestor_id"] not in excluded]
    if ordered != list(indexed(preview["candidates"])) or set(ordered) & original.keys():
        raise ValueError("Follow-up order differs from the original reserve order")
    prior = set(v5.read(files["selection"])["prior_source_groups"])
    index = {r["id"]: r for r in map(json.loads, files["index"].read_text().splitlines())}
    covered = {k: pool[k] for k in [*ordered, *excluded]} | {k: original[k] for k in retained}
    case_hashes = {}
    with ZipFile(files["v6_review_one_round.zip"]) as archive:
        if archive.testzip() is not None or len(set(archive.namelist())) != len(archive.namelist()):
            raise ValueError("Invalid review ZIP")
        for name in ("README.md", *RETURN_NAMES[:2]):
            if archive.read(name) != files[name].read_bytes():
                raise ValueError("Review ZIP and template differ: " + name)
        for key, packet in covered.items():
            src = packet["source"]
            identity = src["source_group"]
            row = index[src["source_id"]]
            imported = data.load_reference(row, identity, src["source_member_ids"], source, receipt)
            if (identity in prior or identity[:20] in prior or any(packet[k] != v for k, v in imported.items())
                    or len(packet["reference_ir"]["constraints"]) > 512):
                raise ValueError("Pinned reference mismatch: " + key)
            if key in excluded:
                if (excluded[key]["lp_sha256"] != src["reference_lp_sha256"]
                        or excluded[key]["source_id"] != src["source_id"]
                        or not zero_optimum(packet["reference_ir"], excluded[key])):
                    raise ValueError("Exclusion witness does not replay: " + key)
                continue
            if not audit_emptiness(packet["reference_ir"], packet["reference_ir"])["reference_nonempty"] is True:
                raise ValueError("Reference feasibility could not be established: " + key)
            if key in ordered or any(key in ids for ids in followup.values()):
                name = f"bench4opt_{int(src['source_id'].split('_')[-1]):03d}.md"
                check_case(files[name], packet, row, source)
                if archive.read("cases/" + name) != files[name].read_bytes():
                    raise ValueError("Review ZIP and reference document differ: " + name)
            case_hashes[key] = {k: src[k] for k in ("reference_lp_sha256", "parameter_sha256")}
    for row in preview["candidates"]:
        packet = pool[row["ancestor_id"]]
        size = len(packet["reference_ir"]["variables"])
        bucket = "65–128" if size > 64 else data.reference_bucket(size)
        if (size != row["num_vars"] or bucket != row["bucket"] or packet["source"]["source_id"] != row["source_id"]
                or packet["source"]["reference_lp_sha256"] != row["lp_sha256"]):
            raise ValueError("Follow-up case metadata differs: " + row["ancestor_id"])
    for key, reviewer in data.REVIEWERS.items():
        required = set(ordered) | set(followup.get(key, ()))
        template = reviews(v5.read(files[f"followup_{key}.json"]), reviewer, required)
        if set(template) != required or any(r["status"] is not None for r in template.values()):
            raise ValueError("Follow-up template differs from the review queue: " + reviewer)
    seal = {"version": "reformmatch-v6-reference-review", "input_sha256": hashes, "case_sha256": case_hashes,
            "retained": retained, "ordered_candidates": preview["candidates"], "excluded": list(excluded.values()),
            "followup": followup, "scopes": list(scopes.values())}
    if seal_path.exists() and v5.read(seal_path) != seal:
        raise ValueError("Sealed review batch differs")
    v5.write(seal_path, seal)
    supervisor = stage / PACKET_DIR / "supervisor_scope_template.json"
    if not supervisor.exists():
        v5.write(supervisor, [dict(s, adjudicator=None, status=None, notes="") for s in scopes.values()])
    return {"retained": len(retained), "new_for_review": len(ordered), "excluded_before_review": len(excluded),
            "supervisor_scope_rows": len(scopes), "seal": str(seal_path)}


def review_decision(first, second, approval, scope):
    if approval and approval["status"] == "fail":
        return "rejected"
    if None in (first, second):
        return "review_pending"
    if first == second == "fail" and not scope:
        return "rejected"
    if scope or first != second or first == "fail":
        return "accepted" if approval and approval["status"] == "pass" else "supervisor_pending"
    return "accepted"


def choose(ordered, buckets, decisions, quota):
    """Never fill a slot from a later reserve while an earlier eligible case is unresolved."""
    confirmed, waiting, used = Counter(), Counter(), []
    for key in ordered:
        bucket = buckets[key]
        if confirmed[bucket] == quota or decisions[key] == "rejected":
            continue
        if decisions[key] == "accepted" and not waiting[bucket]:
            confirmed[bucket] += 1
            used.append(key)
        else:
            waiting[bucket] += 1
    return confirmed, used


def read_returns(directory):
    content = {name: (directory / name).read_bytes() for name in RETURN_NAMES if (directory / name).is_file()}
    return ({name: json.loads(raw) for name, raw in content.items()},
            {name: hashlib.sha256(raw).hexdigest() for name, raw in content.items()})


def intake(study, stage, previous, source, returns, large_max, target=None, *, agent_reviews=False):
    files = packet_inputs(study, stage, previous, source)
    seal_path = stage / PACKET_DIR / "review_batch.json"
    seal_hash = v5.sha(seal_path)
    seal = v5.read(seal_path)
    if seal["input_sha256"] != {k: v5.sha(v) for k, v in files.items()}:
        raise ValueError("Sealed review batch inputs changed; verify the original package")
    returned, return_hashes = read_returns(returns)
    historical = {}
    roster = data.AGENT_REVIEWERS if agent_reviews else data.REVIEWERS
    if agent_reviews:
        human_path = stage / PACKET_DIR / "returned"
        if returns.resolve() == human_path.resolve():
            raise ValueError("Keep agent returns separate from archived reviewer files")
        historical, human_hashes = read_returns(human_path)
        return_hashes.update({"returned/" + name: digest for name, digest in human_hashes.items()})
        for records in returned.values():
            for row in records:
                if (row.get("review_batch_sha256") != seal_hash or row.get("status") not in (None, "pass", "fail")
                        or not isinstance(row.get("notes"), str) or not row["notes"].strip()):
                    raise ValueError("Agent review needs evidence and the current review batch hash")
    new_ids = [r["ancestor_id"] for r in seal["ordered_candidates"] if r["num_vars"] <= large_max]
    all_new = {r["ancestor_id"] for r in seal["ordered_candidates"]}
    old_ids = seal["retained"]
    ordered = old_ids + new_ids
    scopes = indexed(seal["scopes"], old_ids)
    adjudications = indexed(returned.get(RETURN_NAMES[-1], []), set(old_ids) | all_new)
    new_judgments = {key: row for key, row in adjudications.items() if row.get("status") is not None}
    if agent_reviews:
        archived = indexed(historical.get(RETURN_NAMES[-1], []), scopes)
        if any(v5.digest(row) != ARCHIVED_SCOPE_DIGESTS.get(key) for key, row in archived.items()):
            raise ValueError("Archived scope adjudication differs from the recorded ruling")
        if archived.keys() & adjudications.keys():
            raise ValueError("An agent cannot replace a recorded scope adjudication")
        if any(r.get("adjudicator") != data.AGENT_JUDGE for r in adjudications.values()):
            raise ValueError("Agent adjudication requires the designated agent identity")
        adjudications.update(archived)
    for key, row in adjudications.items():
        if row["status"] is None:
            continue
        name, notes = row["adjudicator"], row["notes"]
        if (row["status"] not in ("pass", "fail") or not isinstance(name, str) or not name.strip()
                or name.strip() in (*data.REVIEWERS.values(), *data.REVIEWERS)
                or not isinstance(notes, str) or not notes.strip() or (key in scopes and row.get("scope") != scopes[key]["scope"])):
            raise ValueError("Invalid or incomplete supervisor decision: " + key)
    original = indexed(v5.read(files["original"]))
    pool = indexed(sum(v5.read(files["reserves"]).values(), []) + v5.read(files["expanded"]))
    all_packets = original | pool
    candidates = {key: all_packets[key] for key in ordered}
    buckets = {key: data.reference_bucket(len(p["reference_ir"]["variables"]), large_max) for key, p in candidates.items()}
    rows = {}
    for key, reviewer in roster.items():
        permitted = all_new | set(seal["followup"].get(key, ()))
        name = f"followup_{key}.json"
        followup = reviews(returned.get(name, []), reviewer, permitted)
        human = reviews(historical.get(name, []), data.REVIEWERS[key], permitted)
        signed = {k: r for k, r in human.items() if r["status"] is not None}
        if signed.keys() & followup.keys():
            raise ValueError("Agent decision overlaps a completed human vote: " + name)
        rows[key] = indexed(v5.read(files[f"received_{key}"])) | signed | followup
    if agent_reviews:
        reviewer_runs = [set(r["run_id"] for r in sheet.values() if r.get("run_id")) for sheet in rows.values()]
        judge_runs = {r["run_id"] for r in new_judgments.values() if r.get("run_id")}
        if reviewer_runs[0] & reviewer_runs[1] or judge_runs & set.union(*reviewer_runs):
            raise ValueError("Agent roles must run in separate sessions")
    statuses = {key: [sheet.get(key, {}).get("status") for sheet in rows.values()] for key in ordered}
    vote_hashes = {}
    if agent_reviews:
        for key in set(old_ids) | all_new:
            votes = [sheet.get(key, {}) for sheet in rows.values()]
            if {r.get("status") for r in votes} == {"pass", "fail"}:
                vote_hashes[key] = v5.digest(votes)
        for key, row in new_judgments.items():
            if key not in vote_hashes or row.get("review_votes_sha256") != vote_hashes[key]:
                raise ValueError("Agent adjudication requires two disputed current votes: " + key)
    decisions = {key: review_decision(*statuses[key], adjudications.get(key), key in scopes) for key in ordered}
    counts, selected = choose(ordered, buckets, decisions, data.SIZE)
    quota = {bucket: data.SIZE for bucket in ("5–16", f"17–{large_max}")}
    ready = counts == quota
    report = {"large_max_variables": large_max, "ready_to_assemble": ready, "quota": quota,
              "confirmed_in_order": {b: counts[b] for b in quota},
              "accepted_so_far": {b: sum(buckets[k] == b and decisions[k] == "accepted" for k in ordered) for b in quota},
              "maximum_if_all_pending_pass": {b: sum(buckets[k] == b and decisions[k] != "rejected" for k in ordered) for b in quota},
              "files_received": list(return_hashes), "selected": selected,
              "decisions": [{"source_id": candidates[k]["source"]["source_id"], "ancestor_id": k, "bucket": buckets[k],
                             "status": decisions[k], "missing_reviewers": [name for name, status in zip(roster.values(), statuses[k]) if status is None]}
                            for k in ordered]}
    if agent_reviews:
        report["review_mode"] = data.AGENT_MODE
        for row in report["decisions"]:
            key = row["ancestor_id"]
            row["reviewers"] = [sheet[key]["reviewer"] for sheet in rows.values() if sheet.get(key, {}).get("status")]
            if key in vote_hashes and key not in adjudications:
                row["review_votes_sha256"] = vote_hashes[key]
    if target is None:
        return report
    if not ready:
        raise ValueError("Insufficient resolved reviews in fixed order: " + str(report["confirmed_in_order"]))
    prior_selection = v5.read(files["selection"])
    ledger = [dict(row, bucket=f"17–{large_max}") if row["bucket"] == "17–64" else row
              for row in prior_selection["reference_eligibility"]]
    ledger.extend(dict(ancestor_id=row["ancestor_id"], bucket=f"17–{large_max}", reference_nonempty=True)
                  for row in seal["ordered_candidates"] if 64 < row["num_vars"] <= large_max)
    refs = []
    for key in selected:
        packet = candidates[key]
        text = packet["text"]
        if key in scopes:
            text += "\n\nModeling convention for this instance:\n" + scopes[key]["scope"]
        refs.append(dict(packet, bucket=buckets[key], text=text))
    approved_sheets = {f"reference_{key}.json": [sheet[k] for k in selected] for key, sheet in rows.items()}
    approved_sheets["reference_adjudication.json"] = [adjudications[k] for k in selected
                                                       if k in adjudications and adjudications[k]["status"] == "pass"]
    provenance = {**report, "review_batch_sha256": seal_hash, "original_sha256": seal["input_sha256"]["original"],
                  "approved_reference_digest": v5.digest(refs),
                  "approved_review_digests": {name: v5.digest(sheet) for name, sheet in approved_sheets.items()},
                  "returns_sha256": return_hashes, "reference_scope_notes": [scopes[k] for k in selected if k in scopes],
                  "removed_from_original": v5.read(files["intake"])["removed"], "technical_exclusions": seal["excluded"]}
    if (target / "reference_review_intake.json").is_file() and v5.read(target / "reference_review_intake.json") == provenance:
        data.validate_references(target)
        return {**report, "assembled_study": str(target)}
    if target.exists():
        raise ValueError("A different study already occupies the target directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as workspace:
        draft = Path(workspace) / "study"
        if agent_reviews:
            prior_selection["review_mode"] = data.AGENT_MODE
        v5.write(draft / "selection.json", dict(prior_selection, large_max_variables=large_max, reference_eligibility=ledger))
        v5.write(draft / "reference_packets.json", refs)
        v5.write(draft / "natural_tasks.json", {"version": "reformmatch-v6-tasks", "records": data.tasks_for(refs)})
        v5.write(draft / "reviewer_roster.json", roster)
        for name, sheet in approved_sheets.items():
            v5.write(draft / name, sheet)
        v5.write(draft / "reference_review_intake.json", provenance)
        copyfile(files["pricing"], draft / "pricing.json")
        data.validate_references(draft)
        draft.rename(target)
    return {**report, "assembled_study": str(target)}


LABEL_FIELDS = ("feasible_projected", "objective_affine", "optimal_value", "optimizer_set")
LABEL_VOTE_FIELDS = (*LABEL_FIELDS, "supplied_mapping", "global_negative")


def check_agent_labels(study):
    path = study / "blind_packets.json"
    batch_hash = v5.sha(path)
    packets = {r["record_id"]: r for r in v5.read(path)}
    run_ids = set()
    files = {f"annotations_{role}.json": ("reviewer", reviewer) for role, reviewer in data.AGENT_REVIEWERS.items()}
    files["adjudications.json"] = ("adjudicator", data.AGENT_JUDGE)
    sheets = []
    for name, (field, actor) in files.items():
        rows = v5.read(study / name)
        indexed_rows = {row["record_id"]: row for row in rows}
        if len(indexed_rows) != len(rows) or (field == "reviewer" and indexed_rows.keys() != packets.keys()):
            raise ValueError("Incomplete or duplicate annotation rows: " + name)
        sheets.append(indexed_rows)
        current_runs = {row["run_id"] for row in rows if row.get("run_id")}
        if run_ids & current_runs:
            raise ValueError("Agent roles must run in separate sessions")
        run_ids.update(current_runs)
        for row in rows:
            key = row["record_id"]
            if (key not in packets or row.get(field) != actor or row.get("blind_packets_sha256") != batch_hash
                    or not isinstance(row.get("notes"), str) or not row["notes"].strip()):
                raise ValueError("Agent annotation needs its identity, evidence and current packet hash: " + key)
            mapping, global_negative = row.get("supplied_mapping"), row.get("global_negative")
            if packets[key]["candidate_ir"] is None:
                if any(row.get(f) != "absent" for f in LABEL_FIELDS) or mapping is not None or global_negative is not None:
                    raise ValueError("Missing model requires absent labels: " + key)
            elif (not mapping and global_negative is not True
                  and any(row.get(f) in ("true", "false") for f in LABEL_FIELDS)):
                raise ValueError("A definite semantic label requires a mapping or a global witness: " + key)
    for key, ruling in sheets[-1].items():
        votes = [sheet[key] for sheet in sheets[:2]]
        if (any(vote.get("status") != "complete" for vote in votes)
                or all(votes[0].get(f) == votes[1].get(f) for f in LABEL_VOTE_FIELDS)
                or ruling.get("review_votes_sha256") != v5.digest(votes)):
            raise ValueError("Agent label ruling requires two disputed current votes: " + key)
