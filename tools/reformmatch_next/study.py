"""Prepare the independently sampled ReformMatch v7 study."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.experiment.fresh import collection
from tools import fresh_v6 as previous, fresh_v6_data as previous_data, fresh_v6_reference_review as reviews
from . import data

v5 = previous.v5
ROOT = previous.ROOT
PREVIOUS = ROOT / "output/fresh_equiceval_v6_agents"
DEFAULT_STUDY = ROOT / "output/fresh_equiceval_v7"
BUDGET = {"total": 20, "pilot": 2, "main": 17, "reserve": 1}
CONTROL_METHODS = ("reformmatch_v5", "sover_shared_v7", "equivamap_shared_v7")


def settings(study):
    config = previous.runner.settings(PREVIOUS)
    config["budget_usd"] = BUDGET.copy()
    return config


def prepare_controlled(study, split, jobs):
    output = study / split / "controlled.json"
    if output.exists():
        return v5.read(output)["summary"]
    results = []
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for result in workers.map(data.check_controlled, data.controlled(split)):
            results.append(result)
    accepted = [r for r in results if "gold" in r]
    blocked = [r for r in results if "gold" not in r]
    v5.write(output.with_name("oracle_rejections.json"), blocked)
    if blocked:
        raise ValueError(f"Independent oracle rejected or did not resolve {len(blocked)} {split} rows")
    size = data.DEVELOPMENT_SIZE if split == "development" else data.TEST_SIZE
    unique = {r["ancestor_id"] for r in accepted}
    counts = Counter(r["family"] for r in accepted if r["gold"]["discovery_positive"])
    if len(accepted) != len(unique) * 2 or counts != dict.fromkeys(data.FAMILIES, size):
        raise ValueError("Controlled cohort differs from the balanced design")
    summary = {"split": split, "total": len(accepted), "bases": len(unique), "families": dict(counts),
               "positive_transformations": dict(Counter(r["relation"] for r in accepted if r["gold"]["discovery_positive"]))}
    payload = {"version": "reformmatch-v7-controlled", "seed": data.SEED, "summary": summary, "records": accepted}
    previous.create_or_check(output, payload)
    return summary


def review_packet(study, source, *, reserve=False):
    stage = study / "reference_review"
    initial = stage / "reference_pool.json"
    if reserve:
        stage = stage / "reserve"
    pool_file = stage / "reference_pool.json"
    if not pool_file.exists():
        pool = data.benchmark_pool(source, previous.PREVIOUS, PREVIOUS, max_small=100 if reserve else 24)
        if reserve:
            first = v5.read(initial)
            used = {r["ancestor_id"] for r in first["records"]}
            rest = [r for r in pool["records"] if r["ancestor_id"] not in used]
            pool.update(records=rest, review_pools=dict(Counter(r["bucket"] for r in rest)), first_sha256=v5.sha(initial))
        previous.create_or_check(pool_file, pool)
    else:
        pool = v5.read(pool_file)
    folder = stage / "batch"
    manifest = folder / "review_batch.json"
    if manifest.exists():
        return v5.read(manifest)["summary"]
    receipt = v5.read(source / "source.json")
    index = {row["id"]: row for row in map(json.loads, (source / "test.jsonl").read_text().splitlines())}
    for role in previous_data.AGENT_REVIEWERS:
        previous.create_or_check(stage / f"received_reference_{role}.json", [])
    hashes = {f"received_{role}": v5.sha(stage / f"received_reference_{role}.json")
              for role in previous_data.AGENT_REVIEWERS}
    ranked = []
    with TemporaryDirectory(dir=stage) as temp:
        draft = Path(temp) / "batch"
        cases = draft / "cases"
        cases.mkdir(parents=True)
        for row in pool["records"]:
            src = row["source"]
            key = row["ancestor_id"]
            source_id = src["source_id"]
            record = index[source_id]
            restored = previous_data.load_reference(record, src["source_group"], src["source_member_ids"], source, receipt)
            if any(row[k] != value for k, value in restored.items()):
                raise ValueError(f"Reference changed before review: {key}")
            ranked.append({"ancestor_id": key, "source_id": source_id, "bucket": row["bucket"], "rank": row["rank"]})
            case = cases / f"bench4opt_{int(source_id.split('_')[-1]):03d}.md"
            contents = f"# {source_id}\n\n{key}\n\n## Đề bài\n\n{record['problem']}\n\n## Dữ liệu\n\n"
            contents += '```json\n' + (source / src["parameter_path"]).read_text().rstrip() + '\n```\n\n'
            contents += '## LP công bố\n\n```text\n' + (source / src["reference_lp_path"]).read_text().rstrip() + '\n```\n'
            case.write_text(contents, encoding="utf-8")
            reviews.check_case(case, row, record, source)
            hashes[case.name] = v5.sha(case)
        for role, actor in previous_data.AGENT_REVIEWERS.items():
            name = f"followup_{role}.json"
            v5.write(draft / name, [{"ancestor_id": r["ancestor_id"], "reviewer": actor,
                                   "status": None, "notes": ""} for r in ranked])
            hashes[name] = v5.sha(draft / name)
        summary = {"planned_sources": 24, "review_candidates": len(ranked), "pools": pool["review_pools"],
                   "excluded_ancestor_count": len(pool["excluded_groups"])}
        v5.write(draft / "review_batch.json",
                 {"input_sha256": hashes, "review_pool_sha256": v5.sha(pool_file), "ordered_candidates": ranked,
                  "source_revision": receipt["revision"], "scopes": [], "summary": summary})
        draft.rename(folder)
    return summary


def read_ballots(stage):
    batch = stage / "batch"
    manifest = batch / "review_batch.json"
    seal, digest = v5.read(manifest), v5.sha(manifest)
    pool_file = stage / "reference_pool.json"
    if v5.sha(pool_file) != seal["review_pool_sha256"]:
        raise ValueError("Ranked reference pool changed after review started")
    pool = v5.read(pool_file)
    parties = list(previous_data.AGENT_REVIEWERS.items())
    keys = {r["ancestor_id"] for r in pool["records"]}
    role_paths = [batch / "agent_returns" / f"followup_{role}.json" for role, _ in parties]
    roles = [reviews.reviews(v5.read(path) if path.exists() else [], actor, keys)
             for path, (_, actor) in zip(role_paths, parties)]
    if {r["review_batch_sha256"] for sheet in roles for r in sheet.values()} - {digest}:
        raise ValueError("Review sheets belong to another batch")
    judge_path = batch / "agent_returns/supervisor_scope.json"
    judge = reviews.indexed(v5.read(judge_path) if judge_path.exists() else [], keys)
    evidence = {path: v5.sha(path) for path in (manifest, pool_file, *role_paths) if path.exists()}
    if judge_path.exists():
        evidence[judge_path] = v5.sha(judge_path)
    by_key = {key: (roles[0].get(key), roles[1].get(key), judge.get(key), digest) for key in keys}
    return pool, by_key, evidence


def select_references(study):
    stage = study / "reference_review"
    pool, ballots_by_id, evidence = read_ballots(stage)
    available = pool["records"].copy()
    if (stage / "reserve/batch/review_batch.json").exists():
        reserve, reserve_ballots, reserve_evidence = read_ballots(stage / "reserve")
        if reserve["first_sha256"] != v5.sha(stage / "reference_pool.json") or set(reserve_ballots) & set(ballots_by_id):
            raise ValueError("Reserve batch overlaps or has a different parent")
        available.extend(reserve["records"])
        ballots_by_id.update(reserve_ballots)
        evidence.update(reserve_evidence)
    selected, rejected = [], []
    for bucket in (data.LARGE_BUCKET, data.SMALL_BUCKET):
        quota = data.REFERENCE_QUOTA if bucket == data.LARGE_BUCKET else 2 * data.REFERENCE_QUOTA - len(selected)
        count = 0
        ranked = sorted((r for r in available if r["bucket"] == bucket), key=lambda r: r["rank"])
        for row in ranked:
            key = row["ancestor_id"]
            first, second, candidate_ruling, digest = ballots_by_id[key]
            ballots = [first, second]
            if any(vote is None or not vote["notes"].strip() for vote in ballots):
                raise ValueError(f"Pending ranked reference review: {key}")
            a, b = (vote["status"] for vote in ballots)
            if None in (a, b):
                rejected.append(key)
                continue
            ruling = candidate_ruling if a != b else None
            if a != b and (ruling is None or ruling["status"] not in {None, "pass", "fail"}
                    or ruling["adjudicator"] != previous_data.AGENT_JUDGE
                    or ruling["review_batch_sha256"] != digest or ruling["review_votes_sha256"] != v5.digest(ballots)
                    or not ruling["notes"].strip()):
                raise ValueError(f"Pending independent adjudication: {key}")
            decision = reviews.review_decision(a, b, ruling, False) if ruling is None or ruling["status"] else "unresolved"
            if decision == "accepted":
                selected.append(row)
                count += 1
                if count == quota:
                    break
            else:
                rejected.append(key)
        if bucket == data.SMALL_BUCKET and count != quota:
            raise ValueError(f"Review pool exhausted for {bucket}")
    previous.create_or_check(study / "reference_packets.json", selected)
    previous.create_or_check(study / "reviewer_roster.json", previous_data.AGENT_REVIEWERS)
    previous.create_or_check(study / "natural_tasks.json", {
        "version": "reformmatch-v7-tasks", "records": previous_data.tasks_for(selected),
    })
    votes = [ballots_by_id[r["ancestor_id"]] for r in selected]
    for i, role in enumerate(previous_data.AGENT_REVIEWERS):
        previous.create_or_check(study / f"reference_{role}.json", [row[i] for row in votes])
    previous.create_or_check(study / "reference_adjudication.json", [row[2] for row in votes if row[2] is not None])
    sources = {str(path.relative_to(study)): value for path, value in evidence.items()}
    result = {"references": len(selected), "outputs": 2 * len(selected), "rejected": rejected,
              "sources": sources, "review_mode": previous_data.AGENT_MODE}
    previous.create_or_check(study / "reference_intake.json", result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare-development", "prepare-controlled-test", "prepare-review", "prepare-reserve", "select-references"))
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--source", type=Path, default=ROOT / "external/Bench4Opt")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    v5.bind_protocol()
    study = args.study.resolve()
    if study == PREVIOUS or study.is_relative_to(PREVIOUS) or PREVIOUS.is_relative_to(study) or (study / "freeze.json").exists():
        parser.exit(2, "Use a study directory separate from v6 and prepare it before freeze\n")
    functions = {
        "prepare-development": lambda: prepare_controlled(study, "development", args.workers),
        "prepare-controlled-test": lambda: prepare_controlled(study, "test", args.workers),
        "prepare-review": lambda: review_packet(study, args.source.resolve()),
        "prepare-reserve": lambda: review_packet(study, args.source.resolve(), reserve=True),
        "select-references": lambda: select_references(study),
    }
    try:
        study.mkdir(parents=True, exist_ok=True)
        with v5.coordinator_lock(study):
            result = functions[args.command]()
    except (KeyError, RuntimeError, ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
