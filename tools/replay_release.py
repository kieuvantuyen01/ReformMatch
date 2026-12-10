"""Check the released inputs and independently replay the reported certificates."""

from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from src.equiceval.replay import digest
from src.experiment.fresh import verification
from tools.fresh_v5_confirmation import replay_all
from tools.fresh_v5_supplied_orsmt import region_outcome
from tools.fresh_v6_verifier import check_objective_evidence
from tools.reformmatch_next import integrated, verifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PATCH_SHA256 = "7abcf6a4efa17759ebb41d4ce00bf70783922ed27653b798f779ebf5adf780ad"
PANELS = ("controlled_supplied", "bench_supplied", "new_supplied")


def read(path):
    return json.loads(path.read_bytes())


def check_manifest():
    expected = {}
    for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Result checksum mismatch: {name}")
        expected[name] = checksum
    return len(expected)


def replace_initial_proofs(rows):
    path = RESULTS / "controlled/binary_bound_patch_proofs.json"
    if sha256(path.read_bytes()).hexdigest() != PATCH_SHA256:
        raise ValueError("Incorrect binary-bound proof overlay")
    overlay = read(path)
    if len(overlay["replacements"]) != overlay["count"]:
        raise ValueError("Incomplete binary-bound proof overlay")
    for item in overlay["replacements"]:
        row = rows[int(item["decision_index"])]
        keys = ("record_id", "method", "task", "verdict", "oracle_agreement", "mapping")
        if any(row[key] != item[key] for key in keys):
            raise ValueError(f"Incorrect replacement for {row['record_id']}")
        row["proof"] = item["proof"]


def replay_controlled(run):
    cases = {row["record_id"]: row for row in read(DATA / f"controlled/{run}.json")}
    rows = read(RESULTS / f"controlled/{run}_decisions.json")
    summary = read(RESULTS / f"controlled/{run}_summary.json")
    if run == "initial":
        replace_initial_proofs(rows)
    exact = [(cases[row["record_id"]], row) for row in rows
             if row["evidence_type"] == "exact" and row["verdict"] in {"certified", "disproved"}]
    if any(row["oracle_agreement"] is not True for _, row in exact):
        raise ValueError(f"Independent oracle mismatch: {run}")
    with patch.object(verification, "replay_proof", verifier.replay):
        report = replay_all(exact)
    if report["exact_decisions"] != summary["replay"]["exact_decisions"]:
        raise ValueError(f"Exact decision count mismatch: {run}")
    return report["exact_decisions"]


def replay_supplied(panel):
    cases = {(row["record_id"], row["condition"]): row
             for row in read(DATA / "corrected_supplied" / panel / "inputs.json")}
    rows = read(RESULTS / "corrected_supplied" / panel / "decisions.json")
    expected = read(RESULTS / "corrected_supplied/proof_replay.json")[panel + "_corrected"]
    exact, objectives = 0, 0
    seen = set()
    for row in rows:
        key = row["record_id"], row["condition"]
        identity = (*key, row["arm"])
        if identity in seen:
            raise ValueError(f"Duplicate decision: {identity}")
        seen.add(identity)
        case = cases[key]
        ref, cand, mapping = (case[k] for k in ("reference_ir", "candidate_ir", "supplied_mapping"))
        if digest([ref, cand, mapping]) != row["input_sha256"] or case["label"] != row["label"]:
            raise ValueError(f"Mismatched experiment input: {key}")
        if row["verdict"] == "unknown":
            continue
        if row["arm"] == "integrated":
            proof = row["proof"]
            if proof["mapping"] != mapping or not integrated.replay(ref, cand, proof):
                raise ValueError(f"Invalid ReformMatch certificate: {key}")
            exact += 1
        elif row["arm"] == "orsmt_region_affine":
            if region_outcome(row["region_evidence"]) != row["region"]:
                raise ValueError(f"Inconsistent ORSMT region evidence: {key}")
            if row["region"] == "true":
                left, right = integrated.objective_context(ref, cand, mapping)
                proof = row["objective_evidence"]
                if not check_objective_evidence(left, right, proof):
                    raise ValueError(f"Invalid affine objective certificate: {key}")
                objectives += 1
        else:
            raise ValueError(f"Unrecognized arm: {row['arm']}")
    if len(rows) != 2 * len(cases) or exact != expected["proofs_replayed"] or objectives != expected["comparator_objective_proofs_replayed"]:
        raise ValueError(f"Incomplete certificate comparison: {panel}")
    return {"decisions": len(rows), "reformmatch_certificates": exact, "affine_objective_certificates": objectives}


def main():
    checked = check_manifest()
    print(json.dumps({
        "release_files": checked,
        "controlled": {run: replay_controlled(run) for run in ("initial", "repeat")},
        "corrected_supplied": {panel: replay_supplied(panel) for panel in PANELS},
    }, indent=2))


if __name__ == "__main__":
    main()
