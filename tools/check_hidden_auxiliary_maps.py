"""Diagnose changes in discovery after removing declared auxiliary tags."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.equiceval.replay import digest
from tools.reformmatch_next import integrated
from tools.run_reformmatch_comparisons import (
    V8_ROOT, file_sha256, read, stamp, study, task, write_json,
)


def run_item(item):
    record, config, arm = item
    return task("bench_supplied", arm, record, config)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--integrated", action="store_true", help="Check the maps with the final ReformMatch verifier")
    args = parser.parse_args()
    path = args.run / "auxiliary"
    report = read(path / "summary.json")
    if report["decisions_sha256"] != file_sha256(path / "decisions.json"):
        raise ValueError("The discovery archive has changed")
    raw = V8_ROOT / "test/controlled.json"
    frozen = read(path / "freeze.json")
    if args.integrated and frozen.get("integrated_verifier") != file_sha256(Path(integrated.__file__)):
        raise ValueError("The discovery run used a different verifier")
    inputs = read(path / "inputs.json")
    if digest(inputs) != frozen["freeze_sha256"]:
        raise ValueError("The paired discovery inputs have changed")
    controlled = {row["record_id"]: row for row in read(raw)["records"]}
    decisions = {(row["record_id"], row["condition"]): row["verdict"] for row in read(path / "decisions.json")}
    cases = {rid for rid, _ in decisions if decisions[rid, "as_recorded"] != decisions[rid, "without_tags"]}
    selected = [dict(r, supplied_mapping=controlled[r["record_id"]]["supplied_mapping"])
                for r in inputs if r["record_id"] in cases]
    if len(selected) != 2 * len(cases):
        raise ValueError("Unpaired auxiliary map check")
    config = study.settings(V8_ROOT)
    arm = "integrated" if args.integrated else "original"
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run_item, ((record, config, arm) for record in selected)))
    out = args.run / "auxiliary_supplied"
    write_json(out / "inputs.json", selected)
    write_json(out / "decisions.json", rows)
    write_json(out / "summary.json", dict(
        completed_utc=stamp(), paired_cases=len(cases), budget_seconds=30,
        controlled_sha256=file_sha256(raw), inputs_sha256=file_sha256(out / "inputs.json"),
        decisions_sha256=file_sha256(out / "decisions.json"),
        accepted_by_condition={c: sum(r["condition"] == c and r["verdict"] == "certified" for r in rows)
                               for c in ("as_recorded", "without_tags")},
    ))
    print(read(out / "summary.json"))


if __name__ == "__main__":
    main()
