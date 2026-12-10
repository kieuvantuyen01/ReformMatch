"""Recheck saved SOVER and EquivaMap proposals with the current verifier."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from unittest.mock import patch

from src.equiceval.replay import digest
from src.experiment.fresh.deadlines import PhaseTimeout, deadline
from tools.reformmatch_next import integrated, run
from tools.run_reformmatch_comparisons import ROOT, V8_ROOT, read, records_for, study
from tools.run_vm_phase2a import file_sha256, write_json


def replay(proposal, case, configuration):
    with patch.object(run, "verifier", integrated):
        try:
            with deadline(120):
                result = run.propose_and_verify(case, proposal["proposer"], proposal["proposals"], 120, configuration)
        except PhaseTimeout:
            result = dict(verdict="unknown", reason="pair_time_limit", proof=None, replay_passed=False,
                          first_certificate_seconds=None)
    return {**{k: result[k] for k in ("verdict", "reason", "proof", "replay_passed", "first_certificate_seconds")},
            **{k: proposal[k] for k in ("cohort", "round", "proposer", "record_id")},
            "stream_sha256": digest(proposal["proposals"])}


def load_streams(path, cohort, round_name, records):
    expected = {(case_id, proposer) for case_id in records for proposer in ("sover", "equivamap")}
    for source in sorted(path.glob("part-*/proposals/*.json")):
        if source.name.endswith((".dispatch.json", ".partial.json")):
            continue
        entry = read(source)
        key = (entry["record_id"], entry["proposer"])
        if key not in expected:
            raise ValueError(f"Unexpected proposal stream {key} in {path}")
        expected.remove(key)
        yield dict(cohort=cohort, round=round_name, proposer=key[1], record_id=key[0],
                   proposals=entry["proposals"], source_sha256=file_sha256(source))
    if expected:
        raise ValueError(f"Missing {len(expected)} proposal streams from {path}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--initial", type=Path, default=ROOT / "output")
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cohorts = {"controlled": {r["record_id"]: r for r in records_for("controlled", args.repeat)},
               "bench4opt": {r["record_id"]: r for r in records_for("bench_discovery", args.repeat)}}
    paths = {"controlled": "fresh_equiceval_v8/confirmation/controlled",
             "bench4opt": "fresh_equiceval_v7/confirmation/natural"}
    streams = [s for cohort, cases in cohorts.items()
               for round_name, archive in (("initial", args.initial), ("repeat", args.repeat))
               for s in load_streams(archive / paths[cohort], cohort, round_name, cases)]
    configuration = study.settings(V8_ROOT)
    target = args.destination
    freeze = dict(verifier_sha256=file_sha256(Path(integrated.__file__)),
                  runner_sha256=file_sha256(Path(__file__)),
                  config_sha256=digest(configuration), streams_sha256=digest(streams),
                  inputs_sha256={cohort: digest(cases) for cohort, cases in cohorts.items()})
    if (target / "freeze.json").is_file() and read(target / "freeze.json") != freeze:
        raise ValueError(f"Refusing to resume a different study at {target}")
    write_json(target / "freeze.json", freeze)
    write_json(target / "streams.json", streams)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(replay, stream, cohorts[stream["cohort"]][stream["record_id"]], configuration)
                   for stream in streams]
        rows = []
        for job in as_completed(pending):
            rows.append(job.result())
            if len(rows) % 50 == 0 or len(rows) == len(pending):
                print(f"{len(rows)}/{len(pending)}", flush=True)
    rows.sort(key=lambda r: (r["cohort"], r["round"], r["record_id"], r["proposer"]))
    write_json(target / "decisions.json", rows)
    summary = Counter("/".join(row[k] for k in ("cohort", "round", "proposer", "verdict")) for row in rows)
    write_json(target / "summary.json", dict(counts=summary, pairs=len(rows), provider_requests=0, frozen=freeze,
                                           decisions_sha256=file_sha256(target / "decisions.json")))


if __name__ == "__main__":
    main()
