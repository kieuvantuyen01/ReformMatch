"""Run paired external panels with one fresh Linux process per timed decision.

Worker reuse after interrupting a native solver can invalidate solver state.
Only the controller reads and writes the resumable output file.
"""
from argparse import ArgumentParser
from contextlib import nullcontext
from unittest.mock import patch
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import perf_counter
from tools import run_alignment_study as runner


def isolated(indexed):
    index, job = indexed
    # Avoid interrupting native Z3 destructors with SIGALRM. Internal query
    # budgets remain active. Reject a late return before counting its verdict.
    with patch("tools.run_reformmatch_comparisons.deadline", lambda seconds: nullcontext()):
        row = runner.execute(job)
    if row["elapsed_seconds"] > runner.SECONDS[job[1]]:
        for field in ("proof", "native_evidence", "accepted_map", "first_certificate_seconds"):
            row.pop(field, None)
        row.update(verdict="unknown", reason="pair_time_limit", replay_passed=False)
    return dict(index=index, **row)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    runner.init()
    root = args.destination
    root.mkdir(exist_ok=True, parents=True)
    cfg = {"workers": args.workers, "isolation": "fork per decision", "baseline": runner.installed,
           "source": {str(p): sha256(p.read_bytes()).hexdigest() for n in ("src","tools")
                      for p in sorted(Path(n).rglob("*.py"))},
           "inputs": {str(p.relative_to(args.data)): sha256(p.read_bytes()).hexdigest()
                      for p in sorted(args.data.glob("*/*/inputs.json"))}}
    config = root/"isolated.json"
    payload = json.dumps(cfg, sort_keys=True, indent=2)
    if config.exists() and config.read_text() != payload:
        raise ValueError("Configuration changed during resume")
    config.write_text(payload)
    for panel in ("affine", "order"):
        tasks = list(runner.jobs(args.data, panel))
        path = root/(panel+".jsonl")
        seen = set()
        if path.exists():
            for line in path.read_text().splitlines():
                i = json.loads(line)["index"]
                if i in seen or i not in range(len(tasks)):
                    raise ValueError("Bad decision index")
                seen.add(i)
        print(panel, len(tasks), "resume", len(seen), flush=True)
        start = perf_counter()
        for retry in range(2):
            todo = [(i, job) for i, job in enumerate(tasks) if i not in seen]
            if not todo:
                break
            with path.open("a") as out, multiprocessing.get_context("fork").Pool(
                    args.workers, maxtasksperchild=1) as pool:
                stream = pool.imap_unordered(isolated, todo, chunksize=1)
                while True:
                    try:
                        row = stream.next(timeout=120)
                    except StopIteration:
                        break
                    except multiprocessing.TimeoutError:
                        break
                    out.write(json.dumps(row, separators=(",", ":"))+"\n")
                    out.flush()
                    seen.add(row["index"])
                    if len(seen)%100 == 0:
                        print(panel, len(seen), round(perf_counter()-start), flush=True)
        if len(seen) != len(tasks):
            raise RuntimeError("Incomplete panel")
        print("done", panel, len(seen), flush=True)


if __name__ == "__main__":
    main()
