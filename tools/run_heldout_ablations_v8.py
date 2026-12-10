"""Run zero-cost deterministic held-out ablations on ReformMatch v8 (120 pairs)."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import z3

from src.experiment.fresh import method, search
from src.equiceval.replay import digest
from tools import reformmatch_structure
from tools.reformmatch_next import verifier
from tools.reformmatch_structural import study

STUDY = ROOT / "output/fresh_equiceval_v8"
OUT_DIR = STUDY / "heldout_structural_ablations"


def _make_proposals_no_modulo(ref, cand, grammar, graph, budget, max_hypotheses=None, settings=None):
    if grammar != "G1":
        yield from verifier.proposals(ref, cand, grammar, graph, budget, max_hypotheses, settings)
        return
    maximum = max_hypotheses if max_hypotheses is not None else settings["resources"]["max_hypotheses"]
    phase = search.PhaseBudget(budget, min(24.0, budget.remaining / 4))
    seen = set()
    seconds = min(phase.remaining, 10.0)
    for mapping in reformmatch_structure.aligned(
        ref, cand, settings, seconds, min(maximum, 4), modulo_equalities=False
    ):
        signature = digest(mapping)
        if phase.remaining <= 0:
            break
        if signature not in seen:
            seen.add(signature)
            budget.proposal_phase = phase
            yield mapping
    budget.proposal_phase = None
    remainder = maximum - len(seen)
    if remainder > 0:
        for mapping in verifier.proposals(ref, cand, grammar, graph, budget, remainder, settings):
            if digest(mapping) not in seen:
                yield mapping


class _AlarmTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _AlarmTimeout("worker_wall_clock_limit")


def _eval_one(args):
    variant, record, config, budget_seconds = args
    z3.set_param("parallel.enable", False)
    z3.set_param("smt.threads", 1)
    t0 = perf_counter()
    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.alarm(int(budget_seconds) + 2)
    try:
        with ExitStack() as stack:
            if variant == "wo_equality_modulo":
                stack.enter_context(patch.object(method, "proposals", _make_proposals_no_modulo))
            elif variant == "wo_lattice_gcd":
                stack.enter_context(patch.object(reformmatch_structure, "int_rows", lambda rows, ir: rows))
                stack.enter_context(patch.object(method, "proposals", reformmatch_structure.proposals))
            elif variant == "wo_pre_projection":
                stack.enter_context(patch.object(reformmatch_structure, "remove_auxiliaries", lambda model, cfg, secs: model))
                stack.enter_context(patch.object(method, "proposals", reformmatch_structure.proposals))
            elif variant == "wo_structural_alignment":
                pass  # Uses default verifier.proposals (plain CEGIS fallback, indexed=False)
            else:
                raise ValueError(f"Unknown variant: {variant}")
            ans = verifier.evaluate(
                record,
                task="discovery",
                budget_seconds=budget_seconds,
                config=config,
                study=STUDY,
                indexed=False,
            )
    except _AlarmTimeout:
        ans = {
            "record_id": record["record_id"],
            "method": variant,
            "task": "discovery",
            "verdict": "unknown",
            "reason": "worker_wall_clock_limit",
            "elapsed_seconds": perf_counter() - t0,
            "replay_passed": False,
        }
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    ans["method"] = variant
    ans["wall_seconds_local"] = perf_counter() - t0
    if ans.get("verdict") == "certified":
        ans["replay_checked"] = bool(ans.get("replay_passed"))
    return ans


def run_variant(variant, records, config, workers, budget_seconds):
    out_file = OUT_DIR / f"{variant}.json"
    if out_file.exists():
        existing = json.loads(out_file.read_text())
        if len(existing.get("decisions", [])) == len(records):
            print(f"[SKIP] {variant} already completed ({existing['certified']}/{len(records)})", flush=True)
            return existing

    t_start = perf_counter()
    tasks = [(variant, rec, config, budget_seconds) for rec in records]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_eval_one, t): t[1]["record_id"] for t in tasks}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 30 == 0 or done == len(tasks):
                cert = sum(1 for r in results if r["verdict"] == "certified")
                print(f"  [{variant}] {done}/{len(tasks)} done (certified={cert}, wall={perf_counter()-t_start:.1f}s)", flush=True)

    results.sort(key=lambda r: r["record_id"])
    cert_rows = [r for r in results if r["verdict"] == "certified"]
    replay_ok = sum(1 for r in cert_rows if r.get("replay_passed"))
    by_rel = {}
    rec_map = {r["record_id"]: r for r in records}
    for r in results:
        rel = rec_map[r["record_id"]]["relation"]
        by_rel.setdefault(rel, [0, 0])
        by_rel[rel][1] += 1
        if r["verdict"] == "certified":
            by_rel[rel][0] += 1
    payload = {
        "variant": variant,
        "pairs": len(records),
        "budget_seconds": budget_seconds,
        "certified": len(cert_rows),
        "coverage": len(cert_rows) / len(records),
        "replay_passed_count": replay_ok,
        "median_seconds_certified": statistics.median([r["elapsed_seconds"] for r in cert_rows]) if cert_rows else None,
        "by_relation": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_rel.items())},
        "total_wall_seconds": perf_counter() - t_start,
        "test_file_sha256": sha256((STUDY / "test/controlled.json").read_bytes()).hexdigest(),
        "decisions": [
            {k: v for k, v in r.items() if k != "proof"}
            for r in results
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {variant}: {payload['certified']}/{payload['pairs']} ({100*payload['coverage']:.1f}%), "
          f"replay={replay_ok}/{len(cert_rows)}, med={payload['median_seconds_certified']:.2f}s, "
          f"wall={payload['total_wall_seconds']:.1f}s", flush=True)
    return payload


def main():
    workers = min(6, max(2, (os.cpu_count() or 4) - 2))
    freeze = json.loads((STUDY / "freeze.json").read_text())
    config = freeze["protocol"]
    test_data = json.loads((STUDY / "test/controlled.json").read_text())
    pos_records = [r for r in test_data["records"] if r["gold"]["discovery_positive"]]
    assert len(pos_records) == 120
    budget_seconds = int(config["resources"]["llm_comparison_seconds"])
    print(f"Running 4 held-out ablations on {len(pos_records)} positive v8 pairs (workers={workers}, budget={budget_seconds}s)...", flush=True)

    summary = {}
    for variant in ("wo_equality_modulo", "wo_lattice_gcd", "wo_pre_projection", "wo_structural_alignment"):
        res = run_variant(variant, pos_records, config, workers, budget_seconds)
        summary[variant] = {k: v for k, v in res.items() if k != "decisions"}

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nALL HELD-OUT ABLATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
