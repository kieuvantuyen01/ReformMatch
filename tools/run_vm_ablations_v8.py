"""Run 4 deterministic held-out ablations on c4-highcpu-8 VM under exact v8 protocol."""
from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import z3

from src.experiment.fresh import method, search, workflow
from src.equiceval.replay import digest
from tools import reformmatch_structure
from tools.reformmatch_next import verifier

STUDY = ROOT / "output/fresh_equiceval_v8"
OUT_DIR = STUDY / "vm_heldout_ablations"
VARIANTS = (
    "wo_equality_modulo",
    "wo_lattice_gcd",
    "wo_pre_projection",
    "wo_structural_alignment",
)


def _proposals_no_modulo(ref, cand, grammar, graph, budget, max_hypotheses=None, settings=None):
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


def _ablation_child(conn, operation, args):
    if os.name == "posix":
        os.setsid()
    try:
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)
        conn.send("ready")
        variant = operation
        with ExitStack() as stack:
            if variant == "wo_equality_modulo":
                stack.enter_context(patch.object(method, "proposals", _proposals_no_modulo))
            elif variant == "wo_lattice_gcd":
                stack.enter_context(patch.object(reformmatch_structure, "int_rows", lambda rows, ir: rows))
                stack.enter_context(patch.object(method, "proposals", reformmatch_structure.proposals))
            elif variant == "wo_pre_projection":
                stack.enter_context(patch.object(reformmatch_structure, "remove_auxiliaries", lambda model, cfg, secs: model))
                stack.enter_context(patch.object(method, "proposals", reformmatch_structure.proposals))
            elif variant == "wo_structural_alignment":
                pass  # Plain CEGIS fallback (indexed=False, no structural alignment prefix)
            else:
                raise ValueError(f"Unknown variant: {variant}")
            ans = verifier.evaluate(**args)
        ans["method"] = variant
        conn.send({"value": ans})
    except Exception as exc:
        conn.send({"error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def _run_one_bounded(variant: str, record: dict, config: dict, seconds: int, memory_mb: int) -> dict:
    args = {
        "record": record,
        "task": "discovery",
        "budget_seconds": seconds,
        "config": config,
        "study": STUDY,
        "indexed": False,
    }
    t0 = perf_counter()
    with patch.object(workflow, "child", _ablation_child):
        resp = workflow.bounded(variant, args, seconds, memory_mb)
    wall = perf_counter() - t0
    err = resp.get("error")
    if err:
        if err not in {"worker_wall_clock_limit", "worker_cpu_limit", "worker_memory_limit"}:
            raise RuntimeError(f"{variant} on {record['record_id']}: {err}")
        return {
            "record_id": record["record_id"],
            "method": variant,
            "task": "discovery",
            "verdict": "unknown",
            "reason": err,
            "elapsed_seconds": wall,
            "peak_rss": resp.get("peak_rss"),
            "replay_passed": False,
        }
    ans = dict(resp["value"])
    ans["peak_rss"] = resp.get("peak_rss")
    ans["wall_seconds_bounded"] = wall
    return ans


def run_variant(variant: str, records: list[dict], config: dict, workers: int) -> dict:
    out_file = OUT_DIR / f"{variant}.json"
    if out_file.exists():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        if len(existing.get("decisions", [])) == len(records):
            print(f"[SKIP] {variant}: already completed ({existing['certified']}/{len(records)})", flush=True)
            return existing

    seconds = int(config["resources"]["llm_comparison_seconds"])
    memory_mb = int(config["resources"]["memory_mb"])
    t_start = perf_counter()
    results: list[dict] = []

    # Run at most `workers` concurrent bounded child processes (matching remote.sh 3-shard load)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_run_one_bounded, variant, rec, config, seconds, memory_mb): rec["record_id"]
            for rec in records
        }
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 20 == 0 or done == len(records):
                cert = sum(1 for r in results if r.get("verdict") == "certified")
                print(
                    f"  [{variant}] {done}/{len(records)} done (certified={cert}, wall={perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

    results.sort(key=lambda r: r["record_id"])
    cert_rows = [r for r in results if r.get("verdict") == "certified"]
    replay_ok = sum(1 for r in cert_rows if r.get("replay_passed"))

    rec_map = {r["record_id"]: r for r in records}
    by_rel: dict[str, list[int]] = {}
    reasons: dict[str, int] = {}
    for r in results:
        rel = rec_map[r["record_id"]]["relation"]
        by_rel.setdefault(rel, [0, 0])
        by_rel[rel][1] += 1
        if r.get("verdict") == "certified":
            by_rel[rel][0] += 1
        else:
            k = str(r.get("reason") or "unknown")
            reasons[k] = reasons.get(k, 0) + 1

    compact_decisions = [{k: v for k, v in r.items() if k != "proof"} for r in results]
    canonical = json.dumps(compact_decisions, sort_keys=True, ensure_ascii=False).encode()

    payload = {
        "variant": variant,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "z3": z3.get_version_string(),
            "workers": workers,
            "budget_seconds": seconds,
            "memory_mb": memory_mb,
        },
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": len(records),
        "certified": len(cert_rows),
        "coverage": len(cert_rows) / len(records),
        "replay_passed_count": replay_ok,
        "median_seconds_certified": (
            statistics.median([r["elapsed_seconds"] for r in cert_rows]) if cert_rows else None
        ),
        "by_relation": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_rel.items())},
        "undecided_reasons": reasons,
        "total_wall_seconds": perf_counter() - t_start,
        "test_file_sha256": sha256((STUDY / "test/controlled.json").read_bytes()).hexdigest(),
        "results_sha256": sha256(canonical).hexdigest(),
        "decisions": compact_decisions,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[DONE] {variant}: {payload['certified']}/{payload['pairs']} ({100*payload['coverage']:.1f}%), "
        f"replay={replay_ok}/{len(cert_rows)}, med={payload['median_seconds_certified']:.2f}s, "
        f"wall={payload['total_wall_seconds']:.1f}s",
        flush=True,
    )
    return payload


def main():
    parser = ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    freeze = json.loads((STUDY / "freeze.json").read_text(encoding="utf-8"))
    config = freeze["protocol"]
    test_path = STUDY / "test/controlled.json"
    if sha256(test_path.read_bytes()).hexdigest() != freeze["files"]["test/controlled.json"]:
        raise ValueError("test/controlled.json hash mismatch vs freeze.json")

    test_data = json.loads(test_path.read_text(encoding="utf-8"))
    pos_records = [r for r in test_data["records"] if r["gold"]["discovery_positive"]]
    assert len(pos_records) == 120

    print(
        f"Starting VM held-out ablations on {platform.node()} ({platform.machine()}, "
        f"{os.cpu_count()} vCPUs, workers={args.workers}, budget={config['resources']['llm_comparison_seconds']}s)...",
        flush=True,
    )

    summary = {}
    for variant in VARIANTS:
        res = run_variant(variant, pos_records, config, args.workers)
        summary[variant] = {k: v for k, v in res.items() if k != "decisions"}

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ALL VM HELD-OUT ABLATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
