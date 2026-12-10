#!/usr/bin/env python3
"""Full development run with one bounded worker, streaming proofs and resume."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import platform
from importlib.metadata import version, PackageNotFoundError
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def worker(connection, config, hybrid_config, variant, cache_only, proof_cache):
    # Limit native solver threads before importing any numerical libraries.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from src.equiceval.mapping_config import MappingConfig, HybridMappingConfig
    from src.experiment.adapters.equiceval_adapter import EquiCEvalAdapter
    from experiments.evaluate_hybrid_mapping import _build_providers
    from src.equiceval.llm_mapping import CachedMappingProposalProvider
    mapping = MappingConfig.load(Path(config))
    providers = []
    if variant != "core":
        hybrid = HybridMappingConfig.load(Path(hybrid_config))
        args = SimpleNamespace(qwen_base_url=None, gpt_input_rate=0.1545, gpt_output_rate=0.6180, cache_only=cache_only)
        provider = _build_providers(hybrid, args, {"gpt_oss_120b"})["gpt_oss_120b"]
        providers = [CachedMappingProposalProvider(provider) if cache_only else provider]
    adapter = EquiCEvalAdapter(
        mapping_config=mapping, feasibility_prescreen=True,
        mode="early_stop", diagnostic_components=False, run_precheck=False,
        mapping_mode="hybrid_llm" if providers else "graph_cegis",
        mapping_proposal_providers=providers,
    )
    from experiments.verified_proof_cache import VerifiedProofCache
    seed = VerifiedProofCache(proof_cache, mapping_config=mapping) if proof_cache and variant == "core" else None
    connection.send("ready")
    while True:
        pair = connection.recv()
        if pair is None:
            return
        try:
            decision = seed.get(pair) if seed else None
            if decision is None:
                decision = adapter.score(pair)
            import resource
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak_bytes = rss if sys.platform == "darwin" else rss * 1024
            connection.send({"decision": asdict(decision), "worker_peak_rss_bytes": peak_bytes})
        except Exception as exc:
            connection.send({"error": f"{type(exc).__name__}: {exc}"})


def source_digest():
    from src.equiceval.replay import digest
    from hashlib import sha256
    files = sorted(p for directory in ("src", "experiments", "configs", "prompts", "schemas")
                   for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return digest({str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    from src.experiment.adapters.common import load_pairs, Decision
    from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
    from src.equiceval.mapping_config import MappingConfig
    from src.equiceval.replay import digest
    from experiments.evaluate_hybrid_mapping import _method_block, _paired, _markdown, _latex, _git_state, _sha256
    import psutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mapping_graph_cegis_verified_v1.json")
    parser.add_argument("--hybrid-config", type=Path, default=ROOT / "configs/mapping_hybrid_llm_v2.json")
    parser.add_argument("--variants", default="core")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--proof-cache", type=Path, help="Completed/stopped development run: replay exact proofs with current checker before search")
    parser.add_argument("--dataset-role", choices=("development", "holdout"), default="development")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--merge-shards", type=Path, nargs="+", help="Merge all completed disjoint shards; no new evaluations")
    parser.add_argument("--memory-mb", type=int, default=4096)
    parser.add_argument("--previous", type=Path, help="Historical Core JSON; compare the same IDs without changing labels")
    args = parser.parse_args()
    variants = args.variants.split(",")
    if not variants or variants[0] != "core" or set(variants) - {"core", "hybrid_gpt_oss"}:
        parser.error("Use core or core,hybrid_gpt_oss")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= shard-index < shard-count")
    if args.merge_shards and args.shard_count != 1:
        parser.error("Merging must target the full dataset")
    if args.shard_count > 1 and args.previous:
        parser.error("Use --previous on the merged run rather than on a shard")
    if args.memory_mb < 64:
        parser.error("memory limit must be at least 64 MB")
    git = _git_state()
    if args.dataset_role == "holdout":
        parser.error("Holdout remains locked: this runner has not passed the method-freeze gate")
    mapping = MappingConfig.load(args.config)
    pairs = load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    if not pairs or len({p.pair_id for p in pairs}) != len(pairs):
        parser.error("Empty pairs or duplicate IDs")
    total_pairs = len(pairs)
    pairs = [p for i,p in enumerate(pairs) if i % args.shard_count == args.shard_index]
    lock = {"shard_count": args.shard_count, "shard_index": args.shard_index,
            "pairs_sha256": _sha256(args.pairs), "source_sha256": source_digest(),
            "config": mapping.to_dict(), "variants": variants, "memory_mb": args.memory_mb,
            "dataset_role": args.dataset_role, "cache_only": args.cache_only,
            "hybrid_config_sha256": _sha256(args.hybrid_config)}
    lock["llm_price_estimate"] = {"input_usd_per_million_tokens": 0.1545,
                                  "output_usd_per_million_tokens": 0.6180,
                                  "source": "https://aws.amazon.com/bedrock/pricing/",
                                  "checked_date": "2026-11-04", "kind": "locked_estimate_not_invoice"}
    from experiments.verified_proof_cache import cache_manifest
    lock["proof_cache"] = cache_manifest(args.proof_cache, lock["pairs_sha256"]) if args.proof_cache else None
    lock["previous_sha256"] = _sha256(args.previous) if args.previous else None
    lock["evaluation_mode"] = "early_stop_after_exact_witness"
    lock["diagnostic_components"] = False
    lock["numerical_model_precheck"] = False
    if args.merge_shards:
        from experiments.verified_shards import shard_sources
        lock["merged_execution"] = shard_sources(args.merge_shards, lock, len(pairs))
    manifest = args.out / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if not args.resume or old["lock"] != lock:
            parser.error("Existing run: --resume requires identical source, input and configuration")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        packages = {}
        for name in ("highspy", "PySCIPOpt", "numpy", "scipy", "psutil", "boto3", "z3-solver"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        manifest.write_text(json.dumps({"lock": lock, "git": git, "environment": {
            "python": sys.version, "platform": platform.platform(), "packages": packages,
        }}, indent=2) + "\n")
    if args.merge_shards:
        from experiments.verified_shards import merge_journals
        merge_journals(args.merge_shards, args.out, pairs, variants)
    context = mp.get_context("spawn")
    scored = {}
    for variant in variants:
        journal = args.out / f"{variant}.decisions.jsonl"
        proof_path = args.out / f"{variant}.proofs.jsonl"
        existing = {}
        if journal.exists():
            for line in journal.read_text().splitlines():
                row = json.loads(line)
                if row["pair_id"] in existing:
                    parser.error("Duplicate decision in journal")
                existing[row["pair_id"]] = Decision(**row)
        process = connection = None
        with journal.open("a") as decisions_file, proof_path.open("a") as proofs_file:
            for index, pair in enumerate(pairs, 1):
                if pair.pair_id in existing:
                    continue
                if process is None or not process.is_alive():
                    if connection:
                        connection.close()
                    connection, child = context.Pipe()
                    process = context.Process(target=worker, args=(child, str(args.config), str(args.hybrid_config), variant, args.cache_only, str(args.proof_cache) if args.proof_cache else None))
                    process.start()
                    child.close()
                    if not connection.poll(60) or connection.recv() != "ready":
                        process.terminate(); process.join()
                        raise RuntimeError("Worker could not initialize; inspect environment/credentials")
                started = time.monotonic()
                connection.send(pair)
                result = None
                peak_rss = 0
                reason = "worker_exited"
                while process.is_alive():
                    if connection.poll(.05):
                        try:
                            result = connection.recv()
                        except EOFError:
                            pass
                        break
                    try:
                        current_rss = psutil.Process(process.pid).memory_info().rss
                        peak_rss = max(peak_rss, current_rss)
                    except psutil.NoSuchProcess:
                        break
                    if current_rss > args.memory_mb * 1024**2:
                        reason = "worker_memory_limit"
                        break
                    if time.monotonic() - started > mapping.solver_timeout_seconds:
                        reason = "worker_wall_clock_limit"
                        break
                peak_rss = max(peak_rss, (result or {}).get("worker_peak_rss_bytes", 0))
                if result and peak_rss > args.memory_mb * 1024**2:
                    result, reason = None, "worker_memory_limit"
                if result and time.monotonic() - started > mapping.solver_timeout_seconds:
                    result, reason = None, "worker_wall_clock_limit"
                if result is None:
                    process.terminate(); process.join()
                if result and "decision" in result:
                    decision = Decision(**result["decision"])
                else:
                    reason = (result or {}).get("error", reason)
                    decision = Decision(pair.pair_id, variant, "unresolved", {"verdict": "unresolved", "reason": reason, "replay_status": "not_replayed"}, {"elapsed_seconds": time.monotonic() - started})
                proof = decision.diagnostics.pop("proof", None)
                if proof is not None and decision.diagnostics["verdict"] in {"certified", "disproved"}:
                    proofs_file.write(json.dumps(proof, default=str, allow_nan=False) + "\n")
                    proofs_file.flush()
                    decision.diagnostics["proof_sha256"] = proof["proof_sha256"]
                # Full evidence is on disk; never retain all traces/IRs in RAM.
                for key in ("right_evidence", "left_evidence", "mapping", "mapping_certificate"):
                    decision.diagnostics.pop(key, None)
                synthesis = decision.diagnostics.get("mapping_synthesis") or {}
                synthesis.pop("trace", None); synthesis.pop("witness_bank", None); synthesis.pop("graph_candidates", None)
                decision.cost["peak_worker_rss_mb"] = peak_rss / 1024**2
                decisions_file.write(json.dumps(asdict(decision), default=str, allow_nan=False) + "\n")
                decisions_file.flush()
                existing[pair.pair_id] = decision
                if index % 25 == 0 or index == len(pairs):
                    print(f"{variant} {index}/{len(pairs)}: {decision.diagnostics['verdict']} ({decision.diagnostics.get('reason')})", flush=True)
        if process and process.is_alive():
            connection.send(None); process.join(5)
            if process.is_alive():
                process.terminate(); process.join()
        scored[variant] = [existing[p.pair_id] for p in pairs]
    if source_digest() != lock["source_sha256"]:
        raise RuntimeError("Source changed during run; results retained but cannot be promoted")
    report = {"schema_version": "equiceval-verified-run-v1", "config": {
        **lock, "pairs": str(args.pairs), "n_pairs": len(pairs),
        "hybrid_config_sha256": lock["hybrid_config_sha256"],
    }, "manifest": {"git": git}, "methods": {v: _method_block(pairs, ds) for v, ds in scored.items()},
              "paired_vs_core": {v: _paired(pairs, ds, scored["core"], 2027) for v, ds in scored.items() if v != "core"},
              "freeze_eligible": False}
    for variant, decisions in scored.items():
        report["methods"][variant]["cost"]["gpu_seconds"] = 0 if variant == "core" else None
        if variant == "core":
            report["methods"][variant]["cost"]["llm_cost_usd"] = 0
        report["methods"][variant]["proof_cache_hits"] = sum(bool(d.diagnostics.get("proof_cache_hit")) for d in decisions)
        report["methods"][variant]["cached_original_search_seconds"] = sum((d.cost.get("original_search_cost") or {}).get("elapsed_seconds",0) for d in decisions)
        report["methods"][variant]["proof_check_counts"] = dict(__import__('collections').Counter(d.diagnostics.get("replay_status", "not_replayed") for d in decisions))
        from src.equiceval.metrics import zero_error_upper_bound
        clusters = {p.base_instance_id or p.pair_id for p in pairs}
        wrong = report["methods"][variant]["metrics"]["wrong_decision_rate"]["numerator"]
        report["methods"][variant]["zero_error_cluster_upper95"] = zero_error_upper_bound(len(clusters)) if wrong == 0 else None
        report["methods"][variant]["n_base_clusters"] = len(clusters)
        report["methods"][variant]["unreplayed_reasons"] = dict(__import__('collections').Counter(d.diagnostics.get("proof_check_reason") for d in decisions if d.diagnostics.get("unreplayed_verdict")))
    payload = json.loads(args.pairs.read_text())
    expected = (payload.get("generation_summary") or {}).get("expected", len(pairs)) if isinstance(payload, dict) else len(pairs)
    report["expected_outputs"] = expected
    report["shard_complete_only"] = args.shard_count > 1
    report["total_input_pairs"] = total_pairs
    for block in report["methods"].values():
        correct = sum(d["correct"] is True for d in block["decisions"])
        block["correct_coverage_end_to_end"] = {"numerator": correct, "denominator": expected, "value": correct / expected if expected else None}
    if args.previous:
        previous = json.loads(args.previous.read_text())["methods"]["core"]["decisions"]
        previous = {r["pair_id"]: r for r in previous}
        if set(previous) != {p.pair_id for p in pairs}:
            raise ValueError("Previous run must contain exactly the same pair IDs")
        from src.benchmark.analysis import paired_difference_ci
        current = report["methods"]["core"]["decisions"]
        changes = [{"pair_id": p.pair_id, "old": previous[p.pair_id]["verdict"], "new": d["verdict"],
                    "label": p.label, "reason": d["reason"], "proof_check_reason": d["proof_check_reason"]}
                   for p, d in zip(pairs, current) if d["verdict"] != previous[p.pair_id]["verdict"]]
        report["paired_vs_previous_development"] = paired_difference_ci(
            [float(d["correct"]) for d in current], [float(previous[p.pair_id]["correct"]) for p in pairs],
            [p.base_instance_id or p.pair_id for p in pairs], seed=2027)
        (args.out / "changes.json").write_text(json.dumps(changes, indent=2) + "\n")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    (args.out / "summary.md").write_text(_markdown(report))
    (args.out / "table.tex").write_text(_latex(report))
    # A fresh interpreter independently checks every exact decision.
    subprocess.run([sys.executable, str(ROOT / "experiments/replay_decision_proofs.py"),
                    "--pairs", str(args.pairs), "--run", str(args.out)], check=True)
    print(f"Saved {args.out}; development only, holdout remains locked", flush=True)


if __name__ == "__main__":
    main()
