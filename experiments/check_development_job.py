#!/usr/bin/env python3
"""Check completed student jobs and list all evidence needed for handover.

This is a read-only integrity/completeness check. It does not run inference or
claim a new mathematical replay; Core replay reports must bind the journals.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.verified_proof_cache import file_digest
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.metrics import decision_metrics
from src.equiceval.replay import digest
from src.experiment.adapters.common import load_pairs

MODEL = "openai.gpt-oss-120b-1:0"
JOB_DIRS = {
    "core": ["output/development_verified_core"],
    "hybrid": ["output/development_verified_hybrid"],
    "equivamap": ["output/development_equivamap_native", "output/development_equivamap_shared"],
    "sover": ["output/development_sover_native", "output/development_sover_shared"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(filename):
    return json.loads(filename.read_text())


def journal(filename):
    return [json.loads(line) for line in filename.read_text().splitlines()]


def index_rows(rows, expected):
    ids = [row["pair_id"] for row in rows]
    require(len(ids) == len(set(ids)) and set(ids) == expected,
            "Journal chưa đủ record, trùng ID hoặc có ID ngoài dataset")
    return {row["pair_id"]: row for row in rows}


def check_proofs(rows, proofs_file, diagnostic=False):
    accepted = {}
    for row in rows:
        details = row["diagnostics"] if diagnostic else row
        if details["verdict"] in {"certified", "disproved"}:
            require(details.get("proof_sha256"), "Quyết định exact thiếu proof hash")
            accepted[row["pair_id"]] = (details["proof_sha256"], details["verdict"])
    found = set()
    for proof in journal(proofs_file):
        key = proof["pair_id"]
        expected = accepted.get(key)
        # Ignore a durable orphan proof from a crash before its decision flush.
        if expected is None or proof.get("proof_sha256") != expected[0]:
            continue
        require(key not in found and proof["verdict"] == expected[1]
                and proof["proof_sha256"] == digest({k: v for k, v in proof.items() if k != "proof_sha256"}),
                f"Proof trùng hoặc không khớp: {key}")
        found.add(key)
    require(found == set(accepted), "Thiếu proof cho quyết định exact")
    return len(accepted)


def check_core(directory, pairs, pairs_hash, variants):
    manifest, summary, replay = [read_json(directory / name) for name in
                                 ("manifest.json", "summary.json", "replay.json")]
    lock = manifest["lock"]
    require(lock["pairs_sha256"] == pairs_hash and lock["variants"] == variants
            and lock["dataset_role"] == "development"
            and lock.get("shard_count", 1) == 1 and not summary.get("shard_complete_only"),
            "Manifest khác dataset/job hoặc mới là một shard")
    require(summary["config"]["n_pairs"] == len(pairs)
            and all(summary["config"].get(k) == v for k, v in lock.items()),
            "Summary không khớp manifest")
    require(replay.get("all_passed") is True and replay.get("pairs_sha256") == pairs_hash,
            "Replay chưa đạt hoặc không ràng buộc đúng dataset")
    result = []
    expected = {pair.pair_id for pair in pairs}
    for variant in variants:
        decisions_file = directory / f"{variant}.decisions.jsonl"
        proofs_file = directory / f"{variant}.proofs.jsonl"
        rows = journal(decisions_file)
        by_id = index_rows(rows, expected)
        metrics = decision_metrics([pair.label for pair in pairs],
                                   [by_id[pair.pair_id]["diagnostics"]["verdict"] for pair in pairs])
        require(metrics == summary["methods"][variant]["metrics"], "Summary metrics khác journal")
        exact = check_proofs(rows, proofs_file, diagnostic=True)
        checked = replay["methods"][variant]
        require(checked.get("all_passed") is True
                and checked["exact_decisions"] == checked["checked"] == checked["passed"] == exact
                and checked["failed"] == 0 and not checked["missing_proof_ids"]
                and checked.get("solver_calls") == checked.get("llm_calls") == 0
                and checked.get("decisions_sha256") == file_digest(decisions_file)
                and checked.get("proofs_sha256") == file_digest(proofs_file),
                f"Replay thiếu, thất bại hoặc journal/proof đã đổi: {variant}")
        result.extend(rows)
    return lock, result


def check_hybrid_cache(root, lock, rows):
    config_file = root / "configs/mapping_hybrid_llm_v2.json"
    require(file_digest(config_file) == lock["hybrid_config_sha256"],
            "Config Hybrid hiện tại khác manifest; cần xác định cache đúng của lượt chạy")
    config = read_json(config_file)
    cache = root / config["cache_dir"] / "gpt_oss_120b"
    for row in rows:
        fallback = (row["diagnostics"].get("mapping_synthesis") or {}).get("llm_fallback") or {}
        for attempt in fallback.get("provider_attempts", []):
            key = attempt.get("cache_key")
            if not key:
                require(attempt.get("schema_status") == "provider_failure",
                        "Lần gọi Hybrid không có cache key")
                continue
            require(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "Cache key không hợp lệ")
            record = read_json(cache / f"{key}.json")
            require(record.get("cache_key") == key
                    and isinstance(record.get("raw_text"), str)
                    and sha256(record["raw_text"].encode()).hexdigest() == attempt.get("raw_response_sha256")
                    and record.get("request_prompt_sha256") == attempt.get("request_prompt_sha256"),
                    "Raw response Hybrid không khớp journal")
    return [cache] if cache.is_dir() else []


def check_shared(directory, pairs, pairs_hash, proposals_file, method):
    manifest, summary = [read_json(directory / name) for name in ("manifest.json", "summary.json")]
    lock = manifest["lock"]
    native = read_json(proposals_file.parent / ("run.json" if method == "equivamap" else "manifest.json"))
    require(manifest.get("schema_version") == "equiceval-shared-proposals-run-v1"
            and lock["pairs_sha256"] == pairs_hash and lock["method"] == method and lock["model_id"] == MODEL
            and lock["proposals_sha256"] == file_digest(proposals_file)
            and lock["native_lock"] == native.get("lock", native.get("config")),
            "Manifest shared không khớp native/dataset")
    require(summary.get("complete") is True and summary.get("n_pairs") == len(pairs)
            and summary.get("pairs_sha256") == pairs_hash
            and summary.get("proposals_sha256") == lock["proposals_sha256"], "Shared verifier chưa hoàn tất")
    rows = journal(directory / "decisions.jsonl")
    by_id = index_rows(rows, {pair.pair_id for pair in pairs})
    require(all(row["verdict"] in {"certified", "unresolved"}
                and row.get("model_id") == MODEL for row in rows), "Shared journal không hợp lệ")
    metrics = decision_metrics([pair.label for pair in pairs], [by_id[pair.pair_id]["verdict"] for pair in pairs])
    require(metrics == summary["metrics"], "Shared summary metrics khác journal")
    for name in ("decisions", "proofs"):
        require(summary.get(f"{name}_sha256") == file_digest(directory / f"{name}.jsonl"),
                "Shared journal/proof đã đổi sau khi tổng hợp")
    check_proofs(rows, directory / "proofs.jsonl")


def check_native(directory, raw_pairs, pairs_hash, method):
    expected = {row["record_id"]: row for row in raw_pairs}
    if method == "sover":
        manifest = read_json(directory / "manifest.json")
        require(manifest["lock"]["pairs_sha256"] == pairs_hash
                and manifest["lock"]["llm"]["model"] == MODEL, "SOVER khác dataset/model")
        read_json(directory / "cost.json")
        rows = journal(directory / "mappings.jsonl")
        index_rows(rows, set(expected))
        for row in rows:
            source = expected[row["pair_id"]]
            require(row["input_sha256"] == digest([source["reference_ir"], source["candidate_ir"]]),
                    "SOVER input hash khác dataset")
        cache = directory / "cache"
        require(cache.is_dir(), "Thiếu thư mục cache raw response SOVER")
        if any(row.get("new_calls", 0) for row in rows):
            records = [read_json(filename) for filename in cache.rglob("*.json")]
            require(records and all("text" in item and "prompt" in item and item.get("raw_response") is not None
                                    for item in records), "Thiếu raw response SOVER")
        return directory / "mappings.jsonl"
    from experiments.equivamap.ir_utils import ir_hashes
    run = read_json(directory / "run.json")
    execution = read_json(directory / "execution_lock.json")
    require(run["counts"]["pairs_selected"] == len(expected) and run["counts"]["pairs_missing"] == 0
            and execution["inputs"] == {key: ir_hashes(value) for key, value in expected.items()}
            and run["llm"]["config"]["model"] == MODEL and run["config"]["k"] == 3,
            "EquivaMap chưa đủ record hoặc khác input/model/K")
    rows = journal(directory / "witnesses.jsonl")
    require({row["pair_id"] for row in rows} == set(expected), "Thiếu witness EquivaMap")
    attempts = [(row["pair_id"], row["attempt"]) for row in rows]
    require(len(attempts) == len(set(attempts)), "Trùng attempt EquivaMap")
    for row in rows:
        require(row["input_sha256"] == ir_hashes(expected[row["pair_id"]]), "Witness EquivaMap khác input")
        for call in (row.get("prompt") or {}).get("calls", []):
            key = call.get("request_sha256")
            if key:
                require(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "Request key không hợp lệ")
                cached = read_json(directory / "llm_cache" / key[:2] / f"{key}.json")
                require(cached.get("key") == key and "text" in cached and "prompt" in cached
                        and cached.get("raw_response") is not None, "Thiếu raw response EquivaMap")
    return directory / "witnesses.jsonl"


def package_paths(root, job, pairs_file):
    pairs = load_pairs(pairs_file, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    require(pairs and len({pair.pair_id for pair in pairs}) == len(pairs), "Dataset rỗng hoặc trùng ID")
    pairs_hash = file_digest(pairs_file)
    directories = [root / name for name in JOB_DIRS[job]]
    paths = list(directories)
    if job in {"core", "hybrid"}:
        variants = ["core", "hybrid_gpt_oss"] if job == "hybrid" else ["core"]
        lock, rows = check_core(directories[0], pairs, pairs_hash, variants)
        if job == "hybrid":
            paths.extend(check_hybrid_cache(root, lock, rows))
    else:
        source = check_native(directories[0], read_json(pairs_file)["records"], pairs_hash, job)
        check_shared(directories[1], pairs, pairs_hash, source, job)
    # Keep archives portable and prevent a changed config from including files
    # outside this checkout. Native caches live inside their result directory.
    return [str(filename.resolve().relative_to(root.resolve())) for filename in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", choices=JOB_DIRS, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paths", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        for name in JOB_DIRS[args.job]:
            directory = args.root / name
            print(f"{name}: tồn tại={directory.exists()}")
            files = set(directory.glob("*.decisions.jsonl"))
            files.update(directory / name for name in ("decisions.jsonl", "mappings.jsonl", "witnesses.jsonl")
                         if (directory / name).exists())
            for filename in sorted(files):
                with filename.open() as stream:
                    print(f"  {filename.name}: {sum(1 for _ in stream)} dòng")
    try:
        paths = package_paths(args.root, args.job, args.pairs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if args.status:
            print(f"CHƯA ĐỦ ĐIỀU KIỆN BÀN GIAO: {exc}")
            return
        parser.exit(2, f"CHƯA ĐỦ ĐIỀU KIỆN BÀN GIAO: {exc}\n")
    print("\n".join(paths) if args.paths else "ARTIFACT PASS: đủ record và bằng chứng theo từng job")


if __name__ == "__main__":
    main()
