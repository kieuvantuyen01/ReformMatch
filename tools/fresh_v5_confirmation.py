#!/usr/bin/env python3
"""Finish the existing v5 study without changing its evaluated source.

This orchestration tool deliberately lives outside src/experiments/scripts/tests,
the directories hashed by the locked evaluator. All evaluation uses its existing
CLI, resource limits, budget ledger and single-confirmation registry.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from threading import Event
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROTOCOL = ROOT / "configs/equiceval_fresh_study_v5.json"
SOURCE = "340a47dafb5fe2357eb4a0e4ec5d9fdcd8761f7ebfcf60351f8a61c9767a30ff"
ARCHIVE = ROOT / "data/results/fresh_v5_development_20261115"
REVIEW_FILES = ("reference_reviewer1.json", "reference_reviewer2.json", "reference_adjudication.json")
METHOD_NAMES = {
    "g0_p0": "Tìm kiếm và kiểm tra cơ sở", "g1_p0": "Chỉ mở rộng tìm ánh xạ",
    "g0_p1": "Chỉ mở rộng kiểm tra", "g1_p1_fixed_no_feedback": "Mở rộng cả hai, thứ tự cố định",
    "g1_p1_graph_no_feedback": "Ưu tiên theo đồ thị", "g1_p1_fixed_feedback": "Dùng lại phản ví dụ",
    "g1_p1_graph_feedback": "Core", "hybrid_gpt_oss": "Hybrid", "llm_gpt_oss": "LLM đề xuất trực tiếp",
    "equivamap_proposals_p1": "EquivaMap: mapping qua P1", "sover_proposals_p1": "SOVER: mapping qua P1",
    "orsmt_mappings_p1": "ORSMT: căn chỉnh qua P1", "equivamap_native": "EquivaMap native",
    "sover_native": "SOVER native", "orsmt_native": "ORSMT native",
    "sover_full_ir_linear_p1": "Prompt đầy đủ, tuyến tính", "sover_affine_full_ir_p1": "Prompt đầy đủ, affine",
    "exact_match": "So khớp trực tiếp", "canonical_match": "So khớp sau chuẩn hóa",
    "naive_containment": "Bao hàm theo cùng tên biến", "refai_ahmed_reimplementation": "Tái triển khai Refai–Ahmed",
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write(path, value):
    from src.experiment.fresh.workflow import write as atomic_write
    atomic_write(path, value)


def bind_protocol():
    from src.experiment.fresh import config, workflow, collection
    config.PROTOCOL = workflow.PROTOCOL = collection.PROTOCOL = PROTOCOL
    return workflow


def require_source(study, *, allow_invalidated=False):
    workflow = bind_protocol()
    if workflow.source_hash() != SOURCE:
        raise ValueError("Mã phương pháp khác bản v5 đã kiểm chứng; không mở thêm vòng cải tiến.")
    workflow.verify_data(study)
    if (study / "invalidated.json").exists() and not allow_invalidated:
        raise ValueError("Study đã có thông báo chứng nhận sai.")
    return workflow


def build_plan(study):
    """The fixed matrix; no outcome-dependent selection or paid-method omission."""
    from src.experiment.fresh.config import CORE
    from src.experiment.fresh.campaign import COMPARISON_METHODS
    settings = read(PROTOCOL)
    core = list(CORE)
    checkers = core + settings["baselines"]["internal"]
    comparisons = sorted(COMPARISON_METHODS)
    specs = [
        ("natural_discovery", "natural", "discovery", comparisons, 120),
        ("natural_supplied", "natural", "supplied", checkers, 30),
        ("controlled_supplied", "test", "supplied", checkers, 30),
        ("controlled_discovery", "test", "discovery", core, 30),
        ("boundary", "boundary", "supplied", core, 30),
        *((f"sensitivity_{s}", "sensitivity", "discovery", core, s) for s in (5, 30, 120)),
        ("controlled_comparison", "controlled_comparison", "discovery", comparisons, 120),
    ]
    groups = []
    for name, split, task, methods, seconds in specs:
        filename = ("natural_tasks" if split == "natural" else split) + ".json"
        rows = read(study / filename)["records"]
        if split == "test" and task == "discovery":
            rows = [r for r in rows if r["gold"].get("discovery_positive") is True]
        ids = [r["record_id"] for r in rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Cohort rỗng hoặc trùng ID: " + name)
        groups.append(dict(id=name, split=split, task=task, methods=methods, seconds=seconds,
                           records=len(ids), bases=len({r["ancestor_id"] for r in rows}),
                           cohort_ids_sha256=digest(ids), input_file=filename,
                           input_sha256=sha(study / filename), decisions=len(ids) * len(methods),
                           shard_sizes=[len(ids[i::3]) for i in range(3)]))
    expected = {"natural_discovery": 48, "natural_supplied": 48, "controlled_supplied": 528,
                "controlled_discovery": 264, "boundary": 48, "controlled_comparison": 264,
                **{f"sensitivity_{s}": 48 for s in (5, 30, 120)}}
    if any(g["records"] != expected[g["id"]] for g in groups):
        raise ValueError("Số cặp khác thiết kế v5 đã chuẩn bị.")
    return dict(version="fresh-v5-confirmation-schedule-v1", source=SOURCE,
                protocol_sha256=sha(PROTOCOL), shards=3, threads=1, memory_mb=4096,
                primary=settings["primary"], budget_usd=settings["budget_usd"], groups=groups,
                total_decisions=sum(g["decisions"] for g in groups),
                sensitivity_interpretation="Descriptive budget study; 48 pairs from six bases.")


def verify_development(study):
    report = read(study / "development_validation.json")
    if report.get("source") != SOURCE or not all(report.get(k) is True for k in (
        "passed", "ready_to_freeze", "core_discovery_ablation_complete", "internal_classification_complete"
    )) or report.get("identity_certified") != 8:
        raise ValueError("Development chưa đủ hoặc khác source.")
    for item in report["inputs"]:
        for name in ("manifest", "decisions", "summary"):
            if sha(study / item["path"] / (name + ".json")) != item[name + "_sha256"]:
                raise ValueError("Bảng development đã thay đổi: " + item["path"])
    threshold = read(study / "ra_threshold.json")
    if threshold.get("source") != SOURCE or threshold.get("development_sha256") != sha(study / "development.json"):
        raise ValueError("Ngưỡng Refai–Ahmed không khớp development.")
    registry = read(ROOT / read(PROTOCOL)["evaluation"]["round_ledger"])
    if len(registry["rounds"]) != 4 or registry["rounds"][-1]["source"] != SOURCE:
        raise ValueError("Bốn phiên bản đã kiểm chứng không khớp sổ vòng chạy.")
    return {"source_versions": 4, "identity": 8, "tables_verified": len(report["inputs"])}


def verify_archive():
    for name, expected in read(ARCHIVE / "checksums.json").items():
        if sha(ARCHIVE / name) != expected:
            raise ValueError("Artifact lưu trữ đã thay đổi: " + name)
    receipt = read(ARCHIVE / "archive_receipt.json")
    archive = ARCHIVE / "study_and_logs.tar.gz"
    if sha(archive) != receipt["sha256"] or archive.stat().st_size != receipt["bytes"]:
        raise ValueError("Archive development không khớp receipt.")
    return {"sha256": receipt["sha256"], "files": receipt["files"]}


def verify_method_fixtures(study):
    fixture = read(study / "method_fixtures.json")
    if fixture.get("passed") is not True or fixture.get("source") != SOURCE or sha(study / fixture["junit"]) != fixture["junit_sha256"]:
        raise ValueError("Fixture phương pháp thiếu hoặc đã đổi.")
    suites = list(ET.parse(study / fixture["junit"]).getroot().iter("testsuite"))
    if not suites or any(int(s.get(k, 0)) for s in suites for k in ("errors", "failures", "skipped")):
        raise ValueError("Fixture bắt buộc có lỗi hoặc bị bỏ qua.")
    return {"tests": sum(int(s.get("tests", 0)) for s in suites)}


def verify_baselines():
    from src.experiment.fresh.baselines import check_upstream
    from src.experiment.fresh.external import check_sover
    from src.experiment.fresh.recent_baselines import check_orsmt
    return dict(equivamap=check_upstream(), sover=check_sover(), orsmt=check_orsmt())


def verify_budget(study):
    from src.experiment.fresh.collection import budget_status
    result = budget_status(study)
    caps = read(PROTOCOL)["budget_usd"]
    if not result["reconciled"] or Decimal(result["cost_upper_usd"]) > Decimal(str(caps["total"])):
        raise ValueError("Chi phí chưa đối soát hoặc đã vượt trần tổng.")
    phases = {}
    for row in read(study / "budget.json")["requests"].values():
        phase = row["phase"]
        phases[phase] = phases.get(phase, Decimal(0)) + Decimal(str(
            row["actual_usd"] if row["status"] == "settled" else row["reserved_usd"]))
    if any(amount > Decimal(str(caps[phase])) for phase, amount in phases.items() if phase in caps):
        raise ValueError("Chi phí đã vượt hạn mức thành phần.")
    result["phase_upper_usd"] = {k: str(v) for k, v in phases.items()}
    return result


def verify_runtime(study):
    from src.experiment.fresh.supplement import execution_environment
    development = read(study / "development_validation.json")
    comparison = next(i for i in development["inputs"] if "comparison" in i["path"])
    expected = read(study / comparison["path"] / "manifest.json")["runtime"]
    actual = execution_environment()
    if actual != expected:
        raise ValueError("Máy hiện tại khác môi trường development trên VM; chạy chính thức trên VM đã chốt.")
    import psutil
    if psutil.virtual_memory().total < (3 * 4096 + 1024) * 1024**2:
        raise ValueError("Cần ít nhất 13 GB RAM cho ba tác vụ và tiến trình điều phối.")
    return actual


def reconcile_bounds(study, out):
    from src.experiment.fresh.collection import budget_status
    current = budget_status(study)
    if not current.get("history_preserved", True):
        raise ValueError("Ledger thiếu hoặc đổi request lịch sử; giữ nguyên để đối soát.")
    if not current["reconciled"]:
        # Apply the existing v5 bounded-unknown policy after an interrupted call.
        # This does not settle usage, erase a reservation or change actual cost.
        run_command(study, out, "close_cost_bounds", ["close-cost-bounds"])
    return verify_budget(study)


def preflight(study):
    workflow = bind_protocol()
    from src.experiment.fresh.collection import check_reference_reviews, validate_pricing
    checks = {}
    functions = dict(source_and_data=lambda: require_source(study), archive=verify_archive,
                     development=lambda: verify_development(study),
                     method_fixtures=lambda: verify_method_fixtures(study), baselines=verify_baselines,
                     pricing=lambda: validate_pricing(study), budget=lambda: verify_budget(study),
                     references=lambda: check_reference_reviews(study), runtime=lambda: verify_runtime(study))
    for name, function in functions.items():
        try:
            value = function()
            checks[name] = {"passed": True, "details": None if value is workflow else value}
        except (ValueError, RuntimeError, OSError, KeyError, ET.ParseError, subprocess.SubprocessError) as exc:
            checks[name] = {"passed": False, "reason": str(exc)}
    return dict(checked_utc=datetime.now(timezone.utc).isoformat(), checks=checks,
                ready_to_freeze=all(c["passed"] for c in checks.values()),
                freeze_present=(study / "freeze.json").exists(),
                raw_outputs=len(list((study / "natural_raw").glob("*.json"))) - len(list((study / "natural_raw").glob("*.dispatch.json"))))


def import_reviews(study, folder):
    """Validate completed human forms against the same references before copying."""
    from src.experiment.fresh.collection import check_reference_reviews
    require_source(study)
    if (study / "freeze.json").exists():
        raise ValueError("Phiếu reference đã khóa.")
    packets = read(folder / "reference_packets.json")
    expected = {r["ancestor_id"]: (r["text"], r["reference_ir"]) for r in read(study / "natural_tasks.json")["records"]}
    if len(packets) != len(expected) or {r["ancestor_id"]: (r["text"], r["reference_ir"]) for r in packets} != expected:
        raise ValueError("Phiếu rà không thuộc đúng 24 reference đã chọn.")
    with tempfile.TemporaryDirectory(prefix="equiceval-review-") as temp:
        target = Path(temp)
        for name in ("natural_tasks.json", "reviewer_roster.json"):
            write(target / name, read(study / name))
        for name in REVIEW_FILES:
            write(target / name, read(folder / name))
        check_reference_reviews(target)
    for name in REVIEW_FILES:
        previous = read(study / name)
        if previous != read(folder / name) and any(r.get("status") is not None for r in previous):
            raise ValueError("Đã có phiếu hoàn thành khác; cần đối chiếu trước khi thay.")
    for name in REVIEW_FILES:
        write(study / name, read(folder / name))
    return {"complete": True, "files": {n: sha(study / n) for n in REVIEW_FILES}}


def save_plan(study, out):
    require_source(study)
    plan = build_plan(study)
    target = out / "plan.json"
    if target.exists() and read(target) != plan:
        raise ValueError("Lịch chạy đã lưu khác dữ liệu/cấu hình; giữ nguyên để đối chiếu.")
    write(target, plan)
    return plan


def terminate_tree(process):
    import psutil
    try:
        parent = psutil.Process(process.pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for child in reversed(processes):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(processes, timeout=3)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=3)


def run_command(study, out, label, parts, *, timeout=600, stop=None):
    command = [sys.executable, str(ROOT / "experiments/fresh_equiceval.py"),
               "--protocol", str(PROTOCOL), "--study", str(study), *map(str, parts)]
    log_path = out / "logs" / (label + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with log_path.open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        started = time.monotonic()
        try:
            while process.poll() is None:
                if stop is not None and stop.is_set():
                    raise RuntimeError("Một shard khác thất bại; dừng các shard đang chạy.")
                if time.monotonic() - started > timeout:
                    raise TimeoutError("Hết thời gian điều phối: " + label)
                time.sleep(0.2)
            if process.returncode:
                raise RuntimeError(f"{label} thất bại; xem {log_path}")
        except BaseException:
            if stop is not None:
                stop.set()
            terminate_tree(process)
            process.wait()
            raise


def freeze(study, out):
    workflow = require_source(study)
    save_plan(study, out)
    checks = preflight(study)
    write(out / "preflight.json", checks)
    if not checks["ready_to_freeze"]:
        raise ValueError("Chưa đủ điều kiện khóa: " + ", ".join(k for k, v in checks["checks"].items() if not v["passed"]))
    if (study / "freeze.json").exists():
        workflow.require_freeze(study)
        return
    # Old fixture paths are absolute VM paths. Recreate these synthetic fixtures
    # in the actual Git checkout; never edit the archived fixture manifests.
    fixture = study / "confirmation_baseline_fixtures"
    if not (fixture / "validation.json").exists():
        if fixture.exists() and any(fixture.iterdir()):
            fixture.rename(study / ("interrupted_confirmation_fixtures_" + str(time.time_ns())))
        run_command(study, out, "baseline_fixtures", ["baseline-fixtures", "--out", fixture])
    run_command(study, out, "freeze", ["freeze", "--baseline-fixture", fixture / "validation.json"])


def collect(study, out):
    workflow = require_source(study)
    workflow.require_freeze(study)
    verify_runtime(study)
    reconcile_bounds(study, out)
    run_command(study, out, "collect", ["collect"], timeout=24 * 3600)
    reconcile_bounds(study, out)
    run_command(study, out, "export", ["export-collected"])


def run_group(study, out, group):
    destination = out / group["id"]
    stop = Event()

    def shard(index):
        target = destination / f"part{index}"
        # Include the separately budgeted independent audit and import overhead.
        timeout = 600 + group["shard_sizes"][index] * len(group["methods"]) * (group["seconds"] + 65 + 15)
        run_command(study, out, f"{group['id']}_part{index}", [
            "run", "--out", target, "--split", group["split"], "--task", group["task"],
            "--methods", ",".join(group["methods"]), "--seconds", group["seconds"],
            "--shard-count", 3, "--shard-index", index], timeout=timeout, stop=stop)
        return target

    with ThreadPoolExecutor(max_workers=3) as workers:
        futures = [workers.submit(shard, i) for i in range(3)]
        try:
            parts = [f.result() for f in futures]
        except BaseException:
            stop.set()
            raise
    merged = destination / "merged"
    if not (merged / "completion.json").exists():
        if merged.exists() and any(merged.iterdir()):
            # Only derived merge files move; raw shards/checkpoints stay put.
            merged.rename(destination / ("interrupted_merge_" + str(time.time_ns())))
        run_command(study, out, group["id"] + "_merge", ["merge-shards", "--runs", *parts, "--out", merged])
    run_command(study, out, group["id"] + "_analyze", ["analyze", "--run", merged], timeout=24 * 3600)


def evaluate(study, out):
    workflow = require_source(study)
    workflow.require_freeze(study)
    verify_runtime(study)
    reconcile_bounds(study, out)
    plan = save_plan(study, out)
    # Validation fails before *any* run if independent labels are incomplete.
    run_command(study, out, "validate_annotations", ["validate-annotations"])
    for group in plan["groups"]:
        print("RUN", group["id"], flush=True)
        run_group(study, out, group)
    return report(study, out)


def validate_group(study, out, group):
    workflow = bind_protocol()
    directory = out / group["id"] / "merged"
    lock, completion = read(directory / "manifest.json"), read(directory / "completion.json")
    if (directory / "invalidated.json").exists():
        raise ValueError("Bảng đã bị vô hiệu hóa.")
    workflow.validate_run_inputs(study, lock)
    if (lock["source"] != SOURCE or lock["split"] != group["split"] or lock["task"] != group["task"]
            or lock["seconds"] != group["seconds"] or lock["methods"] != group["methods"]
            or lock["shard"] != [1, 0] or len(lock["records"]) != group["records"]
            or digest(lock["records"]) != group["cohort_ids_sha256"]):
        raise ValueError("Bảng khác lịch chạy đã chốt.")
    if (completion.get("completed") is not True or completion["manifest_sha256"] != sha(directory / "manifest.json")
            or completion["decisions_sha256"] != sha(directory / "decisions.json")):
        raise ValueError("Bảng thiếu hoặc đã thay đổi.")
    decisions = read(directory / "decisions.json")
    expected = {(i, m) for i in lock["records"] for m in group["methods"]}
    if len(decisions) != len(expected) or {(d["record_id"], d["method"]) for d in decisions} != expected:
        raise ValueError("Thiếu, trùng hoặc thừa quyết định.")
    records = {r["record_id"]: r for r in read(study / (group["split"] + ".json"))["records"]}
    exact = []
    for decision in decisions:
        workflow.validate_checkpoint(decision, decision["record_id"], decision["method"], lock)
        if decision["evidence_type"] == "exact" and decision["verdict"] in {"certified", "disproved"}:
            audit = (decision.get("independent_audit") or {}).get("value") or {}
            if (audit.get("replay") is not True or audit.get("oracle", {}).get("label")
                    is not (decision["verdict"] == "certified")):
                raise ValueError("Thiếu kiểm tra oracle độc lập cho quyết định exact.")
            exact.append((records[decision["record_id"]], decision))
    from src.experiment.fresh.collection import attach_gold
    from src.experiment.fresh.analysis import summarize
    labelled = attach_gold(list(records.values()), study, required=group["split"] == "natural")
    selected = [r for r in labelled if r["record_id"] in set(lock["records"])]
    metrics = summarize(selected, decisions, group["task"])
    for value in metrics.values():
        if value["evidence_type"] == "exact" and (value["fp"] or value["fn_decided"]):
            raise ValueError("Quyết định exact mâu thuẫn nhãn độc lập.")
    return {"complete": True, "decisions": len(decisions), "metrics": metrics,
            "manifest_sha256": sha(directory / "manifest.json"), "decisions_sha256": sha(directory / "decisions.json")}, exact, selected, decisions


def replay_all(exact):
    from src.experiment.fresh.verification import replay_proof
    from src.utils.solver_wrapper import QueryBudget, UnifiedSolver
    seen, legacy, warmup = set(), [], []

    def forbidden(*args, **kwargs):
        raise AssertionError("Solver/network call during certificate replay")

    def check(record, decision):
        key = digest([record["reference_ir"], record["candidate_ir"], decision["proof"]])
        if key in seen:
            return
        if not replay_proof(record["reference_ir"], record["candidate_ir"], decision["proof"]):
            raise ValueError("Replay thất bại: " + decision["record_id"])
        seen.add(key)

    def guards(stack):
        for target in (patch.object(QueryBudget, "solve", forbidden), patch.object(UnifiedSolver, "solve", forbidden),
                       patch("socket.create_connection", forbidden), patch("socket.socket.connect", forbidden),
                       patch("subprocess.Popen", forbidden)):
            stack.enter_context(target)

    with ExitStack() as stack:
        guards(stack)
        for record, decision in exact:
            if decision["proof"].get("kind") == "p0":
                legacy.append((record, decision))
            else:
                check(record, decision)
    new_p1_unique = len(seen)
    if legacy:
        original = UnifiedSolver.solve

        def count(*args, **kwargs):
            warmup.append(1)
            return original(*args, **kwargs)

        with patch.object(UnifiedSolver, "solve", count):
            __import__("src.experiment.fresh.method")
        with ExitStack() as stack:
            guards(stack)
            for record, decision in legacy:
                check(record, decision)
    return dict(passed=True, exact_decisions=len(exact), unique_inputs=len(seen), new_p1_unique=new_p1_unique,
                new_p1_solver_and_network="disabled", legacy_initialization_solver_calls=len(warmup),
                legacy_checker_solver_and_network="disabled", independent_oracle_records_verified=len(exact))


def report(study, out):
    plan = save_plan(study, out)
    state = preflight(study)
    result = dict(version="fresh-v5-completion-report-v1", preflight=state, groups={},
                  orchestrator_sha256=sha(Path(__file__)),
                  evidence_complete=False, superiority_confirmed=False)
    exact, primary_inputs = [], None
    result["secondary"] = {}
    for group in plan["groups"]:
        try:
            value, proofs, records, decisions = validate_group(study, out, group)
            result["groups"][group["id"]] = value
            exact.extend(proofs)
            if group["id"] == "natural_discovery":
                primary_inputs = records, decisions
            if group["id"] in {"natural_discovery", "controlled_comparison", "controlled_discovery"}:
                from src.experiment.fresh.analysis import paired_bootstrap, label_for
                cohort = "natural" if group["split"] == "natural" else "controlled"
                if len({r["ancestor_id"] for r in records if label_for(r, "discovery") is True}) >= 2:
                    full, control = ("hybrid_gpt_oss", "g1_p1_graph_feedback") if group["seconds"] == 120 else (
                        "g1_p1_graph_feedback", "g1_p1_fixed_no_feedback")
                    contrast = paired_bootstrap(records, decisions, full=full, control=control,
                        repeats=10000, seed=read(PROTOCOL)["seed"], cohorts=(cohort,))
                    contrast["exploratory"] = True
                    result["secondary"][group["id"]] = contrast
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            result["groups"][group["id"]] = {"complete": False, "reason": str(exc)}
    if all(g["complete"] for g in result["groups"].values()) and state["ready_to_freeze"]:
        try:
            result["replay"] = replay_all(exact)
            from src.experiment.fresh.campaign import familywise_comparison
            result["primary"] = familywise_comparison(*primary_inputs, read(PROTOCOL), cohorts=("natural",))
            result["evidence_complete"] = True
            result["superiority_confirmed"] = result["primary"].get("clear_improvement") is True
        except (ValueError, AssertionError, RuntimeError) as exc:
            result["validation_error"] = str(exc)
    write(out / "completion_report.json", result)
    write(out / "preflight.json", state)
    names = {"source_and_data": "Mã phương pháp và dữ liệu", "archive": "Bản lưu development",
             "development": "Bốn bảng development", "method_fixtures": "Kiểm tra phương pháp",
             "baselines": "Phiên bản baseline", "pricing": "Model và giá đã chốt",
             "budget": "Đối soát chi phí", "references": "Sơn/Hoàng rà reference",
             "runtime": "Môi trường chạy trên VM"}
    titles = {"natural_discovery": "LLM: tự tìm ánh xạ", "natural_supplied": "LLM: kiểm tra ánh xạ",
              "controlled_supplied": "Controlled: kiểm tra ánh xạ", "controlled_discovery": "Controlled: tự tìm ánh xạ",
              "boundary": "Ca biên", "controlled_comparison": "Controlled: so sánh các phương pháp",
              **{f"sensitivity_{s}": f"Khảo sát ngân sách {s} giây" for s in (5, 30, 120)}}
    lines = ["# EquiCEval v5 — tiến độ thực nghiệm", "",
             "Đã hoàn tất bằng chứng." if result["evidence_complete"] else "Chưa hoàn tất thực nghiệm; chưa có kết luận test mới.", "",
             "## Điều kiện trước chạy", "", "| Điều kiện | Trạng thái |", "|---|---|"]
    for name, check in state["checks"].items():
        reason = "Hai phiếu rà chưa đạt kiểm tra; xem preflight.json." if name == "references" and not check["passed"] else check.get("reason")
        lines.append(f"| {names[name]} | {'Đạt' if check['passed'] else reason} |")
    lines += ["", "## Lịch chạy cố định", "", "| Nhóm | Cặp / bài gốc | Phương pháp | Giây/cặp | Quyết định | Hoàn tất |", "|---|---:|---:|---:|---:|---|"]
    for group in plan["groups"]:
        complete = result["groups"][group["id"]]["complete"]
        lines.append(f"| {titles[group['id']]} | {group['records']} / {group['bases']} | {len(group['methods'])} | {group['seconds']} | {group['decisions']} | {'Có' if complete else 'Chưa'} |")
    lines += ["", "Tổng: **12.960 quyết định**, chia ba shard cố định cho mỗi nhóm.",
              "48 cặp khảo sát thời gian thuộc sáu bài gốc; phân tích mô tả theo bài gốc.", "",
              "Native và mapping/P1 được báo riêng. ORSMT/P1 chỉ là căn chỉnh biến.",
              "Recall/FPR/FAR của ánh xạ cho trước và độ phủ tự tìm ánh xạ là hai nhiệm vụ riêng.", "",
              "Số liệu từng phương pháp, phạm vi ngữ nghĩa, Hybrid/Core-120, telemetry và chi phí nằm trong completion_report.json."]
    if "primary" in result:
        lines += ["", "## So sánh chính trên đầu ra LLM mới", "",
                  "| Đối chứng qua P1 | Core tăng, điểm % | CI điều chỉnh | Đạt ngưỡng |", "|---|---:|---|---|"]
        for name, effect in result["primary"].get("comparisons", {}).items():
            low, high = effect["adjusted_ci"]
            lines.append(f"| {METHOD_NAMES[name]} | {100*effect['difference']:.2f} | [{100*low:.2f}; {100*high:.2f}] | {'Có' if effect['clear_improvement'] else 'Chưa'} |")
        if result["primary"].get("status") != "estimated":
            lines.append("Chưa đủ bài gốc có nhãn dương để ước lượng chênh lệch.")
    for group_id, group_result in result["groups"].items():
        if not group_result["complete"]:
            continue
        lines += ["", "## " + titles[group_id]]

        def percent(value):
            if isinstance(value, dict):
                value = value["value"]
            return "—" if value is None else f"{100*value:.2f}%"

        for kind, heading in (("exact", "Qua bộ kiểm tra chung"), ("native", "Theo tiêu chí gốc của công cụ"),
                              ("heuristic", "Dự đoán từ cấu trúc, không dùng ánh xạ cho trước")):
            rows = [(m, v) for m, v in group_result["metrics"].items() if v["evidence_type"] == kind]
            if not rows:
                continue
            lines += ["", "### " + heading, ""]
            discovery = next(g["task"] for g in plan["groups"] if g["id"] == group_id) == "discovery"
            if discovery:
                lines += ["| Phương pháp | Chấp nhận / toàn bộ đầu vào | Độ phủ theo bài gốc dương | Bài gốc dương | Có nhãn / toàn bộ |", "|---|---:|---:|---:|---:|"]
                for method, metric in rows:
                    numerator = metric["outcomes"].get("certified", 0)
                    labelled = metric["label_coverage"]["numerator"]
                    lines.append(f"| {METHOD_NAMES[method]} | {numerator}/{metric['n']} | {percent(metric['certified_positive_coverage'])} | {metric['positive_bases']} | {labelled}/{metric['n']} |")
            else:
                lines += ["| Phương pháp | Recall | FPR | FAR | Có kết luận trong lớp có nhãn |", "|---|---:|---:|---:|---:|"]
                for method, metric in rows:
                    lines.append("| " + " | ".join([METHOD_NAMES[method], *(percent(metric[k]) for k in ("recall", "fpr", "far", "decision_coverage"))]) + " |")
        lines += ["", "Các trường hợp chưa có nhãn và chưa kết luận được giữ riêng trong JSON."]
    if "validation_error" in result:
        lines += ["", "Kiểm tra bằng chứng thất bại: " + result["validation_error"]]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    return result


def bundle(study, out):
    """Snapshot raw inputs/results together; hash every member before and after."""
    import io
    require_source(study, allow_invalidated=True)
    suspended = (study / "invalidated.json").exists()
    if not suspended:
        report(study, out)
    elif not (out / "completion_report.json").exists():
        write(out / "completion_report.json", {"evidence_complete": False, "claims_suspended": True})
    for directory in (study, out):
        if not directory.is_relative_to(ROOT) or directory == ROOT:
            raise ValueError("Thư mục artifact cần nằm trong checkout.")
    if study == out or study in out.parents or out in study.parents:
        raise ValueError("Study và thư mục confirmation cần nằm riêng để đóng gói.")
    ledger = ROOT / read(PROTOCOL)["evaluation"]["round_ledger"]
    files = sorted({p for folder in (study, out) for p in folder.rglob("*")
                    if p.is_file() and not p.name.endswith(".lock")} | {ledger})
    if any(p.is_symlink() for p in files):
        raise ValueError("Artifact có symlink; đối chiếu trước khi đóng gói.")
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    manifest = dict(version="fresh-v5-confirmation-bundle-v1", source=SOURCE,
                    execution_root=str(ROOT), files=hashes,
                    claims_suspended=suspended,
                    completion_report_sha256=sha(out / "completion_report.json"))
    destination = out.parent / (out.name + "_bundle.tar.gz")
    temp = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        with tarfile.open(temp, "w:gz", dereference=False) as archive:
            for path in files:
                archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
            body = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
            info = tarfile.TarInfo("confirmation_bundle_manifest.json")
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
        if any(sha(ROOT / name) != expected for name, expected in hashes.items()):
            raise ValueError("Artifact thay đổi khi đóng gói; giữ nguyên dữ liệu và thử lại khi runner đã dừng.")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)
    receipt = dict(archive=str(destination.relative_to(ROOT)), bytes=destination.stat().st_size,
                   sha256=sha(destination), files=len(files), source=SOURCE, claims_suspended=suspended)
    write(destination.with_suffix(".receipt.json"), receipt)
    return receipt


def verify_bundle(path):
    """Verify downloaded bytes and every raw member without extracting anything."""
    receipt = read(path.with_suffix(".receipt.json"))
    if sha(path) != receipt["sha256"] or path.stat().st_size != receipt["bytes"] or receipt["source"] != SOURCE:
        raise ValueError("Archive tải về không khớp receipt.")
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)) or any(not m.isfile() for m in members):
            raise ValueError("Archive có thành viên trùng hoặc không phải file.")
        manifest = json.load(archive.extractfile("confirmation_bundle_manifest.json"))
        if (manifest.get("version") != "fresh-v5-confirmation-bundle-v1" or manifest.get("source") != SOURCE
                or set(names) != set(manifest["files"]) | {"confirmation_bundle_manifest.json"}
                or len(manifest["files"]) != receipt["files"]):
            raise ValueError("Manifest archive không khớp.")
        for name, expected in manifest["files"].items():
            value = hashlib.sha256()
            stream = archive.extractfile(name)
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(block)
            if value.hexdigest() != expected:
                raise ValueError("File archive không khớp: " + name)
    return {"verified": True, "files": receipt["files"], "sha256": receipt["sha256"]}


@contextmanager
def coordinator_lock(study):
    # One coordinator per study, even if another process chooses a different out.
    with (study / ".confirmation_coordinator.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Đã có tiến trình điều phối study này.") from exc
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "output/fresh_equiceval_v5")
    parser.add_argument("--out", type=Path, default=ROOT / "output/fresh_equiceval_v5_confirmation")
    parser.add_argument("--reviews", type=Path, default=ROOT / "data/reviews/bench4opt_v4_20261115")
    parser.add_argument("--archive", type=Path, help="Downloaded archive for verify-bundle")
    parser.add_argument("command", choices=("prepare", "status", "import-reviews", "freeze", "collect", "evaluate", "report", "bundle", "verify-bundle"))
    args = parser.parse_args()
    study, out = args.study.resolve(), args.out.resolve()
    bind_protocol()
    try:
        with ExitStack() as stack:
            if args.command not in {"status", "verify-bundle"}:
                stack.enter_context(coordinator_lock(study))
            if args.command == "status":
                result = preflight(study)
            elif args.command == "import-reviews":
                result = import_reviews(study, args.reviews.resolve())
            elif args.command == "freeze":
                freeze(study, out)
                result = {"frozen": True}
            elif args.command == "collect":
                collect(study, out)
                result = {"outputs": 48, "next": "Sơn/Hoàng gán nhãn độc lập, rồi evaluate."}
            elif args.command == "evaluate":
                result = evaluate(study, out)
            elif args.command == "bundle":
                result = bundle(study, out)
            elif args.command == "verify-bundle":
                if args.archive is None:
                    raise ValueError("Cần --archive để kiểm tra bản tải về.")
                result = verify_bundle(args.archive.resolve())
            else:
                result = report(study, out)
        print(json.dumps({k: v for k, v in result.items() if k != "groups"}, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError, KeyError, tarfile.TarError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
