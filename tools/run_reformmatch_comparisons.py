"""Run the frozen, CPU-only ReformMatch comparisons and retain every proposed map."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from fractions import Fraction
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval import affine_objective
from src.equiceval.replay import digest
from src.experiment.fresh import design, exact, method, recent_baselines, verification, workflow
from src.experiment.fresh.deadlines import PhaseTimeout, deadline
from src.utils.solver_wrapper import QueryBudget
from tools import fresh_v5_supplied_orsmt, fresh_v6_verifier, reformmatch_structure
from tools.reformmatch_next import data as oracle, integrated, verifier
from tools.reformmatch_next.integrated import check_affine, objective_context
from tools.reformmatch_structural import study
from tools.run_region_comparison import bench4opt
from tools.run_vm_phase2a import ROOT, V8_ROOT, file_sha256, stamp, write_json

SEED = 20261208
ARM_SETS = {
    "equiva": ("struct_affine", "orsmt_affine", "struct_order", "orsmt_order"),
    "bench_discovery": ("struct_affine", "orsmt_affine"),
    "controlled": ("struct_affine", "orsmt_affine"),
    "bench_supplied": ("original", "rational_affine", "orsmt_region_affine", "orsmt_order"),
    "new_supplied": ("original", "rational_affine", "orsmt_region_affine", "orsmt_order"),
    "auxiliary": ("struct_affine",),
}
SECONDS = dict(equiva=10, bench_discovery=120, controlled=120,
               bench_supplied=30, new_supplied=30, auxiliary=120)
INTEGRATED_ARMS = {
    "equiva": ("struct_affine", "orsmt_affine"),
    "bench_discovery": ("struct_affine", "index_affine", "orsmt_affine"),
    "controlled": ("struct_affine", "index_affine", "orsmt_affine"),
    "bench_supplied": ("integrated", "original", "orsmt_region_affine"),
    "new_supplied": ("integrated", "original", "orsmt_region_affine"),
    "controlled_supplied": ("integrated", "original"),
    "auxiliary": ("struct_affine",),
}
SUPPLEMENT_ARMS = {
    "equiva": ("index_affine", "index_order"),
    "controlled_supplied": ("orsmt_region_affine",),
}
SUPPLIED_RECHECK_ARMS = {panel: ("integrated", "orsmt_region_affine")
                        for panel in ("controlled_supplied", "bench_supplied", "new_supplied")}
RECHECK_SOURCES = ("src/experiment/fresh/exact.py", "tools/fresh_v6_verifier.py",
                   "tools/reformmatch_next/integrated.py")
SECONDS["controlled_supplied"] = 30


def read(path):
    return json.loads(path.read_bytes())


def rename_candidate(ir, record_id):
    renamed = deepcopy(ir)
    names = {n: "q" + sha256(f"eq_opaque:{record_id}:{n}".encode()).hexdigest()[:16]
             for n in sorted(ir["variables"])}
    renamed["variables"] = {names[n]: v for n, v in ir["variables"].items()}
    renamed["objective_coeffs"] = {names[n]: v for n, v in ir["objective_coeffs"].items()}
    for row in renamed["constraints"]:
        row["coeffs"] = {names[n]: v for n, v in row["coeffs"].items()}
    return renamed


def new_cases():
    """Positive affine maps, region faults, and objective faults with known optima."""
    for i in range(24):
        discrete = i >= 12
        width, scale, shift = 2 + i % 6, 2 + i % 4, 1 + i
        names = ("x", "y", "z", "total") if discrete else ("x", "y")
        variables = {n: design.variable("binary" if discrete else "continuous",
                                        0, 1 if discrete else width + j)
                     for j, n in enumerate(names)}
        if discrete:
            variables["total"] = design.variable("integer", 0, i + width)
            constraints = [
                design.row(dict.fromkeys(names[:3], 1), -1, "==", "choose_one"),
                design.row({"total": 1, "y": -width, "z": -(i + width)}, 0, "==", "total_quantity"),
            ]
            costs = dict(zip(names, (0, 1 + i, 2 + i + width)))
            expressions = {n: {n: 1} for n in names}
            candidate_variables = variables
        else:
            constraints = [design.row({"x": 1, "y": j + 1}, -(width + j),
                                      name=f"capacity_{j}") for j in range(1 + i // 6)]
            costs = {"x": 1 + i, "y": 2 + i + width}
            expressions = {"x": {"x": scale}, "y": {"y": 1}}
            candidate_variables = deepcopy(variables)
            candidate_variables["x"] = design.variable("continuous", -shift, width + shift)
        mapping = design.mapping(expressions, forward=True)
        if not discrete:
            mapping["expressions"]["x"]["constant"] = str(shift)
        ancestor = f"objective-holdout:{SEED}:{i}"
        ref = design.model(variables, constraints, costs, ancestor)
        equivalent = design.pullback(ref, mapping, candidate_variables)
        equivalent["objective_coeffs"] = {
            n: str(scale * Fraction(a)) for n, a in equivalent["objective_coeffs"].items()
        }
        equivalent["objective_constant"] = str(scale * Fraction(equivalent["objective_constant"]) + shift)
        bad_region = deepcopy(equivalent)
        bad_region["variables"]["z" if discrete else "y"]["upper_bound"] = "0" if discrete else "1/2"
        bad_objective = deepcopy(equivalent)
        last = "z" if discrete else "y"
        bad_objective["objective_coeffs"][last] = str(
            Fraction(bad_objective["objective_coeffs"][last]) + Fraction(1, 100 * (i + 1)))
        for kind, candidate, label in (
            ("valid_scale_shift", equivalent, "true"),
            ("region_fault", bad_region, "false"),
            ("order_preserved_objective_fault" if discrete else "same_optimizer_objective_fault",
             bad_objective, "false"),
        ):
            check = oracle.audit_mapping(ref, candidate, mapping)
            expected_region = "false" if kind == "region_fault" else "true"
            if check["label"] is not (label == "true") or check["profile"]["feasible_projected"] != expected_region:
                raise ValueError((ancestor, kind, check))
            yield dict(record_id=f"{ancestor}:{kind}", ancestor_id=ancestor, reference_ir=ref,
                       candidate_ir=candidate, supplied_mapping=mapping, label=label, stratum=kind,
                       independent_label=check)


def ordered_proposals(ref, cand, record, state):
    from orsmt.alignment import align_variable_families

    reference, candidate = map(recent_baselines.to_orsmt, (record["reference_ir"], record["candidate_ir"]))
    alignment = align_variable_families(reference, candidate, semantic_mode="all_variables")
    state["alignment_reason"] = alignment.reason
    if alignment.available:
        try:
            mapping = recent_baselines._mapping_from_alignment(reference, candidate, alignment)
        except ValueError as error:
            state["alignment_reason"] = str(error)
        else:
            yield mapping


def audit_orsmt(reference, candidate, mapping, budget, *, order, models=None):
    from orsmt.metrics import pipeline_profile
    from orsmt.plugin import AuditReport, ORSMTPlugin
    from orsmt.verify import Verifier

    class BudgetedVerifier(Verifier):
        def _solver(self):
            self.timeout_ms = max(1, int(budget.remaining * 1000))
            return super()._solver()

    class RegionAudit(ORSMTPlugin):
        def audit_reformulation(self, reference, reformulation, *, metadata=None):
            if order:
                return super().audit_reformulation(reference, reformulation, metadata=metadata)
            records = self.verifier.region_equivalence(reference, reformulation)
            return AuditReport(tuple(records), pipeline_profile(records), metadata or {})

    if mapping["direction"] != "reference_from_candidate":
        return "unknown", []
    payload = {n: {"terms": e["coeffs"], "constant": e.get("constant", "0")}
               for n, e in mapping["expressions"].items()}
    if models is None:
        models = tuple(map(recent_baselines.to_orsmt, (reference, candidate)))
    plugin = RegionAudit()
    plugin.verifier = BudgetedVerifier(timeout_ms=max(1, int(budget.remaining * 1000)))
    report = plugin.audit_candidate_projection_payload(*models, payload=payload)
    rows = [r.to_dict() for r in report.records]
    region = fresh_v5_supplied_orsmt.region_outcome(rows)
    if not order or region == "false":
        return region, rows
    verdicts = [row["verdict"] for row in rows]
    if "REFUTED" in verdicts:
        return "false", rows
    if region == "true" and len(rows) == 3 and all(v == "CERTIFIED" for v in verdicts):
        return "true", rows
    return "unknown", rows


def discover(arm, record, seconds, config, state, unified=False):
    reference, candidate = record["reference_ir"], record["candidate_ir"]
    generator = verifier.proposals if arm.startswith("index_") else reformmatch_structure.proposals

    def proposals(ref, cand, grammar, graph, budget, max_hypotheses=None, settings=None):
        stream = (generator(ref, cand, grammar, graph, budget, max_hypotheses, settings)
                  if not arm.startswith("orsmt") else ordered_proposals(ref, cand, record, state))
        for mapping in stream:
            state["maps"].append(mapping)
            yield mapping

    if arm.endswith("affine"):
        if unified:
            decision = integrated.evaluate(record, task="discovery", budget_seconds=seconds,
                                           config=config, proposals=proposals)
        else:
            with patch.object(method, "proposals", proposals):
                decision = verifier.evaluate(record, task="discovery", budget_seconds=seconds,
                                             config=config, study=None, indexed=False)
        return {k: decision.get(k) for k in ("verdict", "reason", "proof", "replay_passed",
                                            "first_certificate_seconds", "verification_paths")}
    budget = QueryBudget(seconds)
    models = tuple(map(recent_baselines.to_orsmt, (reference, candidate)))
    ref, cand = map(ir_from_dict, (reference, candidate))
    for mapping in proposals(ref, cand, "G1", True, budget, settings=config):
        phase = getattr(budget, "proposal_phase", None)
        allowance = budget.remaining if phase is None else min(phase.remaining, budget.remaining)
        if allowance <= 0:
            continue
        try:
            with deadline(allowance):
                outcome, checks = audit_orsmt(reference, candidate, mapping, QueryBudget(allowance),
                                              order=True, models=models)
        except PhaseTimeout:
            continue
        if outcome == "true":
            return dict(verdict="certified", accepted_map=mapping, native_evidence=checks)
    return dict(verdict="unknown", reason=state.get("alignment_reason") or "no_certified_map")


def supplied(arm, record, seconds, config):
    reference, candidate, mapping = (record[k] for k in ("reference_ir", "candidate_ir", "supplied_mapping"))
    budget = QueryBudget(seconds)
    if arm in {"original", "integrated"}:
        checker = integrated if arm == "integrated" else verifier
        proof = checker.Verifier().verify(reference, candidate, mapping, budget, settings=config)
        if proof["verdict"] != "unknown" and not checker.replay(reference, candidate, proof):
            raise ValueError("Original verification failed replay")
        return {"verdict": proof["verdict"], "proof": proof}
    if arm == "rational_affine":
        evidence = fresh_v6_verifier.region_only(reference, candidate, mapping, budget, config)
        profile = evidence.get("profile", {}) if evidence else {}
        region = profile.get("feasible_projected", "unknown")
        if region != "unknown" and not fresh_v6_verifier.replay(reference, candidate, evidence):
            raise ValueError("Rational region proof failed replay")
    else:
        region, evidence = audit_orsmt(reference, candidate, mapping, budget, order=arm == "orsmt_order")
    result = dict(region=region, region_evidence=evidence)
    objective = "unknown"
    if region == "true" and arm != "orsmt_order":
        objective, proof = check_affine(reference, candidate, mapping, budget)
        result.update(objective=objective, objective_evidence=proof)
    if region == "false" or objective == "false":
        verdict = "disproved"
    elif region == "true" and (objective == "true" or arm == "orsmt_order"):
        verdict = "certified"
    else:
        verdict = "unknown"
    return dict(result, verdict=verdict)


def task(panel, arm, record, config, unified=False):
    seconds = SECONDS[panel]
    row = {k: record[k] for k in ("record_id", "ancestor_id", "condition", "label", "stratum")}
    row.update(arm=arm, input_sha256=digest([record["reference_ir"], record["candidate_ir"],
                                            record.get("supplied_mapping")]), maps=[])
    affine_objective._POOLS.clear()
    started = perf_counter()
    try:
        with deadline(seconds):
            decision = (supplied(arm, record, seconds, config)
                        if panel.endswith("supplied") else discover(arm, record, seconds, config, row, unified))
    except PhaseTimeout:
        decision = {"verdict": "unknown", "reason": "pair_time_limit"}
    except (exact.Incomplete, ValueError) as error:
        if "failed replay" in str(error):
            raise
        decision = {"verdict": "unknown", "reason": f"{type(error).__name__}: {error}"}
    row.update(decision, elapsed_seconds=perf_counter() - started)
    proof = row.get("proof")
    if not panel.endswith("supplied") and proof and row["verdict"] in ("certified", "disproved"):
        if not integrated.replay(record["reference_ir"], record["candidate_ir"], proof):
            raise ValueError(f"Discovery proof failed replay: {row['record_id']} ({arm})")
        row["replay_passed"] = True
    return row


def chunk_worker(connection, operation, args):
    import z3

    os.setsid()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    z3.set_param("parallel.enable", False)
    z3.set_param("smt.threads", 1)
    installed = recent_baselines.check_orsmt()
    connection.send("ready")
    try:
        rows = []
        with patch.object(recent_baselines, "check_orsmt", return_value=installed):
            for i, spec in enumerate(args["tasks"]):
                row = task(*spec, args["config"], args["unified"])
                maps = row.pop("maps")
                path = Path(args["path"]).parent.parent / "proposals" / f"{Path(args['path']).stem}-{i}.json.gz"
                path.parent.mkdir(parents=True, exist_ok=True)
                content = gzip.compress(json.dumps(maps, separators=(",", ":")).encode(), compresslevel=1, mtime=0)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(content)
                tmp.replace(path)
                row.update(proposal_count=len(maps), proposals_file=str(path.relative_to(path.parent.parent)),
                           proposals_sha256=sha256(content).hexdigest())
                rows.append(row)
        connection.send({"value": rows})
    except Exception as error:
        connection.send({"error": f"{type(error).__name__}: {error}"})
    finally:
        connection.close()


def chunk(tasks, config, path, frozen, unified=False):
    if path.is_file():
        cached = read(path)
        if cached["freeze_sha256"] != frozen:
            raise ValueError(f"Chunk belongs to a different design: {path}")
        return cached["rows"]
    with patch.object(workflow, "child", chunk_worker):
        result = workflow.bounded("paired_comparisons", dict(tasks=tasks, config=config, path=str(path), unified=unified),
                                  sum(SECONDS[t[0]] + 2 for t in tasks) + 10, 4096)
    if result.get("value") is None:
        if len(tasks) == 1:
            if result.get("error") not in {"worker_memory_limit", "worker_cpu_limit", "worker_wall_clock_limit"}:
                raise RuntimeError(f"Worker failed: {tasks[0][:2]} {tasks[0][2]['record_id']} {result}")
            panel, arm, record = tasks[0]
            rows = [{**{k: record[k] for k in ("record_id", "ancestor_id", "condition", "label", "stratum")},
                     "arm": arm, "verdict": "unknown", "reason": result["error"],
                     "elapsed_seconds": SECONDS[panel], "proposal_count": 0,
                     "input_sha256": digest([record["reference_ir"], record["candidate_ir"],
                                             record.get("supplied_mapping")])}]
        else:
            rows = [r for i, t in enumerate(tasks)
                    for r in chunk([t], config, path.with_name(f"{path.stem}-{i}.json"), frozen, unified)]
    else:
        rows = result["value"]
    write_json(path, dict(freeze_sha256=frozen, rows=rows))
    return rows


def records_for(panel, archive):
    if panel == "equiva":
        records = read(archive / "fresh_equiceval_v8/vm_phase2a/equivaformulation/dataset.json")["records"]
        for r in records:
            for mode in ("original_names", "renamed"):
                candidate = (r["candidate_ir"] if mode == "original_names"
                             else rename_candidate(r["candidate_ir"], r["record_id"]))
                yield dict(r, candidate_ir=candidate, condition=mode, ancestor_id=str(r["instance_id"]),
                           label=str(r["published_equivalent"]).lower(), stratum=r["suffix"])
    elif panel.startswith("bench"):
        for r in bench4opt()[0]:
            profile = r["gold"]["profile"]
            region = profile["feasible_projected"]
            label = r["gold"]["supplied_map"]
            stratum = "region_fault" if region == "false" else "objective_fault" if not label else "valid"
            row = dict(r, condition="reviewed", label=str(label).lower(), stratum=stratum)
            if panel == "bench_discovery":
                row.pop("supplied_mapping")
            yield row
    elif panel == "new_supplied":
        for r in new_cases():
            yield dict(r, condition="held_out")
    else:
        for r in read(V8_ROOT / "test/controlled.json")["records"]:
            if panel == "controlled_supplied":
                label = r["gold"]["supplied_map"]
                yield dict(r, label=str(label).lower(), stratum=r["relation"], condition="as_recorded")
                continue
            if not r["gold"]["discovery_positive"]:
                continue
            row = dict(r, label="true", stratum=r["relation"], condition="as_recorded")
            row.pop("supplied_mapping")
            if panel == "controlled":
                yield row
            elif any(v.get("is_auxiliary") for v in r["candidate_ir"]["variables"].values()):
                yield row
                cand = deepcopy(r["candidate_ir"])
                for spec in cand["variables"].values():
                    spec["is_auxiliary"] = False
                yield dict(row, condition="without_tags", candidate_ir=cand)


def aggregate(rows):
    cells = {}
    for key in sorted({(r["condition"], r["arm"]) for r in rows}):
        selected = [r for r in rows if (r["condition"], r["arm"]) == key]
        counts = Counter("/".join(r[k] for k in ("stratum", "label", "verdict")) for r in selected)
        cells["/".join(key)] = dict(pairs=len(selected), counts=dict(sorted(counts.items())),
                                    median_seconds=median(r["elapsed_seconds"] for r in selected),
                                    maps=sum(r.get("proposal_count", len(r.get("maps", []))) for r in selected))
    return cells


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=sorted(INTEGRATED_ARMS.keys() | ARM_SETS.keys()))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Run a fixture in a separate destination")
    parser.add_argument("--integrated", action="store_true", help="Run the updated shared ReformMatch verifier")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--supplement", action="store_true", help="Run the additional baseline arms")
    modes.add_argument("--recheck-supplied", action="store_true", help="Compare the corrected supplied-map verifiers")
    args = parser.parse_args()
    if (args.supplement or args.recheck_supplied) and not args.integrated:
        parser.error("Supplemental modes require --integrated")
    arm_set = (SUPPLIED_RECHECK_ARMS if args.recheck_supplied else SUPPLEMENT_ARMS if args.supplement
               else INTEGRATED_ARMS if args.integrated else ARM_SETS)
    arms = arm_set.get(args.panel)
    if arms is None:
        parser.error("Panel unavailable in the selected mode")
    config = study.settings(V8_ROOT)
    records = list(records_for(args.panel, args.archive))[:args.limit]
    receipt = args.archive / "rerun_freeze.json"
    release = read(receipt)
    # Refuse drift in the evaluation code and the inputs from the previous VM run.
    for tree in ("sources", "inputs"):
        for name, checksum in release[tree].items():
            path = ROOT / name
            if args.recheck_supplied and tree == "sources" and name in RECHECK_SOURCES:
                continue
            if path.is_file() and file_sha256(path) != checksum:
                raise ValueError(f"Changed frozen {tree}: {name}")
    design = dict(panel=args.panel, completed_source=file_sha256(receipt), runner=file_sha256(Path(__file__)),
                  config_sha256=digest(config), freeze_sha256=digest(records), limit=args.limit,
                  seconds=SECONDS[args.panel], workers=args.workers, arms=arms,
                  orsmt=recent_baselines.check_orsmt(), seed=SEED,
                  packages={n: version(n) for n in ("highspy", "pyscipopt", "z3-solver")})
    if args.integrated:
        design["integrated_verifier"] = file_sha256(Path(integrated.__file__))
    if args.recheck_supplied:
        design["revised_sources"] = {name: file_sha256(ROOT / name) for name in RECHECK_SOURCES}
    frozen = digest(design)
    destination = args.destination / args.panel
    freeze = destination / "freeze.json"
    if freeze.is_file() and digest(read(freeze)) != frozen:
        raise ValueError(f"Refusing a changed study at {destination}")
    write_json(freeze, design)
    write_json(destination / "inputs.json", records)
    tasks = [(args.panel, arm, r) for r in records for arm in arms]
    groups = [tasks[i:i + 4] for i in range(0, len(tasks), 4)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(chunk, group, config, destination / "chunks" / f"{i:05d}.json", frozen, args.integrated)
                   for i, group in enumerate(groups)]
        for i, done in enumerate(as_completed(pending), 1):
            rows.extend(done.result())
            if i % 25 == 0 or i == len(pending):
                print(f"{stamp()} {args.panel}: {len(rows)}/{len(tasks)}", flush=True)
    rows.sort(key=lambda r: (r["record_id"], r["condition"], r["arm"]))
    expected = {(r["record_id"], r["condition"], arm)
                for _, arm, r in tasks}
    actual = {(r["record_id"], r["condition"], r["arm"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Experiment omitted or repeated an input or arm")
    inputs = {}
    for r in rows:
        key = (r["record_id"], r["condition"])
        if inputs.setdefault(key, r["input_sha256"]) != r["input_sha256"]:
            raise ValueError(f"Methods received different inputs: {key}")
    write_json(destination / "decisions.json", rows)
    write_json(destination / "summary.json", dict(frozen=design, pairs=len(records),
               results=aggregate(rows), decisions_sha256=file_sha256(destination / "decisions.json")))


if __name__ == "__main__":
    main()
