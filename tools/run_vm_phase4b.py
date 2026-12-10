"""Phase 4B zero-API-cost confirmatory VM experiments on c4-highcpu-8.

Executes four SHA-256-tracked, replay-verified modules under the exact v8
bounded-worker protocol (spawn workers, 1 thread/solver, 4096 MiB RAM, $0.00 API):

  4B-1 (hybrid_deepseek_fence_audit):
      Offline verification of all 14 cached DeepSeek V3.2 hybrid responses
      after stripping Markdown ```json fences (proving formal 0/14 certification
      across the 10 verifier-certifiable unresolved v8 pairs).
  4B-2 (struct_canon_invariance):
      Name- and row-order-canonicalized variant (`Struct-Canon`: sign-invariant
      2-round WL variable/row ordering, minimum-degree canonical equality basis,
      zero `_normal_name` bonus, relaxed fill-in filter) evaluated on:
        - all 120 held-out v8 positive pairs (120s budget),
        - exact 60 readable pairs anonymized (both ref & cand, 120s budget),
        - exact 60 readable pairs with randomly permuted constraint rows (120s).
  4B-3 (kmax_sensitivity):
      Hyperparameter sensitivity sweep over per-pass SMT extraction cap
      K_max in {1, 2, 4, 8} on all 120 controlled positive pairs (alignment
      stage T_align <= 24s, exact verifier + replay).
  4B-4 (equivaformulation_budget10s):
      Budget-matched 10s evaluation of unmodified frozen ReformMatch-Struct
      (exact 10.0s deadline matching ORSMT, decoupled from separate 10.0s
      replay+oracle check) across all 2,012 admitted EquivaFormulation pairs
      under both published and opaque candidate names (4,024 evaluations).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction as Q
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_key] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V8_ROOT = ROOT / "output/fresh_equiceval_v8"
OUT_DIR = V8_ROOT / "vm_phase4b"
PHASE2A_DIR = V8_ROOT / "vm_phase2a"
PHASE2B_DIR = V8_ROOT / "vm_phase2b"
EQUIVA_ZIP = ROOT / "external/EquivaFormulation/EquivaFormulation.zip"


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Purely structural, sign-invariant canonical alignment (`Struct-Canon`)
# ---------------------------------------------------------------------------
def _canon_row_norm(r):
    nz = [abs(Q(c)) for c in r.a.values() if c]
    if not nz:
        return None
    s = max(nz)
    return {n: Q(c) / s for n, c in r.a.items() if c}, Q(r.b) / s


def _var_wl_colors(ir, rows, rounds: int = 2) -> dict[str, str]:
    from src.experiment.fresh import exact

    colors = {}
    for n, v in ir.variables.items():
        obj_c = str(Q(ir.objective_coeffs.get(n, 0)))
        colors[n] = sha256(
            f"{exact.kind(v)}|{v.lower_bound}|{v.upper_bound}|{int(bool(v.is_auxiliary))}|{obj_c}".encode()
        ).hexdigest()[:16]
    normed = [(r, _canon_row_norm(r)) for r in rows]
    normed = [(r, ab) for r, ab in normed if ab is not None]
    for _ in range(rounds):
        row_sigs = []
        for r, (a, b) in normed:
            if r.equality:
                t_pos = (tuple(sorted((colors[n], str(c)) for n, c in a.items())), str(b))
                t_neg = (tuple(sorted((colors[n], str(-c)) for n, c in a.items())), str(-b))
                if t_neg < t_pos:
                    a, b = {n: -c for n, c in a.items()}, -b
                    t_canon = t_neg
                else:
                    t_canon = t_pos
                sig = sha256(f"EQ|{t_canon}".encode()).hexdigest()[:16]
                row_sigs.append((r, a, b, sig, t_pos == t_neg))
            else:
                t_pos = (tuple(sorted((colors[n], str(c)) for n, c in a.items())), str(b))
                sig = sha256(f"LE|{t_pos}".encode()).hexdigest()[:16]
                row_sigs.append((r, a, b, sig, False))
        new_colors = {}
        for n in ir.variables:
            inc = []
            for r, a, b, sig, sym in row_sigs:
                if n in a:
                    inc.append((str(abs(a[n])) if sym else str(a[n]), sig))
            inc.sort()
            new_colors[n] = sha256(f"{colors[n]}|{inc}".encode()).hexdigest()[:16]
        colors = new_colors
    return colors


def _row_sig(r, cmap: dict[str, str]):
    ab = _canon_row_norm(r)
    if ab is None:
        return (int(r.equality), 0, (), Q(0))
    a, b = ab
    if r.equality:
        t_pos = (tuple(sorted((cmap[n], c) for n, c in a.items())), b)
        t_neg = (tuple(sorted((cmap[n], -c) for n, c in a.items())), -b)
        return (1, len(a), min(t_pos, t_neg))
    return (0, len(a), (tuple(sorted((cmap[n], c) for n, c in a.items())), b))


def struct_canon_aligned(ref, cand, config, seconds: float = 18.0, maximum: int = 4, *, modulo_equalities: bool = False):
    import z3
    from src.equiceval import mapping_synthesis
    from src.equiceval.affine_objective import objective
    from src.experiment.fresh import exact
    from tools import reformmatch_structure as rs

    if not 1 <= len(ref.variables) <= 40 or not len(ref.variables) <= len(cand.variables) <= 44:
        return
    deadline_t = perf_counter() + seconds
    cand = rs.remove_auxiliaries(cand, config, min(4.0, seconds / 3.0))

    def time_limit():
        return max(0, int(1000 * (deadline_t - perf_counter())))

    # Disable _normal_name lexical bonus completely
    with patch.object(mapping_synthesis, "_normal_name", side_effect=lambda s: f"__no_lex_{id(s)}"):
        options_raw = rs.atoms(ref, cand, config)
    if not options_raw or sum(map(len, options_raw.values())) > min(1600, config["resources"]["max_atoms"]):
        return

    left_rows_raw = list(rs.int_rows(exact.rows(ref)[:len(ref.constraints)], ref))
    right_rows_raw = rs.implicit_equalities(exact.canonical(rs.int_rows(exact.rows(cand), cand)))
    rc = _var_wl_colors(ref, exact.rows(ref), rounds=2)
    cc = _var_wl_colors(cand, right_rows_raw, rounds=2)

    eq_deg = {n: sum(1 for r in right_rows_raw if r.equality and n in r.a) for n in cand.variables}
    tot_deg = {n: sum(1 for r in right_rows_raw if n in r.a) for n in cand.variables}
    # Canonical variable order independent of identifier strings (prefers sparse equality pivots)
    ynames = sorted(cand.variables, key=lambda n: (eq_deg[n] == 0, tot_deg[n], cc[n], n))
    xnames = sorted(ref.variables, key=lambda n: (rc[n], n))

    # Canonicalize candidate atoms purely structurally
    options = {}
    for x in xnames:
        options[x] = sorted(
            options_raw[x],
            key=lambda item: (len(item[1]), tuple(sorted((cc[k], v) for k, v in item[1].items())), item[2]),
        )

    left_rows = sorted(left_rows_raw, key=lambda r: (not r.equality, len(r.a), _row_sig(r, rc)))
    right_rows = sorted(right_rows_raw, key=lambda r: (not r.equality, len(r.a), _row_sig(r, cc)))

    def canon_basis(rows, variables):
        size = len(variables)
        basis = []
        for row in [r for r in rows if r.equality and r.a]:
            vector = [row.a.get(n, Q(0)) for n in variables] + [row.b]
            for pivot, reduced in basis:
                factor = vector[pivot]
                if factor:
                    vector = [a - factor * b for a, b in zip(vector, reduced)]
            pivot = next((i for i in range(size) if vector[i]), None)
            if pivot is not None:
                factor = vector[pivot]
                basis.append((pivot, [a / factor for a in vector]))
        return basis

    basis = canon_basis(right_rows, ynames) if modulo_equalities else []

    solver = z3.Solver()
    solver.set(random_seed=20261203)
    choose = {n: [z3.Bool(f"atom_{i}_{j}") for j in range(len(options[n]))] for i, n in enumerate(xnames)}
    for n in xnames:
        solver.add(z3.PbEq([(a, 1) for a in choose[n]], 1))

    def linear_form(coefficients, offset):
        terms = {n: [] for n in ynames}
        constants = [rs.rat(offset)]
        for name in xnames:
            factor = coefficients.get(name)
            if not factor:
                continue
            for take, (_, coeffs, constant) in zip(choose[name], options[name]):
                if constant:
                    constants.append(z3.If(take, rs.rat(factor * constant), rs.rat(0)))
                for key, value in coeffs.items():
                    terms[key].append(z3.If(take, rs.rat(factor * value), rs.rat(0)))
        return {n: z3.Sum(terms[n]) if terms[n] else rs.rat(0) for n in ynames}, z3.Sum(constants)

    def same_vector(left, right, offset=None, equality=False):
        anchor = next(n for n in ynames if n in right and right[n])
        coefficient = right[anchor]
        factor = left[anchor] / rs.rat(coefficient)
        cmp = factor != 0 if equality else factor > 0
        statements = [cmp, *(left[n] == factor * rs.rat(right.get(n, 0)) for n in ynames if n != anchor)]
        if offset is not None:
            a, b = offset
            statements.append(a == factor * rs.rat(b))
        return z3.And(statements)

    def reduce(coefficients, offset, *, symbolic=False):
        if not basis:
            return coefficients, offset
        zero = rs.rat(0) if symbolic else Q(0)
        vector = [coefficients.get(n, zero) for n in ynames] + [offset]
        for pivot, form in basis:
            factor = vector[pivot]
            if symbolic:
                vector = [a - factor * rs.rat(b) if b else a for a, b in zip(vector, form)]
            elif factor:
                vector = [a - factor * b for a, b in zip(vector, form)]
        return {n: value for n, value in zip(ynames, vector) if symbolic or value}, vector[-1]

    f, fc = objective(ref)
    g, gc = objective(cand)
    if g and f:
        projected, _ = reduce(*linear_form(f, fc), symbolic=True)
        comparison, _ = reduce(g, gc)
        solver.add(same_vector(projected, comparison) if comparison else z3.And([a == 0 for a in projected.values()]))

    as_options = {e: [reduce(row.a, row.b) for row in right_rows if row.equality == e and row.a] for e in (True, False)}
    for row in left_rows:
        if time_limit() < 1:
            return
        if not row.a:
            continue
        left, constant = reduce(*linear_form(row.a, row.b), symbolic=True)
        zero = z3.And([a == 0 for a in left.values()])
        if basis and row.equality:
            solver.add(z3.And(zero, constant == 0))
            continue
        matched = [
            same_vector(left, opt, (constant, offset), equality=row.equality)
            for opt, offset in as_options[row.equality]
            if 0 < len(opt) <= 3 * len(row.a)
        ]
        if basis:
            matched.append(z3.And(zero, constant <= 0))
        if matched:
            solver.add(z3.Or(matched))

    for _ in range(maximum):
        ms = time_limit()
        if ms < 1:
            return
        solver.set(timeout=ms)
        if solver.check() != z3.sat:
            return
        sample = solver.model()
        selected = {n: next(i for i, k in enumerate(choose[n]) if z3.is_true(sample.eval(k))) for n in xnames}
        yield {"direction": "reference_from_candidate", "expressions": {n: options[n][j][0] for n, j in selected.items()}}
        solver.add(z3.Or([z3.Not(choose[n][j]) for n, j in selected.items()]))


def evaluate_struct_canon(record: dict, *, budget_seconds: int, config: dict) -> dict:
    from src.equiceval import mapping_synthesis
    from src.equiceval.replay import digest
    from src.experiment.fresh import method, search
    from tools.reformmatch_next import verifier

    def canon_proposals(ref, cand, grammar, graph, budget, max_hypotheses=None, settings=None):
        if grammar != "G1":
            yield from verifier.proposals(ref, cand, grammar, graph, budget, max_hypotheses, settings)
            return
        maximum = max_hypotheses if max_hypotheses is not None else settings["resources"]["max_hypotheses"]
        phase = search.PhaseBudget(budget, min(24.0, budget.remaining / 4))
        seen = set()
        for modulo in (False, True):
            if len(seen) >= maximum or phase.remaining <= 0:
                break
            seconds = min(phase.remaining, 12.0 if modulo else 10.0)
            for mapping in struct_canon_aligned(ref, cand, settings, seconds, min(maximum - len(seen), 4), modulo_equalities=modulo):
                sig = digest(mapping)
                if phase.remaining <= 0:
                    break
                if sig not in seen:
                    seen.add(sig)
                    budget.proposal_phase = phase
                    yield mapping
        budget.proposal_phase = None
        remainder = maximum - len(seen)
        if remainder > 0:
            with patch.object(mapping_synthesis, "_normal_name", side_effect=lambda s: f"__no_lex_{id(s)}"):
                for mapping in verifier.proposals(ref, cand, grammar, graph, budget, remainder, settings):
                    if digest(mapping) not in seen:
                        yield mapping

    with patch.object(method, "proposals", canon_proposals):
        ans = verifier.evaluate(record, task="discovery", budget_seconds=budget_seconds, config=config, study=None, indexed=False)
    ans["method"] = "reformmatch_struct_canon"
    return ans


# ---------------------------------------------------------------------------
# Perturbations (identical to 2B-2 + random row-order permutation)
# ---------------------------------------------------------------------------
def anonymize_pair_both_sides(record: dict) -> dict:
    rec = deepcopy(record)
    seed = f"phase2b:paired_lex:{record['record_id']}"
    ref_map = {n: "q" + sha256(f"{seed}:ref:{n}".encode()).hexdigest()[:16] for n in sorted(rec["reference_ir"]["variables"])}
    cand_map = {n: "q" + sha256(f"{seed}:cand:{n}".encode()).hexdigest()[:16] for n in sorted(rec["candidate_ir"]["variables"])}

    def remap_ir(ir, vmap):
        out = deepcopy(ir)
        out["variables"] = {vmap[n]: spec for n, spec in ir["variables"].items()}
        out["objective_coeffs"] = {vmap[n]: v for n, v in ir["objective_coeffs"].items()}
        new_c = []
        for c in ir["constraints"]:
            nc = deepcopy(c)
            nc["coeffs"] = {vmap[n]: v for n, v in c["coeffs"].items()}
            new_c.append(nc)
        out["constraints"] = new_c
        return out

    rec["reference_ir"] = remap_ir(rec["reference_ir"], ref_map)
    rec["candidate_ir"] = remap_ir(rec["candidate_ir"], cand_map)
    rec["record_id"] = record["record_id"] + ":paired_opaque"
    return rec


def shuffle_pair_rows(record: dict) -> dict:
    rec = deepcopy(record)
    for side in ("reference_ir", "candidate_ir"):
        rng = random.Random(f"phase4b:row_shuffle:{record['record_id']}:{side}")
        cs = list(rec[side]["constraints"])
        rng.shuffle(cs)
        rec[side]["constraints"] = cs
    rec["record_id"] = record["record_id"] + ":row_shuffled"
    return rec


def _anonymize_cand_ir(ir: dict, seed: str) -> dict:
    vmap = {n: "q" + sha256(f"{seed}:{n}".encode()).hexdigest()[:16] for n in sorted(ir["variables"])}
    out = deepcopy(ir)
    out["variables"] = {vmap[n]: spec for n, spec in ir["variables"].items()}
    out["objective_coeffs"] = {vmap[n]: v for n, v in ir["objective_coeffs"].items()}
    new_c = []
    for c in ir["constraints"]:
        nc = deepcopy(c)
        nc["coeffs"] = {vmap[n]: v for n, v in c["coeffs"].items()}
        new_c.append(nc)
    out["constraints"] = new_c
    return out


# ---------------------------------------------------------------------------
# Bounded worker child
# ---------------------------------------------------------------------------
def phase4b_worker(conn, operation: str, args: dict):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "posix":
        os.setsid()
    try:
        import z3
        z3.set_param("parallel.enable", False)
        z3.set_param("smt.threads", 1)

        from src.equiceval.llm_mapping import parse_mapping_response
        from src.experiment.fresh import exact
        from src.experiment.fresh.deadlines import PhaseTimeout, deadline
        from src.experiment.fresh.results import accept, abstain, result
        from src.utils.solver_wrapper import QueryBudget
        from tools import reformmatch_structure
        from tools.reformmatch_next import run as v7_run, verifier as v7_verifier

        conn.send("ready")

        if operation == "struct_canon_pair":
            rec = args["record"]
            config = args["config"]
            seconds = int(args["seconds"])
            t0 = perf_counter()
            row = evaluate_struct_canon(rec, budget_seconds=seconds, config=config)
            replay_ok = False
            oracle_ok = None
            if row.get("verdict") == "certified":
                ev = v7_run.assessment(rec, row["proof"])
                if not ev["replay"] or ev["agreement"] is False:
                    raise ValueError(f"SOUNDNESS CONTRADICTION on {rec['record_id']}: {ev}")
                replay_ok = True
                oracle_ok = ev["agreement"]
            conn.send({
                "value": {
                    "record_id": rec["record_id"],
                    "verdict": row["verdict"],
                    "reason": row["reason"],
                    "elapsed_seconds": row.get("elapsed_seconds"),
                    "wall_seconds": perf_counter() - t0,
                    "hypotheses": row.get("hypotheses", 0),
                    "replay_passed": replay_ok,
                    "oracle_agreement": oracle_ok,
                },
            })

        elif operation == "kmax_align_pair":
            rec = args["record"]
            config = args["config"]
            kmax = int(args["kmax"])
            t0 = perf_counter()
            row = result(rec, f"reformmatch_align_k{kmax}", "discovery")
            ev = v7_verifier.Verifier()
            ref_obj = exact.ir_from_dict(rec["reference_ir"])
            cand_obj = exact.ir_from_dict(rec["candidate_ir"])
            budget = QueryBudget(24.0)
            seen = set()
            replay_ok = False
            for modulo, lim in ((False, 10.0), (True, 12.0)):
                if budget.remaining <= 0 or row["verdict"] == "certified":
                    break
                for mapping in reformmatch_structure.aligned(
                    ref_obj, cand_obj, config, min(lim, budget.remaining), kmax, modulo_equalities=modulo
                ):
                    sig = exact.digest(mapping)
                    if sig in seen or budget.remaining <= 0:
                        continue
                    seen.add(sig)
                    row["hypotheses"] += 1
                    try:
                        proof = ev.verify(rec["reference_ir"], rec["candidate_ir"], mapping, budget, settings=config)
                        if proof["verdict"] == "certified" and v7_verifier.replay(rec["reference_ir"], rec["candidate_ir"], proof):
                            dt = perf_counter() - t0
                            accept(row, proof, dt)
                            row["elapsed_seconds"] = dt
                            replay_ok = True
                            break
                    except exact.Incomplete:
                        pass
            if row["verdict"] != "certified":
                row["elapsed_seconds"] = perf_counter() - t0
            conn.send({
                "value": {
                    "record_id": rec["record_id"],
                    "kmax": kmax,
                    "verdict": row["verdict"],
                    "reason": row["reason"],
                    "elapsed_seconds": row.get("elapsed_seconds"),
                    "wall_seconds": perf_counter() - t0,
                    "hypotheses": row.get("hypotheses", 0),
                    "replay_passed": replay_ok,
                },
            })

        elif operation == "verify_stripped_hybrid_pair":
            rec = args["record"]
            stripped_json = args["stripped_json"]
            config = args["config"]
            t0 = perf_counter()
            proposals = parse_mapping_response(
                stripped_json,
                schema_path=ROOT / config["llm"]["schema_path"],
                max_proposals=config["llm"]["max_proposals"],
            )
            ev = v7_verifier.Verifier()
            budget = QueryBudget(90.0)
            verdict = "unknown"
            reason = "proposal_not_certified"
            replay_ok = False
            reasons = []
            for prop in proposals:
                if budget.remaining <= 0:
                    reason = "budget_exhausted"
                    break
                mapping = {"direction": "reference_from_candidate", "expressions": prop.reference_from_candidate}
                try:
                    proof = ev.verify(rec["reference_ir"], rec["candidate_ir"], mapping, budget, settings=config)
                    reasons.append(f"{proof.get('verdict')}:{proof.get('reason')}")
                    if proof["verdict"] == "certified" and v7_verifier.replay(rec["reference_ir"], rec["candidate_ir"], proof):
                        verdict = "certified"
                        reason = "checked_evidence"
                        replay_ok = True
                        break
                except exact.Incomplete as exc:
                    reasons.append(f"incomplete:{exc}")
            conn.send({
                "value": {
                    "record_id": rec["record_id"],
                    "relation": rec["relation"],
                    "schema_valid_after_strip": True,
                    "n_proposals": len(proposals),
                    "relation_types": [list(p.relation_types) for p in proposals],
                    "verdict": verdict,
                    "reason": reason,
                    "per_proposal_outcomes": reasons,
                    "replay_passed": replay_ok,
                    "wall_seconds": perf_counter() - t0,
                },
            })

        elif operation == "equiva10s_chunk":
            mode = args["mode"]
            records = args["records"]
            config = args["config"]
            struct_budget = int(args["struct_budget"])
            out_rows = []
            for rec in records:
                cand_ir = _anonymize_cand_ir(rec["candidate_ir"], f"eq_opaque:{rec['record_id']}") if mode == "opaque" else rec["candidate_ir"]
                pair = {"record_id": rec["record_id"], "reference_ir": rec["reference_ir"], "candidate_ir": cand_ir}
                t0 = perf_counter()
                try:
                    with deadline(float(struct_budget) + 2.0):
                        row = reformmatch_structure.evaluate(
                            pair, task="discovery", budget_seconds=struct_budget, config=config, study=None
                        )
                except PhaseTimeout:
                    row = abstain(result(pair, "reformmatch_structural", "discovery"), "pair_time_limit")
                eval_wall = perf_counter() - t0
                replay_ok = False
                oracle_ok = None
                if row.get("verdict") == "certified":
                    # Always check solver-free replay first (fast, deterministic), then separate 10s oracle check
                    if not v7_verifier.replay(pair["reference_ir"], pair["candidate_ir"], row["proof"]):
                        raise ValueError(f"REPLAY FAILED on {pair['record_id']} ({mode})")
                    replay_ok = True
                    try:
                        with deadline(10.0):
                            ev = v7_run.assessment(pair, row["proof"])
                        if not ev["replay"] or ev["agreement"] is False:
                            raise ValueError(f"ORACLE CONTRADICTION on {pair['record_id']} ({mode}): {ev}")
                        oracle_ok = ev["agreement"]
                    except PhaseTimeout:
                        oracle_ok = None
                elif row.get("verdict") == "disproved" and row.get("proof"):
                    replay_ok = bool(v7_verifier.replay(pair["reference_ir"], pair["candidate_ir"], row["proof"]))
                out_rows.append({
                    "record_id": rec["record_id"],
                    "suffix": rec["suffix"],
                    "instance_id": rec["instance_id"],
                    "published_equivalent": rec["published_equivalent"],
                    "is_milp": rec["is_milp"],
                    "verdict": row["verdict"],
                    "reason": row["reason"],
                    "elapsed_seconds": row.get("elapsed_seconds"),
                    "eval_wall_seconds": eval_wall,
                    "wall_seconds": perf_counter() - t0,
                    "hypotheses": row.get("hypotheses", 0),
                    "replay_passed": replay_ok,
                    "oracle_agreement": oracle_ok,
                })
            conn.send({"value": out_rows})

        else:
            raise ValueError(f"Unknown operation: {operation}")
    except BaseException as exc:
        try:
            conn.send({"error": f"{type(exc).__name__}:{exc}"})
        except Exception:
            pass
    finally:
        try:
            conn.close()
        except Exception:
            pass


def run_bounded(operation: str, args: dict, wall_seconds: int) -> dict:
    from src.experiment.fresh import workflow

    with patch.object(workflow, "child", phase4b_worker):
        return workflow.bounded(operation, args, wall_seconds, 4096)


# ---------------------------------------------------------------------------
# Module 4B-1: Offline Fence-Stripped DeepSeek Hybrid Verification
# ---------------------------------------------------------------------------
def run_module_4b1_hybrid_fence(test_records: list[dict], config: dict) -> dict:
    mod_dir = OUT_DIR / "hybrid_deepseek_fence_audit"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 4B-1 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    print(f"[{stamp()}] Module 4B-1: Offline fence-stripped DeepSeek V3.2 hybrid audit ($0 API)...", flush=True)
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.equiceval.llm_mapping import _sha256_text, serialize_typed_ir

    rec_map = {r["record_id"]: r for r in test_records}
    v8_dec = json.loads((V8_ROOT / "confirmation/controlled/decisions.json").read_text(encoding="utf-8"))
    unresolved_ids = sorted(
        d["record_id"]
        for d in v8_dec
        if d["task"] == "discovery" and d["method"] == "reformmatch_structural" and d["verdict"] != "certified"
    )
    supp_cert = {
        d["record_id"]
        for d in v8_dec
        if d["task"] == "supplied" and d["method"] == "reformmatch_structural" and d["verdict"] == "certified"
    }

    cache_dir = PHASE2B_DIR / "study_deepseek_v3_2/mapping_cache_v2/deepseek.v3.2"
    prompt_text = (ROOT / config["llm"]["prompt_path"]).read_text(encoding="utf-8")
    by_prompt_sha = {}
    for f in sorted(cache_dir.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        by_prompt_sha[d["request_prompt_sha256"]] = (f.name, d)

    rows = []
    matched_cached = 0
    for rid in unresolved_ids:
        rec = rec_map[rid]
        payload = {
            "reference_ir": serialize_typed_ir(ir_from_dict(rec["reference_ir"])),
            "candidate_ir": serialize_typed_ir(ir_from_dict(rec["candidate_ir"])),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        psha = _sha256_text(prompt_text.rstrip() + "\n\n" + encoded)
        entry = by_prompt_sha.get(psha)
        if entry is None:
            rows.append({
                "record_id": rid,
                "relation": rec["relation"],
                "verifier_certifiable": rid in supp_cert,
                "cached_response_found": False,
                "verdict": "unknown",
                "reason": "no_cached_response_phase_timeout",
            })
            continue
        matched_cached += 1
        fname, cdata = entry
        raw = (cdata.get("raw_text") or "").strip()
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
        rep = run_bounded(
            "verify_stripped_hybrid_pair",
            {"record": rec, "stripped_json": stripped, "config": config},
            wall_seconds=105,
        )
        val = rep.get("value") or {
            "record_id": rid,
            "relation": rec["relation"],
            "schema_valid_after_strip": False,
            "n_proposals": 0,
            "verdict": "unknown",
            "reason": rep.get("error", "worker_failed"),
            "replay_passed": False,
        }
        val["verifier_certifiable"] = rid in supp_cert
        val["cached_response_found"] = True
        val["cache_file"] = fname
        rows.append(val)

    write_json(mod_dir / "results.json", rows)
    n_valid_schema = sum(1 for r in rows if r.get("schema_valid_after_strip"))
    n_cert = sum(1 for r in rows if r.get("verdict") == "certified")
    n_total_props = sum(int(r.get("n_proposals") or 0) for r in rows)
    certifiable_cached = sum(1 for r in rows if r.get("cached_response_found") and r.get("verifier_certifiable"))
    certifiable_cert = sum(1 for r in rows if r.get("verdict") == "certified" and r.get("verifier_certifiable"))
    non_rename = [
        {"record_id": r["record_id"], "relation": r["relation"], "n_proposals": r["n_proposals"], "verdict": r["verdict"], "outcomes": r.get("per_proposal_outcomes")}
        for r in rows
        if r.get("schema_valid_after_strip") and any(rt != ["rename"] for rt in (r.get("relation_types") or []))
    ]
    summary = {
        "module": "4b1_hybrid_deepseek_fence_audit",
        "completed_utc": stamp(),
        "unresolved_total": len(unresolved_ids),
        "verifier_certifiable_total": sum(1 for rid in unresolved_ids if rid in supp_cert),
        "cached_responses_matched": matched_cached,
        "schema_valid_after_fence_strip": n_valid_schema,
        "total_proposals_verified": n_total_props,
        "certified_after_fence_strip": n_cert,
        "verifier_certifiable_cached": certifiable_cached,
        "verifier_certifiable_certified": certifiable_cert,
        "non_rename_cached_cases": non_rename,
    }
    write_json(summary_path, summary)
    print(
        f"[{stamp()}]   4B-1 done: matched={matched_cached}/{len(unresolved_ids)}, valid_schema={n_valid_schema}/{matched_cached}, "
        f"proposals_verified={n_total_props}, certified={n_cert}/{matched_cached} (certifiable={certifiable_cert}/{certifiable_cached}).",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Module 4B-2: Struct-Canon Strict Name- & Row-Order-Invariance Audit
# ---------------------------------------------------------------------------
def _eval_canon_one(payload):
    rec, config, seconds = payload
    rep = run_bounded("struct_canon_pair", {"record": rec, "config": config, "seconds": seconds}, wall_seconds=seconds + 20)
    if "value" in rep and rep["value"] is not None:
        return rep["value"]
    return {
        "record_id": rec["record_id"],
        "verdict": "unknown",
        "reason": rep.get("error", "worker_failed"),
        "elapsed_seconds": float(seconds),
        "wall_seconds": float(seconds),
        "hypotheses": 0,
        "replay_passed": False,
        "oracle_agreement": None,
    }


def run_module_4b2_struct_canon(test_records: list[dict], config: dict, workers: int) -> dict:
    mod_dir = OUT_DIR / "struct_canon_invariance"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 4B-2 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    pos_records = [r for r in test_records if r["gold"]["discovery_positive"]]
    readable_60 = [r for r in pos_records if not r["opaque"]]
    opaque_60 = [anonymize_pair_both_sides(r) for r in readable_60]
    shuffled_60 = [shuffle_pair_rows(r) for r in readable_60]

    arms = {}
    for arm_name, subset in (
        ("controlled_120", pos_records),
        ("paired_opaque_60", opaque_60),
        ("paired_row_shuffled_60", shuffled_60),
    ):
        arm_path = mod_dir / f"{arm_name}.json"
        if arm_path.exists():
            rows = json.loads(arm_path.read_text(encoding="utf-8"))
            print(f"[{stamp()}]   4B-2 {arm_name}: reusing {len(rows)} rows", flush=True)
        else:
            print(f"[{stamp()}]   4B-2 {arm_name}: running Struct-Canon on {len(subset)} pairs (120s, workers={workers})...", flush=True)
            t0 = perf_counter()
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_eval_canon_one, (rec, config, 120)) for rec in subset]
                for fut in as_completed(futs):
                    rows.append(fut.result())
            rows.sort(key=lambda r: r["record_id"])
            write_json(arm_path, rows)
            n_c = sum(1 for r in rows if r["verdict"] == "certified")
            print(f"[{stamp()}]   4B-2 {arm_name} done in {perf_counter() - t0:.1f}s: certified={n_c}/{len(rows)}", flush=True)
        arms[arm_name] = rows

    # Compare exact paired concordance on the 60 readable bases
    orig_map = {r["record_id"]: r for r in arms["controlled_120"]}
    read_ids = [r["record_id"] for r in readable_60]

    def paired_stats(pert_rows: list[dict], suffix: str) -> dict:
        pmap = {r["record_id"].removesuffix(suffix): r for r in pert_rows}
        orig_cert = sum(1 for rid in read_ids if orig_map[rid]["verdict"] == "certified")
        pert_cert = sum(1 for rid in read_ids if pmap[rid]["verdict"] == "certified")
        both = sum(1 for rid in read_ids if orig_map[rid]["verdict"] == "certified" and pmap[rid]["verdict"] == "certified")
        lost = [rid for rid in read_ids if orig_map[rid]["verdict"] == "certified" and pmap[rid]["verdict"] != "certified"]
        gained = [rid for rid in read_ids if orig_map[rid]["verdict"] != "certified" and pmap[rid]["verdict"] == "certified"]
        cert_t = sorted(pmap[rid]["elapsed_seconds"] for rid in read_ids if pmap[rid]["verdict"] == "certified")
        return {
            "pairs": len(read_ids),
            "orig_certified": orig_cert,
            "perturbed_certified": pert_cert,
            "both_certified": both,
            "lost": len(lost),
            "gained": len(gained),
            "lost_ids": lost,
            "gained_ids": gained,
            "delta_pp": round(100.0 * (pert_cert - orig_cert) / len(read_ids), 2),
            "median_cert_seconds": median(cert_t) if cert_t else None,
            "replay_passed": sum(1 for r in pert_rows if r.get("replay_passed")),
        }

    c120 = arms["controlled_120"]
    c120_cert = sorted(r["elapsed_seconds"] for r in c120 if r["verdict"] == "certified")
    c120_all = sorted(
        120.0 if ("limit" in str(r["reason"]) and (r["elapsed_seconds"] or 0.0) < 1.0) else float(r["elapsed_seconds"] or 120.0)
        for r in c120
    )
    rec_meta = {r["record_id"]: r for r in pos_records}
    by_rel = Counter(rec_meta[r["record_id"]]["relation"] for r in c120 if r["verdict"] == "certified")
    summary = {
        "module": "4b2_struct_canon_invariance",
        "completed_utc": stamp(),
        "controlled_120": {
            "pairs": len(c120),
            "certified": len(c120_cert),
            "coverage": len(c120_cert) / len(c120),
            "median_cert_seconds": median(c120_cert) if c120_cert else None,
            "p90_cert_seconds": c120_cert[int(0.9 * len(c120_cert))] if c120_cert else None,
            "median_all_seconds": median(c120_all),
            "p90_all_seconds": c120_all[int(0.9 * len(c120_all))],
            "replay_passed": sum(1 for r in c120 if r.get("replay_passed")),
            "by_relation": dict(sorted(by_rel.items())),
            "reasons": dict(Counter(r["reason"] for r in c120)),
        },
        "paired_lexical_60": paired_stats(arms["paired_opaque_60"], ":paired_opaque"),
        "paired_row_shuffle_60": paired_stats(arms["paired_row_shuffled_60"], ":row_shuffled"),
    }
    write_json(summary_path, summary)
    print(
        f"[{stamp()}]   4B-2 done: controlled={summary['controlled_120']['certified']}/120 | "
        f"lex60: {summary['paired_lexical_60']['orig_certified']}->{summary['paired_lexical_60']['perturbed_certified']} "
        f"(lost={summary['paired_lexical_60']['lost']}, gained={summary['paired_lexical_60']['gained']}) | "
        f"row_shuf60: {summary['paired_row_shuffle_60']['orig_certified']}->{summary['paired_row_shuffle_60']['perturbed_certified']} "
        f"(lost={summary['paired_row_shuffle_60']['lost']}, gained={summary['paired_row_shuffle_60']['gained']})",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Module 4B-3: K_max Sensitivity Sweep on 120 Controlled Positive Pairs
# ---------------------------------------------------------------------------
def _eval_kmax_one(payload):
    rec, config, kmax = payload
    rep = run_bounded("kmax_align_pair", {"record": rec, "config": config, "kmax": kmax}, wall_seconds=36)
    if "value" in rep and rep["value"] is not None:
        return rep["value"]
    return {
        "record_id": rec["record_id"],
        "kmax": kmax,
        "verdict": "unknown",
        "reason": rep.get("error", "worker_failed"),
        "elapsed_seconds": 24.0,
        "wall_seconds": 24.0,
        "hypotheses": 0,
        "replay_passed": False,
    }


def run_module_4b3_kmax_sensitivity(test_records: list[dict], config: dict, workers: int) -> dict:
    mod_dir = OUT_DIR / "kmax_sensitivity"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 4B-3 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    pos_records = [r for r in test_records if r["gold"]["discovery_positive"]]
    results_by_k = {}
    for kmax in (1, 2, 4, 8):
        kpath = mod_dir / f"align_k{kmax}.json"
        if kpath.exists():
            rows = json.loads(kpath.read_text(encoding="utf-8"))
        else:
            print(f"[{stamp()}]   4B-3 K_max={kmax}: running alignment-stage sweep on 120 pairs...", flush=True)
            t0 = perf_counter()
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_eval_kmax_one, (rec, config, kmax)) for rec in pos_records]
                for fut in as_completed(futs):
                    rows.append(fut.result())
            rows.sort(key=lambda r: r["record_id"])
            write_json(kpath, rows)
            print(f"[{stamp()}]   4B-3 K_max={kmax} done in {perf_counter() - t0:.1f}s", flush=True)
        cert_t = sorted(r["elapsed_seconds"] for r in rows if r["verdict"] == "certified")
        results_by_k[str(kmax)] = {
            "kmax": kmax,
            "pairs": len(rows),
            "certified": len(cert_t),
            "coverage": len(cert_t) / len(rows),
            "median_cert_seconds": median(cert_t) if cert_t else None,
            "p90_cert_seconds": cert_t[int(0.9 * len(cert_t))] if cert_t else None,
            "total_hypotheses": sum(int(r.get("hypotheses") or 0) for r in rows),
            "replay_passed": sum(1 for r in rows if r.get("replay_passed")),
        }

    summary = {"module": "4b3_kmax_sensitivity", "completed_utc": stamp(), "by_kmax": results_by_k}
    write_json(summary_path, summary)
    print(f"[{stamp()}]   4B-3 done: " + ", ".join(f"K={k}:{v['certified']}/120" for k, v in results_by_k.items()), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Module 4B-4: Budget-Matched 10s EquivaFormulation (Published & Opaque)
# ---------------------------------------------------------------------------
def _eval_equiva10s_chunk(payload):
    mode, records, config, struct_budget = payload
    per_pair_cap = struct_budget + 16
    chunk_wall = max(45, len(records) * per_pair_cap)
    rep = run_bounded(
        "equiva10s_chunk",
        {"mode": mode, "records": records, "config": config, "struct_budget": struct_budget},
        wall_seconds=chunk_wall,
    )
    if "value" in rep and rep["value"] is not None:
        return rep["value"]
    out = []
    for rec in records:
        r2 = run_bounded(
            "equiva10s_chunk",
            {"mode": mode, "records": [rec], "config": config, "struct_budget": struct_budget},
            wall_seconds=per_pair_cap,
        )
        if "value" in r2 and r2["value"]:
            out.extend(r2["value"])
        else:
            out.append({
                "record_id": rec["record_id"],
                "suffix": rec["suffix"],
                "instance_id": rec["instance_id"],
                "published_equivalent": rec["published_equivalent"],
                "is_milp": rec["is_milp"],
                "verdict": "unknown",
                "reason": r2.get("error", "chunk_failed"),
                "elapsed_seconds": float(struct_budget),
                "eval_wall_seconds": float(struct_budget),
                "wall_seconds": float(struct_budget),
                "hypotheses": 0,
                "replay_passed": False,
                "oracle_agreement": None,
            })
    return out


def run_module_4b4_equiva10s(config: dict, equiva_workers: int, struct_budget: int = 10) -> dict:
    mod_dir = OUT_DIR / "equivaformulation_10s"
    summary_path = mod_dir / "summary.json"
    if summary_path.exists():
        print(f"[{stamp()}] Module 4B-4 already complete, reusing {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    # Reuse exact Phase 2A EquivaFormulation dataset cache if present, else rebuild via Phase 2A builder
    ds_cache = PHASE2A_DIR / "equivaformulation/dataset.json"
    if ds_cache.exists():
        ds = json.loads(ds_cache.read_text(encoding="utf-8"))
    else:
        from tools.run_vm_phase2a import build_equivaformulation_dataset
        ds = build_equivaformulation_dataset(mod_dir / "dataset.json")
    records = ds["records"]
    funnel = ds["funnel"]
    print(f"[{stamp()}] Module 4B-4: Budget-matched {struct_budget}s EquivaFormulation on {len(records)} pairs (workers={equiva_workers})...", flush=True)

    results = {}
    for mode in ("published", "opaque"):
        out_path = mod_dir / f"reformmatch_structural_10s_{mode}.json"
        if out_path.exists():
            rows = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"[{stamp()}]   4B-4 {mode}: reusing {len(rows)} rows", flush=True)
        else:
            t0 = perf_counter()
            chunks = [records[i : i + 4] for i in range(0, len(records), 4)]
            rows = []
            done_chunks = 0
            with ProcessPoolExecutor(max_workers=equiva_workers) as ex:
                futs = [ex.submit(_eval_equiva10s_chunk, (mode, ch, config, struct_budget)) for ch in chunks]
                for fut in as_completed(futs):
                    rows.extend(fut.result())
                    done_chunks += 1
                    if done_chunks % 50 == 0 or done_chunks == len(chunks):
                        n_eq = sum(1 for r in rows if r["published_equivalent"] and r["verdict"] == "certified")
                        print(
                            f"[{stamp()}]     4B-4 {mode}: {done_chunks}/{len(chunks)} chunks "
                            f"({len(rows)}/{len(records)} pairs, pub_eq_cert={n_eq}, elapsed={perf_counter() - t0:.0f}s)",
                            flush=True,
                        )
            rows.sort(key=lambda r: r["record_id"])
            write_json(out_path, rows)

        pub_eq = [r for r in rows if r["published_equivalent"]]
        pub_neq = [r for r in rows if not r["published_equivalent"]]
        jk = [r for r in pub_neq if r["suffix"] in ("j", "k")]
        cert_all = [r for r in rows if r["verdict"] == "certified"]
        cert_eq = [r for r in pub_eq if r["verdict"] == "certified"]
        cert_t = sorted(float(r["elapsed_seconds"]) for r in cert_eq if r.get("elapsed_seconds") is not None)
        unk_eq = [r for r in pub_eq if r["verdict"] == "unknown"]
        by_suf = {}
        for suf in ("d", "e", "f", "g", "h", "i", "j", "k", "l"):
            s_rows = [r for r in rows if r["suffix"] == suf]
            by_suf[suf] = {
                "pairs": len(s_rows),
                "certified": sum(1 for r in s_rows if r["verdict"] == "certified"),
                "disproved": sum(1 for r in s_rows if r["verdict"] == "disproved"),
                "unknown": sum(1 for r in s_rows if r["verdict"] == "unknown"),
                "replay_passed": sum(1 for r in s_rows if r["verdict"] == "certified" and r.get("replay_passed")),
                "oracle_true": sum(1 for r in s_rows if r["verdict"] == "certified" and r.get("oracle_agreement") is True),
                "oracle_unknown": sum(1 for r in s_rows if r["verdict"] == "certified" and r.get("oracle_agreement") is None),
                "oracle_false": sum(1 for r in s_rows if r["verdict"] == "certified" and r.get("oracle_agreement") is False),
                "unknown_reasons": dict(Counter(r["reason"] for r in s_rows if r["verdict"] == "unknown")),
            }
        results[f"reformmatch_structural_10s_{mode}"] = {
            "mode": mode,
            "budget_seconds": struct_budget,
            "total_pairs": len(rows),
            "pub_eq_pairs": len(pub_eq),
            "pub_eq_certified": len(cert_eq),
            "pub_eq_coverage": len(cert_eq) / len(pub_eq),
            "pub_eq_disproved": sum(1 for r in pub_eq if r["verdict"] == "disproved"),
            "pub_eq_unknown": len(unk_eq),
            "pub_eq_unknown_reasons": dict(Counter(r["reason"] for r in unk_eq)),
            "jk_false_certified": sum(1 for r in jk if r["verdict"] == "certified"),
            "jk_pairs": len(jk),
            "all_certified_total": len(cert_all),
            "all_certified_replay_passed": sum(1 for r in cert_all if r.get("replay_passed")),
            "all_certified_oracle_true": sum(1 for r in cert_all if r.get("oracle_agreement") is True),
            "all_certified_oracle_unknown": sum(1 for r in cert_all if r.get("oracle_agreement") is None),
            "all_certified_oracle_false": sum(1 for r in cert_all if r.get("oracle_agreement") is False),
            "median_cert_seconds": median(cert_t) if cert_t else None,
            "p90_cert_seconds": cert_t[int(0.9 * len(cert_t))] if cert_t else None,
            "by_suffix": by_suf,
        }

    summary = {
        "module": "4b4_equivaformulation_10s",
        "completed_utc": stamp(),
        "struct_budget_seconds": struct_budget,
        "funnel": funnel,
        "results": results,
    }
    write_json(summary_path, summary)
    sp = results["reformmatch_structural_10s_published"]
    so = results["reformmatch_structural_10s_opaque"]
    print(
        f"[{stamp()}]   4B-4 done: 10s published={sp['pub_eq_certified']}/{sp['pub_eq_pairs']} ({100*sp['pub_eq_coverage']:.1f}%), "
        f"opaque={so['pub_eq_certified']}/{so['pub_eq_pairs']} ({100*so['pub_eq_coverage']:.1f}%), "
        f"jk_far={sp['jk_false_certified']}/{sp['jk_pairs']}+{so['jk_false_certified']}/{so['jk_pairs']}, "
        f"replays={sp['all_certified_replay_passed']}/{sp['all_certified_total']}+{so['all_certified_replay_passed']}/{so['all_certified_total']}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--equiva-workers", type=int, default=6)
    parser.add_argument("--equiva-budget", type=int, default=10)
    args = parser.parse_args()

    from tools.reformmatch_structural import study as v8_study

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = perf_counter()
    cfg = v8_study.settings(V8_ROOT)
    test_data = json.loads((V8_ROOT / "test/controlled.json").read_text(encoding="utf-8"))
    test_records = test_data["records"]

    m1 = run_module_4b1_hybrid_fence(test_records, cfg)
    m2 = run_module_4b2_struct_canon(test_records, cfg, workers=args.workers)
    m3 = run_module_4b3_kmax_sensitivity(test_records, cfg, workers=args.workers)
    m4 = run_module_4b4_equiva10s(cfg, equiva_workers=args.equiva_workers, struct_budget=args.equiva_budget)

    master = {
        "started_utc": stamp(),
        "workers": args.workers,
        "equiva_workers": args.equiva_workers,
        "equiva_budget_seconds": args.equiva_budget,
        "runner_sha256": file_sha256(Path(__file__)),
        "v8_freeze_sha256": file_sha256(V8_ROOT / "freeze.json"),
        "api_cost_usd": 0.0,
        "modules": {
            "hybrid_deepseek_fence_audit": m1,
            "struct_canon_invariance": m2,
            "kmax_sensitivity": m3,
            "equivaformulation_10s": m4,
        },
        "completed_utc": stamp(),
        "total_wall_seconds": round(perf_counter() - t_start, 2),
    }
    write_json(OUT_DIR / "summary.json", master)
    print(f"[{stamp()}] Phase 4B suite COMPLETE in {master['total_wall_seconds']:.1f}s ($0.00 API).", flush=True)


if __name__ == "__main__":
    main()
