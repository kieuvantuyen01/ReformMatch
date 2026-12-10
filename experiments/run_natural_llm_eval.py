"""
Pipeline thực nghiệm bài báo gốc — Refai & Ahmed (arXiv:2510.16943).
Chạy 72 configurations: 3 models × 6 prompts × 4 bài toán.

Cách dùng:
  # Chạy với mock (offline, không cần key):
  PYTHONPATH=. python3 experiments/run_natural_llm_eval.py

  # Chạy Gemini thật (cần GEMINI_API_KEY):
  PYTHONPATH=. python3 experiments/run_natural_llm_eval.py --model Gemini

  # Chạy GPT-5 (cần OPENAI_API_KEY):
  PYTHONPATH=. python3 experiments/run_natural_llm_eval.py --model GPT-5

  # Chạy LLaMA-3.1 local (cần Ollama):
  PYTHONPATH=. python3 experiments/run_natural_llm_eval.py --model LLaMA-3.1

  # Một bài toán cụ thể, một prompt:
  PYTHONPATH=. python3 experiments/run_natural_llm_eval.py --model Gemini --problem Knapsack --prompt P1
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Load .env nếu có
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.baseline.ground_truth import PROBLEMS_REGISTRY
from src.baseline.evaluator import BaselineEvaluator
from src.benchmark.llm_runner import LLMRunner, LLMGenerationConfig
from src.benchmark.llm_ir import parsed_to_canonical_ir
from src.benchmark.baselines import build_baselines
from src.benchmark.reference_ir import get_reference_ir
from src.benchmark.analysis import RobustStatsCalculator, ranking_stability_ci
from src.utils.solver_wrapper import UnifiedSolver

# Two Refai--Ahmed re-implementations exist and are NOT interchangeable:
#   ra_original   -> src/baseline (faithful arXiv:2510.16943 component metrics)
#   refform_strong -> src/benchmark/reference_form_baseline (canonicalized rewrite)
BASELINE_IMPLS = ("ra_original", "refform_strong")


def _score_refform_strong(pname, formulation, reference_ir):
    """Score one LLM formulation with the canonicalized reference-form baseline."""
    if formulation is None:
        return None
    cand_ir = parsed_to_canonical_ir(formulation, pname)
    if cand_ir is None:
        return None
    out = {}
    for mode, baseline in build_baselines(("refform", "strong")).items():
        result = baseline.evaluate(reference_ir, cand_ir)
        out[mode] = {"score": result.score, "verdict": result.verdict,
                     "details": result.details}
    return out


# ─── Name-based constraint matching ──────────────────────────────────────────
# Shared with src.experiment.adapters.ra_adapter via src.baseline.matching.
from src.baseline.matching import match_constraints as _match_constraints


# ─── Models trong bài báo gốc + Gemini ───────────────────────────────────────
PAPER_MODELS  = ["GPT-5", "LLaMA-3.1", "DeepSeek-Math"]
ALL_MODELS    = PAPER_MODELS + ["Gemini"]
ALL_PROMPTS   = ["P1", "P2", "P3", "P4", "P5", "P6"]
ALL_PROBLEMS  = ["Knapsack", "AircraftAssignment", "Diet", "AircraftLanding"]


def solve_formulation(formulation, gt_prob) -> tuple:
    """Solve the candidate with the real solver.

    Returns (objective_value, status). On parse failure/solver failure the value
    is None — never the reference optimum (paper §8.3: do not fill in the
    reference model's value).
    """
    if formulation is None:
        return None, "no-formulation"

    try:
        result = UnifiedSolver.solve_pulp_model(
            var_specs        = formulation.variable_specs,
            objective_coeffs = formulation.objective_coeffs,
            objective_sense  = formulation.objective_sense,
            constraints_list = formulation.constraints_for_solver(),
        )
        if result.status == "Optimal":
            return result.objective_value, "optimal"
        return None, result.status
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"


def run_evaluation(models, prompts, problems, verbose=True, *, temperature=0.1,
                   max_output_tokens=800, model_revision=None, retries=1,
                   baseline_impl="ra_original"):
    runner   = LLMRunner()
    all_runs = []

    results_by_model  = {m: [] for m in models}
    results_by_prompt = {p: [] for p in prompts}

    total = len(models) * len(prompts) * len(problems)
    done  = 0
    reference_by_problem = {}

    for pname in problems:
        gt_prob   = PROBLEMS_REGISTRY[pname]
        evaluator = BaselineEvaluator(pname)
        gt_z_star = gt_prob.optimal_value
        if baseline_impl == "refform_strong":
            reference_by_problem[pname] = get_reference_ir(pname)

        for model in models:
            for prompt in prompts:
                config = LLMGenerationConfig(
                    model_name=model,
                    prompt_strategy=prompt,
                    problem_name=pname,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                    model_revision=model_revision,
                )

                # ── NODE 3: LLM call (retried on provider errors) ─────────
                formulation = None
                response = None
                meta = {}
                last_error = None
                for attempt in range(1, max(1, retries) + 1):
                    try:
                        formulation, response, meta = runner.run(config)
                        last_error = None
                        break
                    except Exception as e:
                        last_error = f"{type(e).__name__}: {str(e)[:120]}"
                        time.sleep(min(2 ** attempt, 8))
                if response is None:
                    if verbose:
                        print(f"  ❌ [{done+1:3d}/{total}] {model:<14} {prompt}  "
                              f"{pname:<20} ERROR: {last_error}")
                    done += 1
                    # Ghi nhận run thất bại và tiếp tục
                    all_runs.append({
                        "problem": pname, "model": model, "prompt": prompt,
                        "provider": "error", "parse_success": False,
                        "error": last_error,
                        "cons_precision": 0.0, "cons_recall": 0.0,
                        "dv_precision": 0.0, "dv_recall": 0.0,
                        "optimality_gap": None, "obj_rmse": 0.0, "cons_rmse": 0.0,
                        "baseline_score": 0.0, "latency_s": 0.0,
                        "input_tokens": 0, "output_tokens": 0,
                        "baseline_impl": baseline_impl,
                    })
                    results_by_model[model].append(all_runs[-1])
                    results_by_prompt[prompt].append(all_runs[-1])
                    continue


                # ── NODE 5: Solver → cand_opt_val ─────────────────────────
                cand_z, solver_status = solve_formulation(formulation, gt_prob)

                # ── NODE 6: Baseline evaluation ───────────────────────────
                # Malformed LLM output (e.g. a non-numeric rhs) must not crash
                # the whole run: it is scored as a parse failure (empty
                # candidate, worst case) and kept in the log.
                parse_ok = formulation is not None
                cand_vars: set = set()
                cand_cons: list = []
                if parse_ok:
                    try:
                        cand_vars = formulation.variables
                        cand_cons = formulation.constraints_as_funcs
                    except (ValueError, TypeError, AttributeError) as exc:
                        parse_ok = False
                        solver_status = f"parse-error:{type(exc).__name__}"
                        formulation = None
                        cand_vars, cand_cons = set(), []


                gt_con_count   = len(gt_prob.constraints)
                cand_con_count = len(cand_cons)

                # Name-based matching: ghép GT và Candidate constraint theo tên
                # gần nhất (keyword overlap), sequential fallback nếu không match
                gt_names   = [c.name for c in gt_prob.constraints]
                cand_names = [c[0] for c in cand_cons]
                matched_idx = _match_constraints(gt_names, cand_names)


                base_res = evaluator.evaluate_candidate(
                    candidate_variables        = cand_vars,
                    candidate_constraints      = cand_cons,
                    candidate_optimal_val      = cand_z,
                    matched_constraint_indices = matched_idx,
                    latency_seconds            = response.latency_s,
                    input_tokens               = response.input_tokens,
                    output_tokens              = response.output_tokens,
                    num_samples                = 100,
                )

                base_score = 50.0 * base_res.cons_precision + 50.0 * base_res.cons_recall

                # Optional second baseline definition: canonicalized
                # reference-form (refform/strong), scored on the same candidate.
                reference_form_scores = None
                if baseline_impl == "refform_strong":
                    reference_form_scores = _score_refform_strong(
                        pname, formulation, reference_by_problem[pname])

                run_data = {
                    "problem":         pname,
                    "model":           model,
                    "prompt":          prompt,
                    "provider":        response.provider,
                    "parse_success":   parse_ok,
                    "solver_status":   solver_status,
                    "cand_opt_val":    cand_z,
                    "latency_s":       response.latency_s,
                    "input_tokens":    response.input_tokens,
                    "output_tokens":   response.output_tokens,
                    "baseline_impl":   baseline_impl,
                    "model_revision":  model_revision,
                    # Baseline metrics (ra_original / src/baseline)
                    "cons_precision":  base_res.cons_precision,
                    "cons_recall":     base_res.cons_recall,
                    "dv_precision":    base_res.dv_precision,
                    "dv_recall":       base_res.dv_recall,
                    "optimality_gap":  base_res.optimality_gap,
                    "obj_rmse":        base_res.obj_rmse,
                    "cons_rmse":       base_res.cons_rmse,
                    "baseline_score":  base_score,
                    "reference_form_scores": reference_form_scores,
                }

                all_runs.append(run_data)
                results_by_model[model].append(run_data)
                results_by_prompt[prompt].append(run_data)
                done += 1

                if verbose:
                    gap_str = f"{base_res.optimality_gap:.4f}" if base_res.optimality_gap is not None else " N/A "
                    status  = "✅" if parse_ok else "❌"
                    print(
                        f"  {status} [{done:3d}/{total}] {model:<14} {prompt}  "
                        f"{pname:<20} "
                        f"P={base_res.cons_precision:.2f} R={base_res.cons_recall:.2f} "
                        f"Gap={gap_str} RMSE={base_res.cons_rmse:.3f} "
                        f"Lat={response.latency_s:.1f}s"
                    )

    return all_runs, results_by_model, results_by_prompt


def print_summary(models, prompts, results_by_model, results_by_prompt):
    print("\n" + "=" * 70)
    print("  MODEL RANKING (Baseline Score = 0.5×Cons-P + 0.5×Cons-R)")
    print("=" * 70)
    print(f"  {'Model':<16} {'Avg Score':>10} {'Cons-P':>8} {'Cons-R':>8} {'Avg Gap':>10} {'Avg Lat':>9}")
    print(f"  {'-'*65}")

    model_scores = {}
    for m in models:
        runs = results_by_model[m]
        if not runs:
            continue
        avg_score = np.mean([r["baseline_score"]  for r in runs])
        avg_p     = np.mean([r["cons_precision"]  for r in runs])
        avg_r     = np.mean([r["cons_recall"]     for r in runs])
        avg_gap   = np.mean([r["optimality_gap"]  for r in runs if r["optimality_gap"] is not None])
        avg_lat   = np.mean([r["latency_s"]       for r in runs])
        model_scores[m] = avg_score
        print(f"  {m:<16} {avg_score:>10.2f}% {avg_p:>8.2f} {avg_r:>8.2f} {avg_gap:>10.4f} {avg_lat:>8.2f}s")

    print("\n" + "=" * 70)
    print("  PROMPT RANKING")
    print("=" * 70)
    print(f"  {'Prompt':<8} {'Avg Score':>10} {'Cons-P':>8} {'Cons-R':>8}")
    print(f"  {'-'*38}")

    for p in prompts:
        runs = results_by_prompt[p]
        if not runs:
            continue
        avg_score = np.mean([r["baseline_score"] for r in runs])
        avg_p     = np.mean([r["cons_precision"] for r in runs])
        avg_r     = np.mean([r["cons_recall"]    for r in runs])
        print(f"  {p:<8} {avg_score:>10.2f}% {avg_p:>8.2f} {avg_r:>8.2f}")


def _rq_analysis(all_runs):
    """RQ3 (metric<->quality correlations) and RQ4 (model ranking stability)."""
    finite = [
        r for r in all_runs
        if r.get("optimality_gap") is not None and r.get("cons_rmse") is not None
    ]
    rq3 = {}
    if len(finite) >= 3:
        rmse = [r["cons_rmse"] for r in finite]
        gap = [r["optimality_gap"] for r in finite]
        rho, tau = RobustStatsCalculator.compute_rank_correlations(rmse, gap)
        rq3 = {"cons_rmse_vs_optimality_gap": {"spearman": rho, "kendall": tau,
                                               "n": len(finite)}}

    by_model = {}
    for r in all_runs:
        by_model.setdefault(r["model"], []).append(-r["baseline_score"])
    rq4 = ranking_stability_ci(by_model) if len(by_model) >= 2 else {}
    return {"rq3_metric_quality": rq3, "rq4_model_ranking_stability": rq4}


def main():
    parser = argparse.ArgumentParser(description="Run natural LLM evaluation (paper pipeline)")
    parser.add_argument("--model", nargs="+", default=list(ALL_MODELS),
                        help="Model name(s) understood by llm_runner._build_client "
                             "(GPT-5, Gemini, LLaMA-3.1, DeepSeek-Math, bedrock:<id>, "
                             "vllm:<hf-id>, llama3.1:8b). Mặc định: tất cả 4")
    parser.add_argument("--prompt", nargs="+", default=list(ALL_PROMPTS),
                        help="Prompt(s) (P1-P6). Mặc định: tất cả 6")
    parser.add_argument("--problem", nargs="+", default=list(ALL_PROBLEMS),
                        help="Bài toán. Mặc định: tất cả 4")
    parser.add_argument("--baseline-impl", choices=list(BASELINE_IMPLS),
                        default="ra_original",
                        help="ra_original = faithful arXiv:2510.16943 component "
                             "metrics (default for mode C); refform_strong = "
                             "canonicalized reference-form rewrite (matches mode A)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-output-tokens", type=int, default=8192,
                        help="Max tokens per LLM response (800 truncates reasoning models)")
    parser.add_argument("--model-revision", default=None,
                        help="Immutable provider/Hugging Face revision (self-host reproducibility)")
    parser.add_argument("--retries", type=int, default=1, help="Retries per LLM call")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Timeout (giây) cho mỗi LLM call (default: 300)")
    parser.add_argument("--mock",    action="store_true", help="Ép dùng mock client (offline)")
    parser.add_argument("--reuse-report", type=Path, default=None,
                        help="Reuse LLM outputs from an earlier report; no LLM call is made")
    parser.add_argument("--output", type=Path, required=True,
                        help="New JSON file; existing files are never overwritten")
    parser.add_argument("--quiet",   action="store_true", help="Không in từng run")
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; choose a new path to preserve earlier measurements")
    if args.mock:
        os.environ["LLM_USE_MOCK"] = "1"
    os.environ["OLLAMA_TIMEOUT"] = str(args.timeout)

    models   = args.model
    prompts  = args.prompt
    problems = args.problem

    if args.reuse_report is not None:
        if not args.reuse_report.exists():
            parser.error(f"Reuse report not found: {args.reuse_report}")
        payload = json.loads(args.reuse_report.read_text())
        all_runs = payload.get("all_runs", [])
        print(f"REUSE: {len(all_runs)} runs from {args.reuse_report}; no LLM call.")
        out = dict(payload)
    else:
        print("=" * 70)
        print("  NATURAL LLM EVALUATION — Refai & Ahmed (arXiv:2510.16943)")
        print("=" * 70)
        print(f"  Models : {models}")
        print(f"  Prompts: {prompts}")
        print(f"  Problems: {problems}")
        print(f"  Baseline impl: {args.baseline_impl}")
        print(f"  Total runs: {len(models) * len(prompts) * len(problems)}")
        print()

        all_runs, results_by_model, results_by_prompt = run_evaluation(
            models, prompts, problems, verbose=not args.quiet,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            model_revision=args.model_revision,
            retries=args.retries,
            baseline_impl=args.baseline_impl,
        )
        print_summary(models, prompts, results_by_model, results_by_prompt)
        out = {
            "config": {
                "models": models, "prompts": prompts, "problems": problems,
                "baseline_impl": args.baseline_impl, "temperature": args.temperature,
                "max_output_tokens": args.max_output_tokens,
                "model_revision": args.model_revision,
                "layer": "llm_output (diagnostic only; no FPR/Recall without labels)",
            },
            "summary_by_model": {
                m: {"baseline_avg": float(np.mean([r["baseline_score"] for r in results_by_model[m]]))}
                for m in models if results_by_model[m]
            },
            "summary_by_prompt": {
                p: {"baseline_avg": float(np.mean([r["baseline_score"] for r in results_by_prompt[p]]))}
                for p in prompts if results_by_prompt[p]
            },
            "all_runs": all_runs,
        }
        out["rq_analysis"] = _rq_analysis(all_runs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(out, handle, indent=2, ensure_ascii=False)
    print(f"\n  Saved to {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
