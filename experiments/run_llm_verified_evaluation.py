"""Real-LLM evaluation through the verified pipeline (diagnostic schema 2.2).

Generates formulations with a real LLM (AWS Bedrock, Ollama, ...), maps each
output into the canonical IR, scores it with the verified evaluator, and writes
one auditable JSON log. Labels that cannot be independently verified stay
``null``; unresolved/unsupported outcomes are reported, never turned into
"correct". Reference models flagged as ambiguous (e.g. a missing ordering link)
are surfaced per record, so a ``disproved`` verdict is not misattributed to the
LLM.

Run from the repository root:

    # real API test
    .venv/bin/python -m experiments.run_llm_verified_evaluation \
        --model bedrock-gpt --output output/llm_verified_bedrock.json

    # re-score the same inputs without calling the API again
    .venv/bin/python -m experiments.run_llm_verified_evaluation \
        --reuse-report output/llm_verified_bedrock.json \
        --output output/llm_verified_bedrock_rescored.json

Nothing is overwritten: the output path must not exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.benchmark.llm_ir import parsed_to_canonical_ir
from src.benchmark.llm_runner import LLMRunner, LLMGenerationConfig
from src.benchmark.reference_ir import REFERENCE_IR_REGISTRY, get_reference_ir
from src.benchmark.verified_evaluation import ir_to_dict
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT, SUPPORTED_CONTRACTS
from src.prompts.strategies import PROMPT_TEMPLATES
from experiments.run_verified_evaluation import run as run_verified_evaluation

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_records(models, problems, prompts, temperature, retries, limit,
                     max_output_tokens=8192, model_revision=None):
    """Call the real LLM and return (records, generation_log)."""
    runner = LLMRunner()
    records, log = [], []
    total = len(models) * len(problems) * len(prompts)
    done = 0
    for problem in problems:
        reference_ir = get_reference_ir(problem)
        for model in models:
            for prompt in prompts:
                done += 1
                record_id = f"llm_{model}_{problem}_{prompt}".replace("/", "_")
                entry = {
                    "record_id": record_id,
                    "problem": problem,
                    "model": model,
                    "prompt": prompt,
                    "parse_ok": False,
                    "provider": None,
                    "latency_s": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "raw_output": "",
                    "error": None,
                    "parse_error": None,
                    "model_revision": model_revision,
                }
                formulation = None
                response = None
                last_error = None
                for attempt in range(1, max(1, retries) + 1):
                    try:
                        formulation, response, _ = runner.run(LLMGenerationConfig(
                            model_name=model,
                            prompt_strategy=prompt,
                            problem_name=problem,
                            temperature=temperature,
                            max_output_tokens=max_output_tokens,
                            model_revision=model_revision,
                        ))
                        last_error = None
                        break
                    except Exception as exc:  # network / provider errors
                        last_error = f"{type(exc).__name__}: {exc}"
                        time.sleep(min(2 ** attempt, 8))
                if response is not None:
                    entry.update({
                        "provider": response.provider,
                        "latency_s": response.latency_s,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "raw_output": response.raw_text or "",
                        "parse_ok": formulation is not None,
                    })
                if last_error is not None:
                    entry["error"] = last_error
                    print(f"[{done}/{total}] {model} {problem} {prompt} API-ERROR {last_error}", flush=True)
                elif formulation is None:
                    entry["parse_error"] = "no JSON formulation in output"
                    print(f"[{done}/{total}] {model} {problem} {prompt} PARSE-FAIL", flush=True)
                else:
                    cand_ir = parsed_to_canonical_ir(formulation, problem)
                    if cand_ir is None:
                        entry["parse_error"] = "canonicalization failed"
                        print(f"[{done}/{total}] {model} {problem} {prompt} CANON-FAIL", flush=True)
                    else:
                        records.append({
                            "record_id": record_id,
                            "family": problem,
                            "base_problem_name": problem,
                            "provenance": "real_llm_output",
                            "reference_ir": ir_to_dict(reference_ir),
                            "candidate_ir": ir_to_dict(cand_ir),
                        })
                        print(
                            f"[{done}/{total}] {model} {problem} {prompt} "
                            f"OK lat={response.latency_s:.1f}s tokens={response.output_tokens}",
                            flush=True,
                        )
                log.append(entry)
                if limit and done >= limit:
                    return records, log
    return records, log


def records_from_report(report):
    """Rebuild scoring records from an earlier report (compact dataset first)."""
    if report.get("dataset"):
        return list(report["dataset"])
    seen = {}
    for row in report.get("results", []):
        inp = row.get("input", {})
        rid = inp.get("record_id") or inp.get("base_problem_name")
        if rid and rid not in seen:
            seen[rid] = {
                "record_id": rid,
                "family": inp.get("base_problem_name", inp.get("family")),
                "base_problem_name": inp.get("base_problem_name"),
                "provenance": "real_llm_output",
                "reference_ir": inp["reference_ir"],
                "candidate_ir": inp["candidate_ir"],
            }
    return list(seen.values())


def _verdict_counts(results):
    counts = {}
    for row in results:
        verdict = row["diagnostic"]["verdict"]
        counts[verdict] = counts.get(verdict, 0) + 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", default=["bedrock-gpt"],
                        help="Model name(s) understood by src/benchmark/llm_runner.py")
    parser.add_argument("--problem", nargs="+", default=list(REFERENCE_IR_REGISTRY.keys()))
    parser.add_argument("--prompt", nargs="+", default=list(PROMPT_TEMPLATES.keys()))
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-output-tokens", type=int, default=8192,
                        help="Max tokens per LLM response (800 truncates reasoning models)")
    parser.add_argument("--model-revision", default=None,
                        help="Immutable provider/Hugging Face revision (self-host reproducibility)")
    parser.add_argument("--retries", type=int, default=1, help="Retries per LLM call")
    parser.add_argument("--budgets", nargs="+", type=float, default=[1.0, 5.0])
    parser.add_argument("--modes", nargs="+",
                        choices=["direct_only", "certificates", "early_stop"],
                        default=["certificates", "early_stop"])
    parser.add_argument("--contract", choices=SUPPORTED_CONTRACTS,
                        default=PRIMARY_EQUIVAFORMULATION_CONTRACT)
    parser.add_argument("--limit", type=int, help="Stop after N LLM calls (smoke test)")
    parser.add_argument("--reuse-report", type=Path,
                        help="Re-score an existing report's inputs; no LLM call is made")
    parser.add_argument("--generations", type=Path,
                        help="Load pre-generated records ({records:[...]} or a list) "
                             "and score them; no LLM call is made")
    parser.add_argument("--output", type=Path, required=True,
                        help="New JSON file; existing files are never overwritten")
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output already exists; choose a new path to preserve earlier measurements")

    if args.reuse_report is not None and args.generations is not None:
        parser.error("--reuse-report and --generations are mutually exclusive")

    if args.reuse_report is not None:
        if not args.reuse_report.exists():
            parser.error(f"Reuse report not found: {args.reuse_report}")
        existing = json.loads(args.reuse_report.read_text())
        records = records_from_report(existing)
        generation_log = existing.get("generation", {}).get("records", [])
        gen_seconds = existing.get("generation", {}).get("seconds", 0.0)
        source_report = str(args.reuse_report)
        print(f"REUSE: {len(records)} records from {args.reuse_report}; no API call.", flush=True)
    elif args.generations is not None:
        if not args.generations.exists():
            parser.error(f"Generations file not found: {args.generations}")
        payload = json.loads(args.generations.read_text())
        records = payload if isinstance(payload, list) else payload.get(
            "records", payload.get("dataset", []))
        generation_log = payload.get("generation", {}).get("records", []) if isinstance(payload, dict) else []
        gen_seconds = 0.0
        source_report = str(args.generations)
        print(f"GENERATIONS: {len(records)} pre-generated records from {args.generations}; no API call.",
              flush=True)
    else:
        if "mock" in " ".join(m.lower() for m in args.model):
            print("REFUSING: --model contains 'mock'; a real test requires a real provider.",
                  file=sys.stderr)
            return 2
        source_report = None
        print("=" * 78)
        print("  REAL LLM -> VERIFIED EVALUATOR (schema 2.2)")
        print(f"  models={args.model} problems={args.problem} prompts={args.prompt}")
        print(f"  budgets={args.budgets} modes={args.modes} contract={args.contract}")
        print("=" * 78, flush=True)
        t0 = time.time()
        records, generation_log = generate_records(
            args.model, args.problem, args.prompt,
            args.temperature, args.retries, args.limit,
            max_output_tokens=args.max_output_tokens,
            model_revision=args.model_revision,
        )
        gen_seconds = time.time() - t0
        print(f"\nGenerated {len(generation_log)} LLM outputs; {len(records)} usable "
              f"({gen_seconds:.1f}s).", flush=True)

    report = run_verified_evaluation(
        records, args.budgets, args.contract, args.modes,
    ) if records else {"config": {}, "results": [], "summaries": []}

    # Surface reference-model ambiguity per record (paper §7.4): a disproved
    # verdict against an ambiguous reference is not an LLM mistake.
    audits = {}
    audited_records = set()
    dataset = {}
    for row in report.get("results", []):
        inp = row.get("input", {})
        audit = (inp.get("reference_ir", {}).get("metadata", {}) or {}).get("audit")
        row["reference_audit"] = audit
        row["reference_ambiguous"] = bool(audit)
        rid = row.get("record_id") or inp.get("record_id") or inp.get("base_problem_name")
        if rid and rid not in dataset:
            dataset[rid] = {
                "record_id": rid,
                "family": inp.get("base_problem_name", inp.get("family")),
                "base_problem_name": inp.get("base_problem_name"),
                "provenance": "real_llm_output",
                "reference_ir": inp.get("reference_ir"),
                "candidate_ir": inp.get("candidate_ir"),
            }
        code = (audit or {}).get("reason_code", "audit")
        if audit and rid not in audited_records:
            audited_records.add(rid)
            audits[code] = audits.get(code, 0) + 1
        # Inputs are stored once in `dataset`; drop the per-row duplicate.
        row.pop("input", None)
    report["dataset"] = list(dataset.values())

    report["generation"] = {
        "model": args.model,
        "temperature": args.temperature,
        "max_output_tokens": args.max_output_tokens,
        "model_revision": args.model_revision,
        "provider_note": "real API; no mock" if source_report is None else "reused report",
        "seconds": gen_seconds,
        "records": generation_log,
        "summary": {
            "total": len(generation_log),
            "scored": len(records),
            "parse_ok": sum(1 for e in generation_log if e.get("parse_ok")),
            "parse_fail": sum(1 for e in generation_log if e.get("parse_error")),
            "errors": sum(1 for e in generation_log if e.get("error")),
        },
    }
    if source_report is not None:
        report["generation"]["reused_from"] = source_report
    report["reference_audits"] = audits
    report["config"]["llm_runner_sha256"] = _sha256(ROOT / "src/benchmark/llm_runner.py")
    report["config"]["llm_ir_sha256"] = _sha256(ROOT / "src/benchmark/llm_ir.py")
    report["config"]["run_script_sha256"] = _sha256(Path(__file__))
    report["config"]["platform"] = platform.platform()
    report["config"]["created_utc"] = datetime.now(timezone.utc).isoformat()

    report["verdict_counts_by_mode"] = {}
    for summary in report["summaries"]:
        rows = [r for r in report["results"]
                if r["mode"] == summary["mode"] and r["seconds"] == summary["seconds"]]
        report["verdict_counts_by_mode"][f"{summary['mode']}@{summary['seconds']}s"] = _verdict_counts(rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)

    print("\n" + "=" * 78)
    print(f"Saved -> {args.output}")
    gs = report["generation"]["summary"]
    print(f"LLM calls: {gs['total']}  parse_ok={gs['parse_ok']}  "
          f"parse_fail={gs['parse_fail']}  errors={gs['errors']}")
    if audits:
        print(f"Reference ambiguities: {audits}")
    for key, counts in report["verdict_counts_by_mode"].items():
        print(f"  {key:<26} {counts}")
    for summary in report["summaries"]:
        ex = summary["exact_acceptance"]
        print(f"  [{summary['mode']}@{summary['seconds']}s] "
              f"false_alarm={ex['false_alarm_rate']['value']} "
              f"recall={ex['error_recall']['value']} "
              f"unresolved={ex['unresolved_rate']['value']} "
              f"unsupported={ex['unsupported_rate']['value']} "
              f"unverified_labels={ex['unverified_labels']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
