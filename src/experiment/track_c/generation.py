#!/usr/bin/env python3
"""Generate or audit the locked Track C natural-output experiment."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Iterable, Sequence

from src.benchmark.llm_generation import (
    PlanItem,
    _is_network_model,
    execute_item,
    result_path,
    shard_plan,
    validate_result_file,
)
from src.benchmark.track_c_dataset import TrackCDataset
from src.prompts.strategies import PROMPT_TEMPLATES


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = ROOT / "data" / "equiceval_track_c_10family_v1.json"
DEFAULT_OUTPUT = ROOT / "output" / "track_c_generation"


def build_track_c_plan(
    dataset: TrackCDataset,
    pool: str,
    source_ids: Sequence[int] | None,
    models: Sequence[str],
    prompts: Sequence[str],
    generation_seeds: Sequence[int],
    temperature: float = 0.1,
    max_output_tokens: int = 8192,
    model_revision: str | None = None,
    top_p: float = 0.95,
    assignment_id: str | None = None,
    operator_id: str | None = None,
) -> tuple[PlanItem, ...]:
    unknown_prompts = sorted(set(prompts) - set(PROMPT_TEMPLATES))
    if unknown_prompts:
        raise ValueError(f"Unknown prompts: {unknown_prompts}")
    if not models or not prompts or not generation_seeds:
        raise ValueError("models, prompts, and generation_seeds must be non-empty")
    if len(set(generation_seeds)) != len(generation_seeds):
        raise ValueError("generation_seeds must be distinct")
    if any(seed < 0 for seed in generation_seeds):
        raise ValueError("generation_seeds must be non-negative")
    if not 0 <= temperature <= 2:
        raise ValueError("temperature must be in [0,2]")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0,1]")
    problems = dataset.select(
        statuses=("pass",), source_ids=source_ids, pools=(pool,)
    )
    return tuple(
        PlanItem(
            problem=problem,
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            model_revision=model_revision,
            generation_seed=seed,
            top_p=top_p,
            assignment_id=assignment_id,
            operator_id=operator_id,
        )
        for problem in problems
        for model in models
        for prompt in prompts
        for seed in generation_seeds
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--pool", choices=("pilot", "test"), default="test")
    parser.add_argument("--source-id", nargs="+", type=int)
    parser.add_argument("--model", nargs="+", default=["mock"])
    parser.add_argument("--model-revision")
    parser.add_argument("--prompt", nargs="+", default=list(PROMPT_TEMPLATES))
    parser.add_argument("--seed", nargs="+", type=int, default=[42, 314159])
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--assignment-id")
    parser.add_argument("--operator-id")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-network-model", action="store_true")
    parser.add_argument("--allow-large-run", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--check-results", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.execute and args.check_results:
        raise ValueError("Choose either --execute or --check-results")
    if args.require_complete and not args.check_results:
        raise ValueError("--require-complete requires --check-results")
    dataset = TrackCDataset.load(args.dataset)
    plan = build_track_c_plan(
        dataset=dataset,
        pool=args.pool,
        source_ids=args.source_id,
        models=args.model,
        prompts=args.prompt,
        generation_seeds=args.seed,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        model_revision=args.model_revision,
        top_p=args.top_p,
        assignment_id=args.assignment_id,
        operator_id=args.operator_id,
    )
    plan = shard_plan(plan, args.shard_count, args.shard_index)
    selected = {item.problem.problem_id for item in plan}
    family_counts = Counter(item.problem.family for item in plan if item.prompt == args.prompt[0]
                            and item.model == args.model[0]
                            and item.generation_seed == args.seed[0])
    print("Track C generation plan")
    print(f"  Dataset : {dataset.path}")
    print(f"  Pool    : {args.pool}")
    print(f"  Selected: {len(selected)} independent base problems")
    print(f"  Families: {dict(sorted(family_counts.items()))}")
    print(f"  Models  : {args.model}")
    print(f"  Revision: {args.model_revision or 'UNPINNED'}")
    print(f"  Prompts : {args.prompt}")
    print(f"  Seeds   : {args.seed}")
    print(f"  Shard   : {args.shard_index}/{args.shard_count}")
    print(f"  Calls   : {len(plan)}")
    mode = (
        "EXECUTE"
        if args.execute
        else "CHECK RESULTS (no model call)"
        if args.check_results
        else "DRY-RUN (no model call)"
    )
    print(f"  Mode    : {mode}")

    if args.check_results:
        counts = {"valid": 0, "invalid": 0, "missing": 0}
        for item in plan:
            path = result_path(args.output, item)
            if not path.exists():
                counts["missing"] += 1
                continue
            issues = validate_result_file(path, item, dataset)
            if issues:
                counts["invalid"] += 1
                print(f"  INVALID {path}: {', '.join(issues)}")
            else:
                counts["valid"] += 1
        print(f"Result check: {counts}")
        return int(bool(counts["invalid"] or (args.require_complete and counts["missing"])))

    if not args.execute:
        return 0
    network_models = [model for model in args.model if _is_network_model(model)]
    if network_models and not args.allow_network_model:
        raise ValueError("Network/API models require --allow-network-model")
    if any(model.startswith("vllm:") for model in args.model) and not args.model_revision:
        raise ValueError("Executing vLLM models requires --model-revision")
    if sum("mock" not in item.model.lower() for item in plan) > 10 and not args.allow_large_run:
        raise ValueError("More than 10 real calls require --allow-large-run")

    counts = {"written": 0, "skipped_existing": 0, "failed": 0}
    for index, item in enumerate(plan, 1):
        try:
            status, path = execute_item(item, dataset, args.output)
            counts[status] += 1
            print(
                f"  [{index}/{len(plan)}] {item.problem.problem_id} "
                f"{item.model} {item.prompt} seed={item.generation_seed}: "
                f"{status} -> {path}"
            )
        except Exception as exc:
            counts["failed"] += 1
            print(
                f"  [{index}/{len(plan)}] {item.problem.problem_id}: FAILED "
                f"({type(exc).__name__}: {exc})"
            )
            if not args.continue_on_error:
                break
    print(f"Completed: {counts}")
    return int(bool(counts["failed"]))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
