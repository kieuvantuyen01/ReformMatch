#!/usr/bin/env python3
"""Evaluate Core and verified LLM-proposal mapping variants on one frozen pair set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark.analysis import paired_difference_ci
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.llm_mapping import (
    CachedMappingProposalProvider,
    LLMMappingProposalProvider,
)
from src.equiceval.mapping_config import (
    DEFAULT_HYBRID_MAPPING_CONFIG,
    HybridMappingConfig,
    MappingConfig,
)
from src.equiceval.metrics import decision_metrics, llm_mapping_metrics
from src.experiment.adapters.common import load_pairs
from src.experiment.adapters.equiceval_adapter import EquiCEvalAdapter
from src.llm.bedrock import BedrockClient
from src.llm.vllm import VLLMClient


VARIANT_ORDER = ("core", "hybrid_qwen", "hybrid_gpt_oss", "hybrid_cascade")


def _git_state():
    def command(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, text=True, check=True,
                capture_output=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {
        "commit": command("rev-parse", "HEAD"),
        "dirty": bool(command("status", "--porcelain")),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _correct(label, verdict):
    return float(
        (label is True and verdict == "certified")
        or (label is False and verdict == "disproved")
    )


def _paired(pairs, candidate, core, seed):
    rows = [
        (pair, a, b)
        for pair, a, b in zip(pairs, candidate, core)
        if pair.label is not None
    ]
    return paired_difference_ci(
        [_correct(pair.label, a.diagnostics["verdict"]) for pair, a, _ in rows],
        [_correct(pair.label, b.diagnostics["verdict"]) for pair, _, b in rows],
        [pair.base_instance_id or pair.family or pair.pair_id for pair, _, _ in rows],
        seed=seed,
    )


def _build_providers(config, args, needed):
    prompt = config.resolve_path(config.prompt_path, REPO_ROOT)
    schema = config.resolve_path(config.proposal_schema_path, REPO_ROOT)
    cache = config.resolve_path(config.cache_dir, REPO_ROOT)
    providers = {}
    for provider_id in config.cascade_order:
        if provider_id not in needed:
            continue
        item = config.providers[provider_id]
        if item.provider == "vllm-openai-compatible":
            client = VLLMClient(
                model_name=item.model_id,
                temperature=config.temperature,
                max_tokens=config.max_output_tokens,
                seed=item.seed or 42,
                top_p=config.top_p,
                base_url=args.qwen_base_url,
                disable_thinking=bool(item.disable_thinking),
            )
            input_rate = output_rate = None
        else:
            client = BedrockClient(
                model_id=item.model_id,
                temperature=config.temperature,
                max_tokens=config.max_output_tokens,
                top_p=config.top_p,
                region_name=item.region,
                technical_retries=config.technical_retries,
                offline=bool(getattr(args, "cache_only", False)),
            )
            input_rate = args.gpt_input_rate
            output_rate = args.gpt_output_rate
        providers[provider_id] = LLMMappingProposalProvider(
            client,
            provider_id=provider_id,
            model_revision=item.revision,
            prompt_path=prompt,
            schema_path=schema,
            cache_dir=cache / provider_id,
            max_proposals=config.max_proposals_per_call,
            input_usd_per_million_tokens=input_rate,
            output_usd_per_million_tokens=output_rate,
        )
    return providers


def _score(adapter, pairs, name, progress_every):
    decisions = []
    started = time.monotonic()
    for index, pair in enumerate(pairs, start=1):
        decisions.append(adapter.score(pair))
        if progress_every and (index % progress_every == 0 or index == len(pairs)):
            print(
                f"[progress] {name} {index}/{len(pairs)} "
                f"elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )
    return decisions


def _method_block(pairs, decisions):
    labels = [pair.label for pair in pairs]
    verdicts = [decision.diagnostics["verdict"] for decision in decisions]
    diagnostics = [decision.diagnostics for decision in decisions]
    llm = llm_mapping_metrics(diagnostics)
    compact_decisions = []
    for pair, decision in zip(pairs, decisions):
        diagnostic = decision.diagnostics or {}
        synthesis = diagnostic.get("mapping_synthesis") or {}
        fallback = synthesis.get("llm_fallback")
        record = {
            "pair_id": pair.pair_id,
            "base_instance_id": pair.base_instance_id,
            "family": pair.family,
            "label": pair.label,
            "verdict": diagnostic.get("verdict"),
            "decision_scope": diagnostic.get("decision_scope"),
            "replay_status": diagnostic.get("replay_status"),
            "proof_check_reason": diagnostic.get("proof_check_reason"),
            "unreplayed_verdict": diagnostic.get("unreplayed_verdict"),
            "model": pair.model,
            "correct": (
                bool(_correct(pair.label, diagnostic.get("verdict")))
                if pair.label is not None else None
            ),
            "reason": diagnostic.get("reason"),
            "cascade_stage": synthesis.get("cascade_stage"),
            "solver_calls": decision.cost.get("solver_calls", 0),
            "elapsed_seconds": decision.cost.get("elapsed_seconds", 0),
        }
        if isinstance(fallback, dict):
            record["llm_fallback"] = {
                key: fallback.get(key)
                for key in (
                    "status", "reason", "proposals_returned",
                    "proposals_compiled", "verified_rescues",
                    "provider_attempts", "trace",
                )
            }
        compact_decisions.append(record)
    return {
        "metrics": decision_metrics(labels, verdicts),
        "numerical_metrics": decision_metrics(labels, verdicts, accept_numerical=True),
        "llm_mapping": llm,
        "cost": {
            "elapsed_seconds": sum(d.cost.get("elapsed_seconds", 0) for d in decisions),
            "solver_calls": sum(d.cost.get("solver_calls", 0) for d in decisions),
            # These are deduplicated by request fingerprint. Cache hits must
            # not be billed again merely because several pairs share one IR.
            "llm_input_tokens": llm["input_tokens"],
            "llm_output_tokens": llm["output_tokens"],
            "llm_latency_seconds": llm["latency_seconds"],
            "llm_cost_usd": llm["cost_usd"],
        },
        "decisions": compact_decisions,
    }


def _certificate_manifest(config, pairs, scored):
    records = []
    for method_name, decisions in scored.items():
        for pair, decision in zip(pairs, decisions):
            diagnostic = decision.diagnostics or {}
            certificate = diagnostic.get("mapping_certificate") or {}
            if not certificate.get("proposal_provenance"):
                continue
            records.append({
                "method": method_name,
                "pair_id": pair.pair_id,
                "base_instance_id": pair.base_instance_id,
                "family": pair.family,
                "label": pair.label,
                "verdict": diagnostic.get("verdict"),
                "mapping_certificate": certificate,
            })
    return {
        "schema_version": "equiceval-hybrid-certificate-manifest-v1",
        "config": dict(config),
        "certificate_count": len(records),
        "records": records,
    }


def _fmt(value):
    if isinstance(value, dict):
        value = value.get("value")
    return "n/a" if value is None else f"{value:.3f}"


def _markdown(report):
    lines = [
        "# Verified LLM mapping ablation",
        "",
        f"- Dataset role: `{report['config']['dataset_role']}`",
        f"- Pairs: {report['config']['n_pairs']}",
        f"- Pair SHA-256: `{report['config']['pairs_sha256']}`",
        f"- Hybrid config SHA-256: `{report['config']['hybrid_config_sha256']}`",
        "",
        "LLMs propose mappings only. Every accepted mapping is checked by the same "
        "two-way verifier as EquiCEval-Core; rejected proposals remain unresolved.",
        "",
        "| Method | FPR | Recall | FAR | Correct coverage | Proposal validity | Verified rescue | Input tokens | Cost (USD) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in VARIANT_ORDER:
        if name not in report["methods"]:
            continue
        block = report["methods"][name]
        metrics = block["metrics"]
        llm = block["llm_mapping"]
        lines.append(
            f"| {name} | {_fmt(metrics['false_alarm_rate'])} | "
            f"{_fmt(metrics['error_recall'])} | "
            f"{_fmt(metrics['false_acceptance_rate'])} | "
            f"{_fmt(metrics['correct_decision_coverage'])} | "
            f"{_fmt(llm['proposal_validity_rate'])} | "
            f"{_fmt(llm['verified_rescue_rate'])} | "
            f"{block['cost']['llm_input_tokens']} | "
            f"{_fmt(block['cost']['llm_cost_usd'])} |"
        )
    lines += ["", "## Paired correct-decision coverage versus Core", ""]
    for name, interval in report["paired_vs_core"].items():
        lines.append(
            f"- `{name}`: {interval['observed']:.3f} "
            f"[{interval['ci_lower']:.3f}, {interval['ci_upper']:.3f}] "
            f"over {interval['n_clusters']} base-problem clusters."
        )
    lines += [
        "",
        "## Interpretation gate",
        "",
        "Do not call a Hybrid variant superior unless it has no observed false "
        "decision, every rescued decision replays, and the paired 95% interval "
        "for correct-decision coverage lies entirely above zero on the frozen holdout.",
        "",
    ]
    return "\n".join(lines)


def _latex(report):
    labels = {
        "core": r"\method-Core",
        "hybrid_qwen": r"\method-Hybrid (Qwen)",
        "hybrid_gpt_oss": r"\method-Hybrid (GPT-OSS)",
        "hybrid_cascade": r"\method-Hybrid (Cascade)",
    }
    lines = [
        r"\begin{table}[t]",
        r"\caption{Verified mapping-proposal ablation. Proposal validity counts proposals that pass schema, type, and compilation checks. A verified rescue must also pass the two-way verifier.}",
        r"\label{tab:hybrid-mapping-ablation}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Method & FPR$\downarrow$ & Recall$\uparrow$ & FAR$\downarrow$ & Correct cov.$\uparrow$ & Proposal valid$\uparrow$ & Rescue$\uparrow$ \\",
        r"\midrule",
    ]
    for name in VARIANT_ORDER:
        if name not in report["methods"]:
            continue
        block = report["methods"][name]
        metrics = block["metrics"]
        llm = block["llm_mapping"]
        lines.append(
            f"{labels[name]} & {_fmt(metrics['false_alarm_rate'])} & "
            f"{_fmt(metrics['error_recall'])} & "
            f"{_fmt(metrics['false_acceptance_rate'])} & "
            f"{_fmt(metrics['correct_decision_coverage'])} & "
            f"{_fmt(llm['proposal_validity_rate'])} & "
            f"{_fmt(llm['verified_rescue_rate'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _refuse_overwrite(parser, *paths):
    existing = [str(path) for path in paths if path is not None and path.exists()]
    if existing:
        parser.error(
            "Refusing to overwrite an existing result artifact: "
            + ", ".join(existing)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--hybrid-config", type=Path, default=DEFAULT_HYBRID_MAPPING_CONFIG)
    parser.add_argument(
        "--variants", default=",".join(VARIANT_ORDER),
        help="Comma-separated subset of core,hybrid_qwen,hybrid_gpt_oss,hybrid_cascade",
    )
    parser.add_argument("--dataset-role", choices=("development", "holdout"),
                        default="development")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--certificate-manifest", type=Path,
        help=(
            "Compact replay artifact containing only LLM-rescued mapping "
            "certificates; existing files are never overwritten"
        ),
    )
    parser.add_argument(
        "--latex-table", type=Path,
        help="Optional generated LaTeX table; existing files are never overwritten",
    )
    parser.add_argument("--qwen-base-url")
    parser.add_argument("--gpt-input-rate", type=float)
    parser.add_argument("--gpt-output-rate", type=float)
    parser.add_argument(
        "--feasibility-prescreen", action="store_true",
        help=(
            "Conclude faulty when exactly one side has an empty feasible set, "
            "proved by an infeasible LP relaxation (experiment, §7.1)"
        ),
    )
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    requested_variants = tuple(
        item.strip() for item in args.variants.split(",") if item.strip()
    )
    unknown = set(requested_variants) - set(VARIANT_ORDER)
    if unknown:
        parser.error(f"Unknown variants: {sorted(unknown)}")
    if "core" not in requested_variants:
        parser.error("--variants must include core for paired comparisons")
    variants = tuple(name for name in VARIANT_ORDER if name in requested_variants)
    if (args.gpt_input_rate is None) != (args.gpt_output_rate is None):
        parser.error("Provide both GPT-OSS token rates or neither")
    _refuse_overwrite(
        parser, args.output, args.report, args.latex_table,
        args.certificate_manifest,
    )

    git = _git_state()
    if args.dataset_role == "holdout" and git["dirty"]:
        parser.error("Holdout evaluation requires a clean Git worktree")

    hybrid_config = HybridMappingConfig.load(args.hybrid_config)
    core_config_path = hybrid_config.resolve_path(hybrid_config.core_config, REPO_ROOT)
    prompt_path = hybrid_config.resolve_path(hybrid_config.prompt_path, REPO_ROOT)
    proposal_schema_path = hybrid_config.resolve_path(
        hybrid_config.proposal_schema_path, REPO_ROOT
    )
    core_config = MappingConfig.load(core_config_path)
    needed_providers = set()
    if "hybrid_qwen" in variants or "hybrid_cascade" in variants:
        needed_providers.add("qwen3_8b")
    if "hybrid_gpt_oss" in variants or "hybrid_cascade" in variants:
        needed_providers.add("gpt_oss_120b")
    providers = _build_providers(hybrid_config, args, needed_providers)
    pairs = load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    if not pairs:
        parser.error("Pair file is empty")

    adapters = {"core": EquiCEvalAdapter(
        mapping_mode="graph_cegis", mapping_config=core_config,
        feasibility_prescreen=args.feasibility_prescreen,
    )}
    if "hybrid_qwen" in variants:
        adapters["hybrid_qwen"] = EquiCEvalAdapter(
            mapping_mode="hybrid_llm", mapping_config=core_config,
            feasibility_prescreen=args.feasibility_prescreen,
            mapping_proposal_providers=[providers["qwen3_8b"]],
        )
    if "hybrid_gpt_oss" in variants:
        adapters["hybrid_gpt_oss"] = EquiCEvalAdapter(
            mapping_mode="hybrid_llm", mapping_config=core_config,
            feasibility_prescreen=args.feasibility_prescreen,
            mapping_proposal_providers=[providers["gpt_oss_120b"]],
        )
    if "hybrid_cascade" in variants:
        adapters["hybrid_cascade"] = EquiCEvalAdapter(
            mapping_mode="hybrid_llm", mapping_config=core_config,
            feasibility_prescreen=args.feasibility_prescreen,
            mapping_proposal_providers=[
                CachedMappingProposalProvider(providers[name])
                for name in hybrid_config.cascade_order
            ],
        )
    scored = {
        name: _score(adapters[name], pairs, name, args.progress_every)
        for name in variants
    }
    report_config = {
        "pairs": str(args.pairs),
        "pairs_sha256": _sha256(args.pairs),
        "n_pairs": len(pairs),
        "dataset_role": args.dataset_role,
        "hybrid_config": str(args.hybrid_config),
        "hybrid_config_sha256": hybrid_config.digest(),
        "prompt": str(prompt_path),
        "prompt_sha256": _sha256(prompt_path),
        "proposal_schema": str(proposal_schema_path),
        "proposal_schema_sha256": _sha256(proposal_schema_path),
        "core_config": str(core_config_path),
        "core_config_sha256": core_config.digest(),
        "variants": list(variants),
        "feasibility_prescreen": bool(args.feasibility_prescreen),
        "providers": {
            provider_id: {
                "provider": provider.provider,
                "model_id": provider.model_id,
                "revision": provider.revision,
                "region": provider.region,
                "service_tier": provider.service_tier,
            }
            for provider_id, provider in hybrid_config.providers.items()
        },
    }
    report = {
        "schema_version": "equiceval-hybrid-mapping-evaluation-v2",
        "config": report_config,
        "methods": {
            name: _method_block(pairs, decisions)
            for name, decisions in scored.items()
        },
        "paired_vs_core": {
            name: _paired(pairs, decisions, scored["core"], args.seed)
            for name, decisions in scored.items()
            if name != "core"
        },
        "manifest": {"git": git},
        "artifact_policy": {
            "decision_records": "compact; solver certificates omitted",
            "raw_llm_responses": "content-addressed provider cache",
            "replay_certificates": (
                str(args.certificate_manifest)
                if args.certificate_manifest is not None else None
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(_markdown(report), encoding="utf-8")
    if args.latex_table:
        args.latex_table.parent.mkdir(parents=True, exist_ok=True)
        args.latex_table.write_text(_latex(report), encoding="utf-8")
    if args.certificate_manifest:
        certificates = _certificate_manifest(report_config, pairs, scored)
        args.certificate_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.certificate_manifest.write_text(
            json.dumps(certificates, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    print(f"Saved {args.output} ({len(pairs)} pairs; variants={','.join(variants)})")


if __name__ == "__main__":
    main()
