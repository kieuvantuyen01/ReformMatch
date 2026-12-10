#!/usr/bin/env python3
"""Paired ablation of legacy, graph-only, and graph+CEGIS mapping.

The same frozen, human-labelled pairs are scored by all three variants.  The output
contains paper-ready FPR/Recall/coverage metrics, mapping-search diagnostics,
cost, and a paired clustered-bootstrap interval on correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow ``python experiments/evaluate_mapping_extension.py`` from the repo root
# without requiring callers to know Python's package-path rules.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmark.analysis import paired_difference_ci
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.mapping_config import (
    DEFAULT_GRAPH_CEGIS_CONFIG,
    MappingConfig,
)
from src.equiceval.metrics import mapping_synthesis_metrics
from src.experiment.adapters import EquiCEvalAdapter
from src.experiment.adapters.common import fairness_metrics, load_pairs


def _git_state():
    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], check=True, text=True, capture_output=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _score_all(adapter, pairs, label, progress_every=0):
    """Score every pair; optionally print coarse progress for long runs.

    ``progress_every`` is pure observability: it does not change any decision or
    metric, so it is recorded in the report but never treated as a hyperparameter.
    """
    started = time.monotonic()
    decisions = []
    total = len(pairs)
    for index, pair in enumerate(pairs, start=1):
        decisions.append(adapter.score(pair))
        if progress_every and (index % progress_every == 0 or index == total):
            print(
                f"[progress] {label} {index}/{total} "
                f"elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )
    return decisions


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _solver_versions():
    versions = {}
    for package in ("highspy", "pyscipopt", "pulp"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _require_human_labels(raw, parser):
    records = raw.get("pairs") or raw.get("records") if isinstance(raw, dict) else raw
    records = records or []
    missing = []
    for record in records:
        label = record.get("label", record.get("is_semantically_equivalent"))
        if label is not None and not record.get("gold_label_provenance"):
            missing.append(record.get("pair_id") or record.get("record_id"))
    if missing:
        parser.error(
            "Refusing non-human gold labels: records with a label must contain "
            f"gold_label_provenance. First records: {missing[:5]}"
        )


def _correctness(label, outcome, numerical=False):
    if label is False:
        return float(outcome == "faulty")
    accepted = {"equivalent", "tolerance"} if numerical else {"equivalent"}
    return float(label is True and outcome in accepted)


def _paired(pairs, graph, legacy, numerical, seed):
    rows = [
        (pair, graph_decision, legacy_decision)
        for pair, graph_decision, legacy_decision in zip(pairs, graph, legacy)
        if pair.label is not None
    ]
    return paired_difference_ci(
        [_correctness(pair.label, a.outcome, numerical) for pair, a, _ in rows],
        [_correctness(pair.label, b.outcome, numerical) for pair, _, b in rows],
        [pair.base_instance_id or pair.family or pair.pair_id for pair, _, _ in rows],
        seed=seed,
    )


def _method_block(labels, decisions):
    diagnostics = [decision.diagnostics or {} for decision in decisions]
    return {
        "metrics_exact": fairness_metrics(
            labels, decisions, certificate_capable=True
        ),
        "metrics_numerical": fairness_metrics(
            labels, decisions, accept_numerical=True, certificate_capable=True
        ),
        "mapping": mapping_synthesis_metrics(diagnostics),
        "cost": {
            "elapsed_seconds_total": sum(
                (decision.cost or {}).get("elapsed_seconds", 0) for decision in decisions
            ),
            "solver_calls_total": sum(
                (decision.cost or {}).get("solver_calls", 0) for decision in decisions
            ),
        },
        "decisions": [decision.__dict__ for decision in decisions],
    }


def _fmt(rate):
    value = rate.get("value") if isinstance(rate, dict) else rate
    return "n/a" if value is None else f"{value:.3f}"


def _fraction(rate):
    if not isinstance(rate, dict) or rate.get("value") is None:
        return "n/a"
    return f"{rate['numerator']}/{rate['denominator']} ({rate['value']:.3f})"


def _markdown(report):
    lines = [
        "# Mapping extension ablation",
        "",
        f"- Vai trò dữ liệu: **{report['config']['dataset_role']}**",
        f"- Số cặp: {report['config']['n_pairs']}",
        f"- SHA-256 dữ liệu: `{report['config']['pairs_sha256']}`",
        f"- SHA-256 config đã resolve: `{report['config']['mapping_config_sha256']}`",
        f"- Commit: `{report['manifest']['git']['commit']}` "
        f"(dirty={report['manifest']['git']['dirty']})",
        "",
        "Cùng một tập cặp bài toán đã gán nhãn bởi người được chạy ba lần: "
        "mapping cũ (`legacy`) và hai biến thể mapping mới. Biến thể `graph_no_feedback` "
        "dùng cùng graph/grammar nhưng không dùng phản ví dụ đã học để lọc giả thuyết sau.",
        "",
        "| Cấu hình | FPR | Recall | Quyết định được | Chọn được mapping | Mapping được chứng nhận | Pruned bởi feedback | Solver calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("legacy", "graph_no_feedback", "graph_cegis"):
        block = report["methods"][name]
        metrics = block["metrics_exact"]
        mapping = block["mapping"]
        lines.append(
            f"| {name} | {_fmt(metrics['false_alarm_rate'])} | "
            f"{_fmt(metrics['error_recall'])} | "
            f"{_fmt(metrics['decision_coverage_exact'])} | "
            f"{_fmt(mapping['selected_mapping_coverage'])} | "
            f"{_fmt(mapping['semantically_certified_mapping_coverage'])} | "
            f"{mapping['hypotheses_pruned_by_feedback']} | "
            f"{block['cost']['solver_calls_total']} |"
        )
    paired = report["paired_correctness_difference_graph_minus_legacy"]
    exact = paired["exact"]
    numerical = paired["numerical"]
    lines += [
        "",
        "## Chênh lệch ghép cặp (graph_cegis − legacy)",
        "",
        f"- Exact correctness: {exact['observed']:.3f} "
        f"[{_fmt(exact.get('ci_lower'))}, {_fmt(exact.get('ci_upper'))}].",
        f"- Numerical correctness: {numerical['observed']:.3f} "
        f"[{_fmt(numerical.get('ci_lower'))}, {_fmt(numerical.get('ci_upper'))}].",
        "- Khoảng tin cậy dùng bootstrap theo cụm bài toán gốc; không tách các "
        "output phụ thuộc nhau thành mẫu độc lập.",
    ]
    feedback = report[
        "paired_correctness_difference_cegis_minus_graph_no_feedback"
    ]
    feedback_exact = feedback["exact"]
    calls_without = report["methods"]["graph_no_feedback"]["cost"][
        "solver_calls_total"
    ]
    calls_with = report["methods"]["graph_cegis"]["cost"]["solver_calls_total"]
    saved = calls_without - calls_with
    saving_rate = saved / calls_without if calls_without else None
    lines += [
        "",
        "## Tác dụng riêng của counterexample feedback",
        "",
        f"- Chênh lệch exact correctness (CEGIS − graph không feedback): "
        f"{feedback_exact['observed']:.3f} "
        f"[{_fmt(feedback_exact.get('ci_lower'))}, "
        f"{_fmt(feedback_exact.get('ci_upper'))}].",
        f"- Solver calls giảm {saved} lần"
        + (f" ({saving_rate:.1%})." if saving_rate is not None else "."),
        "",
        "## Cách đọc",
        "",
        "- `Chọn được mapping`: hệ thống tìm được một phép chiếu hoàn chỉnh.",
        "- `Mapping được chứng nhận`: phép chiếu còn vượt qua kiểm tra ngữ nghĩa hai chiều.",
        "- Mapping mơ hồ được giữ là `unresolved`, không ép thành đúng hoặc sai.",
        "",
    ]
    for name in ("legacy", "graph_no_feedback", "graph_cegis"):
        reasons = report["methods"][name]["metrics_exact"].get("none_reasons") or {}
        lines += [f"## Abstention theo lý do: {name}", ""]
        if reasons:
            lines += ["| Lý do | Số lượng |", "|---|---:|"]
            lines.extend(f"| `{reason}` | {count} |" for reason, count in sorted(reasons.items()))
        else:
            lines.append("Không có abstention được ghi nhận.")
        lines.append("")
    return "\n".join(lines)


def _latex_table(report):
    role = report["config"]["dataset_role"]
    if role == "holdout":
        caption = (
            "Paired mapping ablation on the frozen natural-LLM holdout. "
            "All methods use the same human labels and base-problem split."
        )
    else:
        caption = (
            "Paired mapping ablation on Track C development data. "
            "These data were used during method development and are not an independent test."
        )
    labels = {
        "legacy": r"\method{} (legacy)",
        "graph_no_feedback": r"\method{} (graph, no feedback)",
        "graph_cegis": r"\method{} (graph+CEGIS)",
    }
    lines = [
        r"\begin{table}[t]",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:mapping-ablation-{role}}}",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & FPR$\downarrow$ & Recall$\uparrow$ & Decision cov.$\uparrow$ & Cert. map cov.$\uparrow$ & Solver calls$\downarrow$ \\",
        r"\midrule",
    ]
    for name in ("legacy", "graph_no_feedback", "graph_cegis"):
        block = report["methods"][name]
        metrics = block["metrics_exact"]
        mapping = block["mapping"]
        lines.append(
            f"{labels[name]} & {_fmt(metrics['false_alarm_rate'])} & "
            f"{_fmt(metrics['error_recall'])} & "
            f"{_fmt(metrics['decision_coverage_exact'])} & "
            f"{_fmt(mapping['semantically_certified_mapping_coverage'])} & "
            f"{block['cost']['solver_calls_total']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--latex-table", type=Path)
    parser.add_argument(
        "--mapping-config", type=Path, default=DEFAULT_GRAPH_CEGIS_CONFIG,
        help="Versioned graph+CEGIS configuration JSON",
    )
    parser.add_argument(
        "--dataset-role", choices=["development", "holdout"],
        default="development",
        help="Holdout runs require a clean Git worktree and forbid CLI overrides",
    )
    parser.add_argument(
        "--seconds", type=float, default=None,
        help="Development-only override of solver_timeout_seconds",
    )
    parser.add_argument(
        "--mapping-max-hypotheses", type=int, default=None,
        help="Development-only override of max_hypotheses",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--progress-every", type=int, default=0,
        help="Print coarse progress every N pairs (observability only; not a hyperparameter)",
    )
    parser.add_argument("--contract", default=PRIMARY_EQUIVAFORMULATION_CONTRACT)
    args = parser.parse_args()

    output_paths = [args.output, args.report, args.latex_table]
    if any(path is not None and path.exists() for path in output_paths):
        parser.error("Output already exists; choose a new path")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.mapping_max_hypotheses is not None and args.mapping_max_hypotheses < 1:
        parser.error("--mapping-max-hypotheses must be positive")

    git_state = _git_state()
    if args.dataset_role == "holdout":
        if git_state["dirty"]:
            parser.error(
                "Holdout scoring requires a clean Git worktree. Commit the frozen "
                "code/config first; never tune the method while viewing holdout results."
            )
        if args.seconds is not None or args.mapping_max_hypotheses is not None:
            parser.error(
                "Holdout scoring forbids CLI hyperparameter overrides; edit, review, "
                "and commit a versioned config before opening the holdout."
            )
    try:
        base_config = MappingConfig.load(args.mapping_config)
        resolved_config = base_config.with_overrides(
            solver_timeout_seconds=args.seconds,
            max_hypotheses=args.mapping_max_hypotheses,
        )
    except ValueError as exc:
        parser.error(str(exc))

    raw = json.loads(args.pairs.read_text(encoding="utf-8"))
    _require_human_labels(raw, parser)
    pairs = load_pairs(args.pairs, args.contract)
    if not pairs:
        parser.error("No pairs found")

    timeout = resolved_config.solver_timeout_seconds
    legacy_adapter = EquiCEvalAdapter(seconds=timeout, mapping_mode="legacy")
    graph_no_feedback_adapter = EquiCEvalAdapter(
        mapping_mode="graph_cegis",
        mapping_config=resolved_config.with_overrides(counterexample_feedback=False),
    )
    graph_adapter = EquiCEvalAdapter(
        mapping_mode="graph_cegis", mapping_config=resolved_config
    )
    legacy = _score_all(legacy_adapter, pairs, "legacy", args.progress_every)
    graph_no_feedback = _score_all(
        graph_no_feedback_adapter, pairs, "graph_no_feedback", args.progress_every
    )
    graph = _score_all(graph_adapter, pairs, "graph_cegis", args.progress_every)
    labels = [pair.label for pair in pairs]

    report = {
        "config": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "pairs": str(args.pairs),
            "n_pairs": len(pairs),
            "dataset_role": args.dataset_role,
            "pairs_sha256": _sha256(args.pairs),
            "mapping_config_path": str(args.mapping_config),
            "mapping_config_source_sha256": _sha256(args.mapping_config),
            "mapping_config_resolved": resolved_config.to_dict(),
            "mapping_config_sha256": resolved_config.digest(),
            "seconds_per_pair_per_method": timeout,
            "mapping_max_hypotheses": resolved_config.max_hypotheses,
            "seed": args.seed,
        },
        "methods": {
            "legacy": _method_block(labels, legacy),
            "graph_no_feedback": _method_block(labels, graph_no_feedback),
            "graph_cegis": _method_block(labels, graph),
        },
        "paired_correctness_difference_graph_minus_legacy": {
            "exact": _paired(pairs, graph, legacy, False, args.seed),
            "numerical": _paired(pairs, graph, legacy, True, args.seed),
        },
        "paired_correctness_difference_cegis_minus_graph_no_feedback": {
            "exact": _paired(pairs, graph, graph_no_feedback, False, args.seed),
            "numerical": _paired(pairs, graph, graph_no_feedback, True, args.seed),
        },
        "manifest": {
            "git": git_state,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "solver_versions": _solver_versions(),
            "progress_every": args.progress_every,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(_markdown(report) + "\n", encoding="utf-8")
    if args.latex_table:
        args.latex_table.parent.mkdir(parents=True, exist_ok=True)
        args.latex_table.write_text(_latex_table(report), encoding="utf-8")
    print(f"Saved {args.output} ({len(pairs)} paired records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
