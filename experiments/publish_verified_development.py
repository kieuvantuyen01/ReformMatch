#!/usr/bin/env python3
"""Export reviewed development metrics to CSV/LaTeX without filling holdout tables."""
import argparse
import csv
from hashlib import sha256
import json
import gzip
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.equiceval.metrics import decision_metrics
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.experiment.adapters.common import load_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--latex", type=Path, default=ROOT / "paper_icisn2027/generated/development_verified.tex")
    parser.add_argument("--artifact-dir", type=Path,
                        help="Optional tracked directory for portable compressed decisions/proofs")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    replay = json.loads((args.run / "replay.json").read_text())
    if summary.get("shard_complete_only"):
        parser.error("Merge all shards before exporting a paper table")
    if summary["config"]["dataset_role"] != "development" or not replay["all_passed"]:
        parser.error("Only a development run with successful independent replay may be exported")
    if sha256(args.pairs.read_bytes()).hexdigest() != summary["config"]["pairs_sha256"]:
        parser.error("Dataset hash mismatch")
    pairs = load_pairs(args.pairs, PRIMARY_EQUIVAFORMULATION_CONTRACT)
    rows = []
    def value(metrics, name):
        return metrics[name]["value"]
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Development rerun after exact-evidence checks. These results were used for method development and are not a frozen-holdout comparison.}",
             r"\label{tab:development-exact-rerun}", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Method & FPR & Recall & FAR & Correct cov. & Replay \\", r"\midrule"]
    for method in summary["config"]["variants"]:
        records = [json.loads(l) for l in (args.run / f"{method}.decisions.jsonl").read_text().splitlines()]
        by_id = {r["pair_id"]: r for r in records}
        if len(records) != len(pairs) or len(by_id) != len(pairs) or set(by_id) != {p.pair_id for p in pairs}:
            parser.error("Incomplete or duplicate decisions")
        metrics = decision_metrics([p.label for p in pairs], [by_id[p.pair_id]["diagnostics"]["verdict"] for p in pairs])
        if metrics != summary["methods"][method]["metrics"]:
            parser.error("Summary metrics do not match decision journal")
        exact = sum(r["diagnostics"]["verdict"] in {"certified", "disproved"} for r in records)
        check = replay["methods"][method]
        if check["exact_decisions"] != exact or check["passed"] != exact:
            parser.error("Independent replay does not cover every exact decision")
        display = r"\method{}-Core" if method == "core" else r"\method{}-Hybrid (GPT-OSS)"
        rates = [value(metrics, k) for k in ("false_alarm_rate", "error_recall", "false_acceptance_rate", "correct_decision_coverage")]
        numbers = ["n/a" if v is None else f"{v:.4f}" for v in rates]
        lines.append(display + " & " + " & ".join(numbers) + f" & {check['passed']}/{exact}" + r" \\")
        rows.append({"method": method, "n_pairs": len(pairs), "fpr": rates[0], "recall": rates[1],
                     "far": rates[2], "correct_coverage": rates[3], "replayed": check["passed"],
                     "exact_decisions": exact, "dataset_role": "development"})
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    args.latex.parent.mkdir(parents=True, exist_ok=True)
    args.latex.write_text("\n".join(lines))
    with (args.run / "paper_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    provenance = {"dataset_sha256": summary["config"]["pairs_sha256"], "source_sha256": summary["config"]["source_sha256"],
                  "summary_sha256": sha256((args.run / "summary.json").read_bytes()).hexdigest(),
                  "replay_sha256": sha256((args.run / "replay.json").read_bytes()).hexdigest(),
                  "dataset_role": "development", "freeze_eligible": False}
    args.latex.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if args.artifact_dir:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_files = {}
        for method in summary["config"]["variants"]:
            for kind in ("decisions", "proofs"):
                source = args.run / f"{method}.{kind}.jsonl"
                target = args.artifact_dir / f"{method}.{kind}.jsonl.gz"
                if target.exists():
                    parser.error(f"Refusing to overwrite existing artifact: {target}")
                with source.open("rb") as reader, target.open("wb") as writer:
                    with gzip.GzipFile(filename="", fileobj=writer, mode="wb", mtime=0) as packed:
                        shutil.copyfileobj(reader, packed, 1024**2)
                artifact_files[target.name] = {"sha256": sha256(target.read_bytes()).hexdigest(),
                                               "bytes": target.stat().st_size}
        for name in ("manifest.json", "summary.json", "replay.json", "changes.json", "paper_table.csv",
                     "analysis.json", "analysis.md"):
            if (args.run / name).exists():
                target = args.artifact_dir / name
                shutil.copy2(args.run / name, target)
                artifact_files[name] = {"sha256": sha256(target.read_bytes()).hexdigest(),
                                        "bytes": target.stat().st_size}
        (args.artifact_dir / "artifact_manifest.json").write_text(
            json.dumps({**provenance, "files": artifact_files}, indent=2) + "\n")
    print(f"Exported {args.latex}; holdout tables were not modified")


if __name__ == "__main__":
    main()
