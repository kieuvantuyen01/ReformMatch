"""Supplementary supplied-mapping comparison on the 48 labelled Bench4Opt outputs.

Use the pinned ORSMT payload parser, projection, and region checks. Stop after both
directions of feasibility; objective preference has a different semantic contract.
Run after the nine registered groups, on the same machine, outside the frozen study.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import fresh_v5_confirmation as campaign


def region_outcome(records):
    directions = {}
    for row in records:
        if row["claim_id"].startswith("region:"):
            direction = row["metadata"].get("region_direction")
            if direction in {"left_minus_right", "right_minus_left"}:
                if direction in directions:
                    raise ValueError("Duplicate direction in native evidence")
                directions[direction] = row["verdict"]
    if "REFUTED" in directions.values():
        return "false"
    if len(directions) == 2 and all(v == "CERTIFIED" for v in directions.values()):
        return "true"
    return "unknown"


def audit_pair(reference, candidate, mapping):
    from src.experiment.fresh.recent_baselines import to_orsmt
    from orsmt.plugin import AuditReport, ORSMTPlugin
    from orsmt.evidence import Relation
    from orsmt.metrics import pipeline_profile

    class RegionAudit(ORSMTPlugin):
        def audit_reformulation(self, reference, reformulation, *, metadata=None):
            # Native payload validation and projection have already run at this point.
            records = self.verifier.region_equivalence(reference, reformulation, Relation.REFORMULATION)
            return AuditReport(records, pipeline_profile(records), metadata or {})

    if mapping.get("direction") != "reference_from_candidate":
        return {"outcome": "unknown", "reason": "mapping_direction"}
    payload = {name: {"terms": expr["coeffs"], "constant": expr.get("constant", "0")}
               for name, expr in mapping["expressions"].items()}
    try:
        ref, cand = to_orsmt(reference), to_orsmt(candidate)
    except (ValueError, TypeError) as error:
        return {"outcome": "unknown", "reason": f"model_conversion: {error}"}
    report = RegionAudit().audit_candidate_projection_payload(ref, cand, payload=payload)
    rows = [record.to_dict() for record in report.records]
    return {"outcome": region_outcome(rows), "payload": payload,
            "metadata": dict(report.metadata), "evidence": rows}


def worker(connection, operation, payload):
    # The frozen runner handles initialization, wall/CPU limits, RSS and descendants.
    os.setsid()
    from src.experiment.fresh.recent_baselines import check_orsmt
    check_orsmt()
    import orsmt.plugin  # Preload the dependency before the timed query.
    connection.send("ready")
    try:
        connection.send({"value": audit_pair(*payload)})
    finally:
        connection.close()


def run(study, out, destination):
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from src.experiment.fresh import workflow
    from src.experiment.fresh.analysis import classification
    from src.experiment.fresh.collection import attach_gold
    from src.experiment.fresh.recent_baselines import check_orsmt

    campaign.require_source(study).require_freeze(study)
    campaign.verify_runtime(study)
    baseline = check_orsmt()
    report = campaign.read(out / "completion_report.json")
    if not report.get("evidence_complete") or not report["replay"]["passed"]:
        raise ValueError("Wait for a fully audited confirmatory run")
    merged = out / "natural_supplied/merged"
    if campaign.sha(merged / "decisions.json") != report["groups"]["natural_supplied"]["decisions_sha256"]:
        raise ValueError("Merged decisions differ from the audited report")
    records = attach_gold(campaign.read(study / "natural.json")["records"], study, required=True)
    method = campaign.read(campaign.PROTOCOL)["primary"]["full"]
    decisions = [d for d in campaign.read(merged / "decisions.json") if d["method"] == method]
    by_id = {d["record_id"]: d for d in decisions}
    if len(records) != 48 or len(by_id) != len(decisions) or set(by_id) != {r["record_id"] for r in records}:
        raise ValueError("Missing, foreign, or duplicate decisions")
    protocol = campaign.read(campaign.PROTOCOL)
    rows = []
    for record in records:
        record_id = record["record_id"]
        existing = by_id[record_id]
        value = existing["profile"]["feasible_projected"]
        if not (existing.get("proof") and existing.get("replay_passed") and existing.get("oracle_agreement") is True):
            value = "unknown"
        mapping = record.get("supplied_mapping")
        if not mapping or record["candidate_ir"] is None:
            answer = {"outcome": "unknown", "reason": "missing_candidate_or_mapping"}
        else:
            with patch.object(workflow, "child", worker):
                response = workflow.bounded("orsmt_supplied_region",
                    (record["reference_ir"], record["candidate_ir"], mapping),
                    protocol["resources"]["cpu_seconds"], protocol["resources"]["memory_mb"])
            if response.get("error") in {"worker_exited", "worker_initialization_failed"}:
                raise RuntimeError(f"ORSMT worker failure on {record_id}: {response['error']}")
            answer = response.get("value") or {"outcome": "unknown", "reason": response["error"]}
        rows.append({"record_id": record_id, "ancestor_id": record["ancestor_id"],
                     "gold": record["gold"]["profile"]["feasible_projected"],
                     "reformmatch": value, "orsmt": answer})
    labels = [({"true": True, "false": False}).get(row["gold"]) for row in rows]
    metrics = {}
    for name in ("reformmatch", "orsmt"):
        values = [row[name] if name == "reformmatch" else row["orsmt"]["outcome"] for row in rows]
        verdicts = [{"true": "certified", "false": "disproved"}.get(v, "unknown") for v in values]
        metrics[name] = classification(labels, verdicts)
    campaign.write(destination, {"study": "v5 r2", "role": "supplementary_supplied_projected_feasibility",
                   "baseline": baseline, "adapter_sha256": campaign.sha(Path(__file__)),
                   "source_sha256": campaign.SOURCE, "labels_sha256": campaign.sha(study / "natural_gold.json"),
                   "decisions_sha256": campaign.sha(merged / "decisions.json"),
                   "metrics": metrics, "records": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    run(args.study.resolve(), args.out.resolve(), args.destination.resolve())
