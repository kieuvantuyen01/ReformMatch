"""Post-confirmation diagnostics. Never replace the frozen v3 endpoint.

The zero-offset subset describes the supplied relation, not existence of every
possible map and not the complete intersection of the methods' capabilities.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

from .analysis import paired_bootstrap
from .workflow import file_hash, read, write


def _coverage(records, lookup, method):
    groups = defaultdict(list)
    for r in records:
        groups[r["ancestor_id"]].append(lookup[r["record_id"], method]["verdict"] == "certified")
    return mean(mean(v) for v in groups.values()) if groups else None


def _all_none(mapping):
    return bool(mapping) and all(
        terms is None or (isinstance(terms, list) and (not terms or all(
            isinstance(t, dict) and t.get("variable") == "none" for t in terms)))
        for terms in mapping.values())


def comparison_diagnostics(records, decisions):
    """Require complete pairs and validated certificates before aggregation."""
    if not records or len({r["record_id"] for r in records}) != len(records):
        raise ValueError("Empty or duplicate records")
    methods = sorted({d["method"] for d in decisions})
    if not methods:
        raise ValueError("No methods")
    lookup = {(d["record_id"], d["method"]): d for d in decisions}
    expected = {(r["record_id"], m) for r in records for m in methods}
    if len(lookup) != len(decisions) or set(lookup) != expected:
        raise ValueError("Duplicate, missing or foreign decisions")
    for d in decisions:
        if d.get("task") != "discovery" or d.get("evidence_type") != "exact":
            raise ValueError("Proposal coverage requires exact discovery records")
        if d["verdict"] == "certified" and not (d.get("replay_passed") and d.get("oracle_agreement") is True):
            raise ValueError("Unvalidated certificate")
    subsets = {
        "all": records,
        "supplied_relation_zero_offset": [r for r in records if all(
            Fraction(str(e.get("constant", 0))) == 0
            for e in r["supplied_mapping"]["expressions"].values())],
    }
    by_relation = {}
    for relation in sorted({r["relation"] for r in records}):
        rs = [r for r in records if r["relation"] == relation]
        by_relation[relation] = {"pairs": len(rs), "coverage": {
            m: _coverage(rs, lookup, m) for m in methods}}
    output = {"methods": methods, "by_relation": by_relation, "subsets": {}, "failure_reasons": {}}
    for name, rs in subsets.items():
        output["subsets"][name] = {"pairs": len(rs), "bases": len({r["ancestor_id"] for r in rs}),
                                  "coverage": {m: _coverage(rs, lookup, m) for m in methods}}
    for m in methods:
        ds = [d for d in decisions if d["method"] == m]
        output["failure_reasons"][m] = dict(Counter(d.get("reason", "missing_reason") for d in ds if d["verdict"] != "certified"))
    for m in ("sover_proposals_p1",):
        if m in methods:
            ds = [d for d in decisions if d["method"] == m]
            initial_none = [d for d in ds if d.get("proposals") and _all_none(d["proposals"][0]["mapping"])]
            output["sover_proposal_stages"] = {"pairs": len(ds), "initial_all_none": len(initial_none),
                "certified_after_initial_all_none": sum(d["verdict"] == "certified" for d in initial_none),
                "refinement_recorded": sum(len(d.get("proposals", [])) > 1 for d in ds)}
    return output


def capped_time_comparison(records, decisions, seconds=30):
    """A descriptive budget-penalized score, not a survival-time estimate."""
    methods = sorted({d["method"] for d in decisions if d["method"].startswith("g1_p1_")})
    lookup = {(d["record_id"], d["method"]): d for d in decisions}
    if len(lookup) != len(decisions):
        raise ValueError("Duplicate decisions")
    scores, certified = {}, {}
    for m in methods:
        groups = defaultdict(list)
        certified[m] = []
        for r in records:
            if (r["record_id"], m) not in lookup:
                raise ValueError("Missing timing pair")
            d = lookup[r["record_id"], m]
            t = d.get("first_certificate_seconds")
            if d["verdict"] == "certified":
                if t is None or not 0 <= t <= seconds or not (d.get("replay_passed") and d.get("oracle_agreement") is True):
                    raise ValueError("Invalid certified timing")
                certified[m].append(r["record_id"])
            groups[r["ancestor_id"]].append(t if d["verdict"] == "certified" else seconds)
        scores[m] = mean(mean(v) for v in groups.values())
    return {"seconds": seconds, "base_averaged_capped_seconds": scores,
            "same_certified_set": bool(methods) and all(set(v) == set(certified[methods[0]]) for v in certified.values()),
            "definition": "first certificate time; every unresolved task is charged the full budget",
            "interpretation": "descriptive exploratory score; not an uncensored runtime or survival estimate"}


def audit_v3(artifact, destination):
    artifact, destination = Path(artifact), Path(destination)
    if destination.resolve().is_relative_to(artifact.resolve()):
        raise ValueError("Write diagnostics outside the immutable confirmation artifact")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Use a new diagnostics directory")
    record_path = artifact/"study/test.json"
    records = [r for r in read(record_path)["records"] if r["gold"].get("discovery_positive") is True]
    decision_path = artifact/"runs/comparison/decisions.json"
    decisions = read(decision_path)
    result = comparison_diagnostics(records, decisions)
    primary = paired_bootstrap(records, decisions, full="hybrid_gpt_oss", control="sover_proposals_p1")
    frozen = read(artifact/"confirmation_result.json")["primary_hybrid_vs_sover"]
    if abs(primary["difference"]-frozen["difference"]) > 1e-12 or any(
            abs(a-b) > 1e-12 for a, b in zip(primary["ci95"], frozen["ci95"])):
        raise ValueError("Frozen headline did not reproduce")
    timing_path = artifact/"runs/test_discovery/decisions.json"
    result.update(version="equiceval-fairness-audit-v1", role="post_confirmation_exploratory",
        authoritative_endpoint={"path": "confirmation_result.json.primary_hybrid_vs_sover", "recomputed": primary},
        warnings=["Zero-offset filtering does not establish nonexistence of alternative maps.",
                  "This is not the complete intersection of method capabilities.",
                  "Subset reweighting changes each base's variant weights.",
                  "Native semantic decisions are a separate endpoint.",
                  "The bootstrap conditions on observed model responses and the selected families."],
        capped_time=capped_time_comparison(records, read(timing_path)),
        input_hashes={str(p.relative_to(artifact)): file_hash(p) for p in (
            record_path, decision_path, timing_path, artifact/"confirmation_result.json")})
    write(destination/"fairness.json", result)
    lines = ["# EquiCEval v3 — exploratory fairness diagnostics", "",
             "The frozen confirmation endpoint is unchanged. All coverage values are averaged by base.", "",
             "| Subset | Pairs | Hybrid | Core | SOVER/P1 | EquivaMap/P1 |", "|---|---:|---:|---:|---:|---:|"]
    names = ("hybrid_gpt_oss", "g1_p1_graph_feedback", "sover_proposals_p1", "equivamap_proposals_p1")
    for name, subset in result["subsets"].items():
        lines.append("| "+" | ".join([name, str(subset["pairs"]), *[f'{100*subset["coverage"][m]:.2f}%' for m in names]])+" |")
    lines += ["", "| Transformation | Pairs | Hybrid | Core | SOVER/P1 | EquivaMap/P1 |", "|---|---:|---:|---:|---:|---:|"]
    for name, group in result["by_relation"].items():
        lines.append("| "+" | ".join([name, str(group["pairs"]), *[f'{100*group["coverage"][m]:.2f}%' for m in names]])+" |")
    stage = result["sover_proposal_stages"]
    lines += ["", f'SOVER initially returned all none on {stage["initial_all_none"]}/{stage["pairs"]} pairs; '
              f'{stage["certified_after_initial_all_none"]} of these were certified after refinement.', "",
              "## Interpretation", "", *["- "+w for w in result["warnings"]], "",
              "The original SOVER prompt supplies reference rows but omits candidate rows in its initial per-variable prompt. "
              "Generated generic variable descriptions limit semantic clues. A full-IR affine control must be labelled as an adapted method.", "",
              "## Failure reasons", ""]
    for method, reasons in result["failure_reasons"].items():
        lines.append(f"- {method}: {reasons}")
    (destination/"report.md").write_text("\n".join(lines)+"\n")
    tex = ["% Post-confirmation exploratory diagnostic; source hashes in fairness.json.",
        r"\begin{table}[t]", r"\caption{Exploratory proposal coverage by transformation (\%). All methods used P1 and 120 seconds.}",
        r"\label{tab:transformation}", r"\centering\small", r"\begin{tabular}{lrrr}", r"\toprule",
        r"Transformation & Core & SOVER/P1 & Hybrid \\", r"\midrule"]
    for relation, group in result["by_relation"].items():
        values = [f'{100*group["coverage"][m]:.2f}' for m in (names[1], names[2], names[0])]
        display = {"continuous_projection": "Continuous auxiliary", "coordinate_affine": "Coordinate affine",
                   "integer_projection": "Integer projection", "objective_rows": "Objective rewrite",
                   "rename": "Renaming", "sparse_affine": "Sparse affine"}.get(relation, relation.replace("_", r"\_"))
        tex.append(" & ".join([display, *values])+r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (destination/"transformation.tex").write_text("\n".join(tex)+"\n")
    return result
