"""Scoped classification metrics and paired, family-stratified base bootstrap.

The positive class is FAULTY, matching the historical EquiCEval Recall/FPR.
Abstentions remain in class denominators; selective accuracy is separate.
"""
from collections import Counter, defaultdict
from statistics import mean, median
import random
import numpy as np


def rate(n, d):
    return {"numerator": n, "denominator": d, "value": n/d if d else None}


def classification(labels, verdicts):
    if len(labels) != len(verdicts) or any(type(x) is not bool and x is not None for x in labels):
        raise ValueError("Expected aligned, independently verified Boolean labels")
    if set(verdicts)-{"certified", "disproved", "unknown", "unsupported", "absent"}:
        raise ValueError("Invalid verdict")
    eq = [v for y, v in zip(labels, verdicts) if y is True]
    bad = [v for y, v in zip(labels, verdicts) if y is False]
    tp, fp = bad.count("disproved"), eq.count("disproved")
    tn, fn = eq.count("certified"), bad.count("certified")
    precision, recall = rate(tp, tp+fp), rate(tp, len(bad))
    # Missed faulty items include abstentions. This equals the harmonic mean
    # when precision is defined; an all-abstaining method has F1=0 if faults exist.
    denominator = len(bad)+tp+fp
    f1 = 2*tp/denominator if denominator else None
    return {"positive_class": "faulty", "tp": tp, "fp": fp, "tn": tn, "fn_decided": fn,
            "unknown_equivalent": len(eq)-tn-fp, "unknown_faulty": len(bad)-tp-fn,
            "unlabeled": sum(x is None for x in labels), "precision": precision,
            "recall": recall, "fpr": rate(fp, len(eq)), "far": rate(fn, len(bad)), "f1": f1,
            "accuracy_all": rate(tp+tn, len(eq)+len(bad)),
            "accuracy_decided": rate(tp+tn, tp+tn+fp+fn),
            "decision_coverage": rate(tp+tn+fp+fn, len(eq)+len(bad)),
            "equivalent_confirmation": rate(tn, len(eq)),
            "false_certification_fraction": rate(fn, tn+fn),
            "outcomes": dict(Counter(verdicts))}


def paired_bootstrap(records, decisions, *, full="g1_p1_graph_feedback", control="g1_p1_fixed_no_feedback",
                     repeats=10000, seed=20261105, minimum_effect=0.05, confidence=0.95,
                     cohorts=("controlled",)):
    """Require complete method pairs; never drop a hard/missing run silently."""
    positive = [r for r in records if r["cohort"] in cohorts and label_for(r, "discovery") is True]
    if repeats <= 0 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")
    lookup = {}
    for d in decisions:
        key = d["record_id"], d["method"]
        if key in lookup:
            raise ValueError("Duplicate decision")
        lookup[key] = d
    bases, families = defaultdict(list), {}
    for r in positive:
        values = []
        for method in (full, control):
            d = lookup.get((r["record_id"], method))
            if d is None or d["task"] != "discovery":
                raise ValueError("Incomplete paired discovery results")
            if d["verdict"] == "certified" and (not d.get("replay_passed") or d.get("oracle_agreement") is not True):
                raise ValueError("Unvalidated certificate cannot enter the primary endpoint")
            values.append(int(d["verdict"] == "certified"))
        base = r["ancestor_id"]
        if base in families and families[base] != r["family"]:
            raise ValueError("Ancestor crosses families")
        families[base] = r["family"]
        bases[base].append(values[0]-values[1])
    if not bases:
        raise ValueError("No independent positive bases")
    strata = defaultdict(list)
    for base, vals in bases.items():
        strata[families[base]].append(sum(vals)/len(vals))
    rng = random.Random(seed)
    means = []
    for _ in range(repeats):
        sample = [rng.choice(vs) for vs in strata.values() for _ in vs]
        means.append(sum(sample)/len(sample))
    effect = sum(sum(vs) for vs in strata.values())/len(bases)
    tail = (1-confidence)/2
    low, high = map(float, np.quantile(means, [tail, 1-tail]))
    return {"unit": "ancestor_id", "n_bases": len(bases), "n_pairs": len(positive),
            "difference": effect, "ci95": [low, high], "repeats": repeats, "seed": seed,
            "meaningful_threshold": minimum_effect, "clear_improvement": effect >= minimum_effect and low > 0,
            "power": "not_established", "secondary_comparisons": "exploratory"}


def label_for(record, task):
    gold = record.get("gold", {})
    if task == "supplied":
        return gold.get("supplied_map")
    if gold.get("discovery_positive") is True:
        return True
    return False if gold.get("global_negative") is True else None


def summarize(records, decisions, task):
    by_id = {r["record_id"]: r for r in records}
    if len(by_id) != len(records) or not decisions:
        raise ValueError("Empty decisions or duplicate input records")
    keys = [(d["record_id"], d["method"]) for d in decisions]
    if len(set(keys)) != len(keys) or any(k[0] not in by_id for k in keys):
        raise ValueError("Duplicate or foreign decisions")
    output = {}
    for method in sorted({d["method"] for d in decisions}):
        ds = [d for d in decisions if d["method"] == method]
        if {d["record_id"] for d in ds} != set(by_id):
            raise ValueError("Incomplete method results: " + method)
        kinds = {d.get("evidence_type", "exact") for d in ds}
        if len(kinds) != 1:
            raise ValueError("A method mixes native, heuristic and exact decisions")
        native = kinds == {"native"}
        labels = [None if native else label_for(by_id[d["record_id"]], task) for d in ds]
        metrics = classification(labels, [d["verdict"] for d in ds])
        metrics.update(n=len(ds), reasons=dict(Counter(d.get("reason") for d in ds)),
                       evidence_type=next(iter(kinds)),
                       native_contract_only=native,
                       telemetry_incomplete=sum(d.get("telemetry_complete") is False for d in ds))
        metrics['all_input_decision_coverage'] = rate(sum(d['verdict'] in {'certified', 'disproved'} for d in ds), len(ds))
        metrics['label_coverage'] = rate(sum(y is not None for y in labels), len(ds))
        metrics['supplied_mapping_missing'] = sum(d.get('reason') == 'supplied_mapping_missing' for d in ds)
        bases = defaultdict(list)
        for d, label in zip(ds, labels):
            if label is True:
                bases[by_id[d["record_id"]]["ancestor_id"]].append(int(d["verdict"] == "certified"))
        metrics["certified_positive_coverage"] = (mean(mean(v) for v in bases.values())
            if bases and kinds == {"exact"} else None)
        metrics["positive_bases"] = len(bases)
        metrics["certification_rate_all"] = rate(sum(d["verdict"] == "certified" for d in ds), len(ds))
        times = [d["first_certificate_seconds"] for d in ds if d.get("first_certificate_seconds") is not None and d["verdict"] == "certified"]
        metrics["time_to_certificate"] = {"median_certified": median(times) if times else None,
                                          "certified": len(times), "not_certified": len(ds)-len(times)}
        for field in ("elapsed_seconds", "solver_calls", "verifier_calls", "hypotheses", "pruned", "counterexamples", "input_tokens", "output_tokens", "cost_usd", "actual_cost_usd"):
            values = [d[field] for d in ds if isinstance(d.get(field), (int, float))]
            metrics[field] = {"total_observed": sum(values), "missing": len(ds)-len(values)}
        eligible = [d for d in ds if d.get("core_eligible") is True]
        eligible_positive = [d for d in eligible if label_for(by_id[d["record_id"]], "discovery") is True]
        metrics["hybrid"] = {"certified_rescues": sum(d.get("certified_rescue") is True and d["verdict"] == "certified" for d in ds),
                             "rescue_rate_eligible": rate(sum(d.get("certified_rescue") is True and d["verdict"] == "certified" for d in eligible), len(eligible)),
                             "rescue_rate_positive_eligible": rate(sum(d.get("certified_rescue") is True and d["verdict"] == "certified" for d in eligible_positive), len(eligible_positive))}
        exact = [d for d in ds if d.get("evidence_type") == "exact" and d["verdict"] in {"certified", "disproved"}]
        metrics["replay_rate"] = rate(sum(d.get("replay_passed") is True for d in exact), len(exact))
        metrics["by_relation"] = {}
        for relation in sorted({by_id[d["record_id"]].get("relation", "llm_output") for d in ds}):
            rows = [d for d in ds if by_id[d["record_id"]].get("relation", "llm_output") == relation]
            metric = classification([None if native else label_for(by_id[d["record_id"]], task) for d in rows],
                                    [d["verdict"] for d in rows])
            metrics["by_relation"][relation] = metric
        metrics["semantic_profiles"] = {}
        for field in ("feasible_projected", "objective_affine", "optimal_value", "optimizer_set"):
            golds, verdicts = [], []
            for d in ds:
                record = by_id[d["record_id"]]
                gold = record.get("gold", {})
                value = (gold.get("profile") or gold.get("oracle", {}).get("profile", {})).get(field)
                golds.append(None if native or task != "supplied" else
                             True if value == "true" else False if value == "false" else None)
                predicted = d.get("profile", {}).get(field)
                if d.get("evidence_type") == "exact" and (not d.get("proof") or not d.get("replay_passed")):
                    predicted = "unknown"
                verdicts.append("certified" if predicted == "true" else "disproved" if predicted == "false" else "unknown")
            metrics["semantic_profiles"][field] = classification(golds, verdicts)
        output[method] = metrics
    return output


def markdown_report(report):
    def format_value(value):
        if isinstance(value, dict):
            value = value.get("value")
        return "N/A" if value is None else f"{value:.4f}"
    fields = ("recall", "fpr", "far", "f1", "accuracy_all", "decision_coverage") if report["task"] == "supplied" else (
        "certified_positive_coverage", "recall", "fpr", "far", "decision_coverage")
    lines = ["# EquiCEval "+report.get("study_version", "fresh v2"), "", f"Cohort: {report['split']}; task: {report['task']}", "",
             "| Method | "+" | ".join(fields)+" |", "|---|"+"---:|"*len(fields)]
    for method, values in report["methods"].items():
        lines.append("| "+" | ".join([method]+[format_value(values.get(k)) for k in fields])+" |")
    lines += ["", "Exact discovery coverage is averaged over base problems. Unknowns remain in the class denominators.",
              "Native baseline decisions use their own relation and are not scored against the stricter P1 labels."]
    if "primary" in report:
        p = report["primary"]
        if "comparisons" in p:
            lines += ["", "Primary comparison family (Bonferroni):", "", "| Control | Difference | 95% CI | Adjusted CI | Meets target |", "|---|---:|---|---|---|"]
            for method, value in p["comparisons"].items():
                lines.append(f"| {method} | {value['difference']:.4f} | {value['ci95']} | {value['adjusted_ci']} | {value['clear_improvement']} |")
            lines.append(f"All registered controls passed: {p['clear_improvement']}.")
        elif "difference" in p:
            lines += ["", f"Primary paired difference: {p['difference']:.4f}; 95% CI {p['ci95']}; bases={p['n_bases']}."]
        else:
            lines += ["", "Primary endpoint: not estimable ("+p.get("reason", "insufficient labelled data")+")."]
    if "graph_ablation" in report:
        value = report["graph_ablation"]
        lines += ["", f"Exploratory graph/fixed discovery difference: {value['difference']:.4f}; 95% CI {value['ci95']}; base problems={value['n_bases']}."]
    lines += ["", "| Method | Solver calls observed | Pruned | Median first certificate (s) | LLM USD (method) | LLM USD (new charges) |",
              "|---|---:|---:|---:|---:|---:|"]
    for method, m in report["methods"].items():
        lines.append("| "+" | ".join([method, str(m["solver_calls"]["total_observed"]), str(m["pruned"]["total_observed"]),
            format_value(m["time_to_certificate"]["median_certified"]), format_value(m["cost_usd"]["total_observed"]),
            format_value(m["actual_cost_usd"]["total_observed"])])+" |")
    lines += ["", "Missing telemetry and unresolved reservations are listed in summary.json; they are not measured zero cost."]
    return "\n".join(lines)+"\n"
