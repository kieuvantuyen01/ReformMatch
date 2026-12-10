"""Metrics for an explicitly specified contract; unknowns remain in denominators."""
from collections import Counter
from math import pow


def mapping_synthesis_metrics(diagnostics):
    """Aggregate mapping-search outcomes without treating abstention as failure.

    ``selected_mapping_coverage`` means that a complete projection was selected.
    ``semantically_certified_mapping_coverage`` is stricter: the selected map
    itself survived both directed semantic checks. On a genuinely faulty pair,
    a map may expose the formulation error only after the declared mapping
    universe has been completely refuted, so both quantities are reported.
    """
    total = len(diagnostics)

    def rate(count):
        return {
            "numerator": count,
            "denominator": total,
            "value": count / total if total else None,
        }

    selected = certified = ambiguous = hypotheses = 0
    found_counterexamples = learned_counterexamples = feedback_pruned = feedback_runs = 0
    relation_counts = Counter()
    status_counts = Counter()
    for diagnostic in diagnostics:
        diagnostic = diagnostic or {}
        mapping = diagnostic.get("mapping") or {}
        synthesis = diagnostic.get("mapping_synthesis") or {}
        status = str(synthesis.get("status") or mapping.get("mapping_status") or "missing")
        status_counts[status] += 1
        selected += int(bool(mapping.get("is_verified")))
        certified += int(mapping.get("mapping_status") == "certified-by-two-way-verifier")
        reason = str(synthesis.get("reason") or mapping.get("reason") or "")
        ambiguous += int("ambiguous" in reason)
        hypotheses += int(synthesis.get("hypotheses_tested") or 0)
        found_counterexamples += int(synthesis.get("counterexamples_found") or 0)
        learned_counterexamples += int(synthesis.get("counterexamples_learned") or 0)
        feedback_pruned += int(synthesis.get("hypotheses_pruned_by_feedback") or 0)
        feedback_runs += int(bool(synthesis.get("feedback_enabled")))
        relations = mapping.get("relation_classes") or synthesis.get("selected_relations") or {}
        relation_counts.update(relations.values())
    return {
        "n_pairs": total,
        "selected_mapping_coverage": rate(selected),
        "semantically_certified_mapping_coverage": rate(certified),
        "ambiguous_mapping_rate": rate(ambiguous),
        "mean_hypotheses_tested": hypotheses / total if total else None,
        "mean_counterexamples_found": (
            found_counterexamples / total if total else None
        ),
        "mean_counterexamples_learned": (
            learned_counterexamples / total if total else None
        ),
        "hypotheses_pruned_by_feedback": feedback_pruned,
        "feedback_enabled_rate": rate(feedback_runs),
        "relation_counts": dict(relation_counts),
        "search_status_counts": dict(status_counts),
    }


def llm_mapping_metrics(diagnostics):
    """Aggregate proposal-only LLM use without crediting it as evidence."""
    total = len(diagnostics)
    eligible = schema_valid = proposals = compiled = rescued = 0
    provider_attempts = cache_hits = provider_calls = 0
    input_tokens = output_tokens = 0
    latency_seconds = 0.0
    known_costs = []
    unique_requests = set()
    rejection_reasons = Counter()
    provider_counts = Counter()
    unique_provider_counts = Counter()
    for diagnostic in diagnostics:
        synthesis = (diagnostic or {}).get("mapping_synthesis") or {}
        fallback = synthesis.get("llm_fallback")
        if not isinstance(fallback, dict):
            continue
        eligible += 1
        attempts = fallback.get("provider_attempts") or []
        provider_attempts += len(attempts)
        for attempt in attempts:
            provider_id = str(attempt.get("provider_id") or "unknown")
            provider_counts[provider_id] += 1
            schema_valid += int(attempt.get("schema_status") == "valid")
            cache_hit = bool(attempt.get("cache_hit"))
            cache_hits += int(cache_hit)
            provider_calls += int(not cache_hit)
            request_key = (
                attempt.get("cache_key")
                or attempt.get("request_fingerprint_sha256")
                or attempt.get("request_prompt_sha256")
            )
            # Provider exceptions caught outside a proposal batch may not have
            # a fingerprint.  They carry no billable usage and must not merge a
            # real request accidentally.
            unique_key = (
                provider_id,
                str(request_key) if request_key else f"missing:{provider_attempts}",
            )
            if unique_key not in unique_requests:
                unique_requests.add(unique_key)
                unique_provider_counts[provider_id] += 1
                input_tokens += int(attempt.get("input_tokens") or 0)
                output_tokens += int(attempt.get("output_tokens") or 0)
                latency_seconds += float(attempt.get("latency_seconds") or 0.0)
                if attempt.get("cost_usd") is not None:
                    known_costs.append(float(attempt["cost_usd"]))
            if attempt.get("error_code"):
                rejection_reasons[str(attempt["error_code"])] += 1
        proposals += int(fallback.get("proposals_returned") or 0)
        compiled += int(fallback.get("proposals_compiled") or 0)
        rescued += int((fallback.get("verified_rescues") or 0) > 0)
        for trace in fallback.get("trace") or []:
            if trace.get("status") not in {"certified", "within_tolerance"}:
                rejection_reasons[str(trace.get("reason") or trace.get("status"))] += 1

    def rate(numerator, denominator):
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": numerator / denominator if denominator else None,
        }

    return {
        "n_pairs": total,
        "fallback_eligible_rate": rate(eligible, total),
        "schema_valid_batch_rate": rate(schema_valid, provider_attempts),
        "proposal_validity_rate": rate(compiled, proposals),
        "verified_rescue_rate": rate(rescued, eligible),
        "provider_attempts": provider_attempts,
        "unique_requests": len(unique_requests),
        "provider_calls_this_run": provider_calls,
        "cache_hits": cache_hits,
        "provider_counts": dict(provider_counts),
        "unique_provider_counts": dict(unique_provider_counts),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_seconds": latency_seconds,
        "cost_usd": sum(known_costs) if known_costs else None,
        "rejection_reasons": dict(rejection_reasons),
    }


def verification_metrics(labels, verdicts, *, accept_numerical=False):
    if len(labels) != len(verdicts):
        raise ValueError("Labels and verdicts must have equal lengths")
    allowed = {"certified", "within_tolerance", "disproved", "unresolved", "unsupported", "within_scope"}
    if any(v not in allowed for v in verdicts):
        raise ValueError("Unknown verdict")
    if any(type(label) is not bool and label is not None for label in labels):
        raise ValueError("Labels must be verified booleans or None (unverified)")
    accepted = {"certified"} | ({"within_tolerance"} if accept_numerical else set())
    eq = [i for i, label in enumerate(labels) if label is True]
    bad = [i for i, label in enumerate(labels) if label is False]
    def rate(n, d):
        return {"numerator": n, "denominator": d, "value": n/d if d else None}
    return {
        "acceptance_policy": "numerical_allowed" if accept_numerical else "exact_certificates_only",
        "false_alarm_rate": rate(sum(verdicts[i] == "disproved" for i in eq), len(eq)),
        "false_acceptance_rate": rate(sum(verdicts[i] in accepted for i in bad), len(bad)),
        "error_recall": rate(sum(verdicts[i] == "disproved" for i in bad), len(bad)),
        "equivalent_confirmation_rate": rate(sum(verdicts[i] in accepted for i in eq), len(eq)),
        "unresolved_rate": rate(sum(v == "unresolved" for v in verdicts), len(verdicts)),
        "unsupported_rate": rate(sum(v == "unsupported" for v in verdicts), len(verdicts)),
        "unverified_labels": sum(label is None for label in labels),
        "verdict_counts": dict(Counter(verdicts)),
    }


def decision_metrics(labels, verdicts, *, accept_numerical=False):
    """Unified paper metrics on one shared denominator.

    ``labels`` uses True for equivalent and False for faulty.  Abstentions stay
    in the denominators.  This prevents a method from appearing accurate merely
    by refusing difficult records.
    """
    base = verification_metrics(labels, verdicts, accept_numerical=accept_numerical)
    accepted = {"certified"} | ({"within_tolerance"} if accept_numerical else set())
    decided = accepted | {"disproved"}
    eligible = [i for i, label in enumerate(labels) if label is not None]
    correct = sum(
        (labels[i] is True and verdicts[i] in accepted)
        or (labels[i] is False and verdicts[i] == "disproved")
        for i in eligible
    )
    wrong = sum(
        (labels[i] is True and verdicts[i] == "disproved")
        or (labels[i] is False and verdicts[i] in accepted)
        for i in eligible
    )
    decided_count = sum(verdicts[i] in decided for i in eligible)

    def rate(numerator, denominator):
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": numerator / denominator if denominator else None,
        }

    base.update({
        "decision_coverage": rate(decided_count, len(eligible)),
        "correct_decision_coverage": rate(correct, len(eligible)),
        "wrong_decision_rate": rate(wrong, len(eligible)),
    })
    return base


def zero_error_upper_bound(n_independent_units, *, confidence=0.95):
    """One-sided exact upper bound when zero errors were observed.

    This is the Clopper--Pearson zero-count special case.  The caller must pass
    the number of genuinely independent units (normally base problems), not the
    number of correlated prompts or repeats.
    """
    if not isinstance(n_independent_units, int) or isinstance(n_independent_units, bool):
        raise ValueError("n_independent_units must be an integer")
    if n_independent_units < 1:
        return None
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    alpha = 1.0 - confidence
    return 1.0 - pow(alpha, 1.0 / n_independent_units)
