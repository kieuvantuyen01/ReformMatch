#!/usr/bin/env python3
"""Estimate the frozen Bedrock run and choose full-1920 or locked-480.

The 12 development calls must contain measured input/output token counts.  Token
prices are explicit CLI inputs because provider prices may change; the report
records the rates used and never guesses them.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def estimate(samples: list[dict], input_rate: float, output_rate: float,
             full_calls: int = 1920, subset_calls: int = 480,
             gate_usd: float = 600) -> dict:
    if len(samples) != 12:
        raise ValueError("cost gate requires exactly 12 development calls")
    if min(input_rate, output_rate, gate_usd) < 0:
        raise ValueError("rates and gate must be nonnegative")
    costs = []
    fingerprints = []
    for row in samples:
        input_tokens = row.get("input_tokens")
        output_tokens = row.get("output_tokens")
        fingerprint = row.get("request_fingerprint_sha256")
        if (not isinstance(input_tokens, int) or input_tokens < 0
                or not isinstance(output_tokens, int) or output_tokens < 0
                or not isinstance(fingerprint, str) or len(fingerprint) != 64):
            raise ValueError("each development call needs token counts and request fingerprint")
        costs.append(
            input_tokens * input_rate / 1_000_000
            + output_tokens * output_rate / 1_000_000
        )
        fingerprints.append(fingerprint)
    mean_cost = mean(costs)
    projected_full = mean_cost * full_calls
    decision = "full_1920" if projected_full <= gate_usd else "locked_subset_480"
    selected_calls = full_calls if decision == "full_1920" else subset_calls
    return {
        "schema_version": "equiceval-bedrock-cost-gate-v1",
        "development_calls": len(samples),
        "development_request_set_sha256": sha256(
            "\n".join(sorted(fingerprints)).encode("utf-8")
        ).hexdigest(),
        "rates_usd_per_million_tokens": {
            "input": input_rate,
            "output": output_rate,
        },
        "mean_measured_cost_per_call_usd": mean_cost,
        "projected_full_cost_usd": projected_full,
        "full_run_gate_usd": gate_usd,
        "decision": decision,
        "selected_call_count": selected_calls,
        "policy": "decision_is_frozen_before_opening_holdout",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--input-rate", type=float, required=True)
    parser.add_argument("--output-rate", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    if isinstance(samples, dict):
        samples = samples.get("samples")
    if not isinstance(samples, list):
        parser.error("samples must be a list or an object with a samples list")
    report = estimate(samples, args.input_rate, args.output_rate)
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
