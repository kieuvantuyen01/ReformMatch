"""Adapter for the naive two-way feasible-set containment baseline (§9 #5).

Uses the generic MILP containment checker with identity coordinates only: no
variable matching, no component localization, no certificates.  It is the key
control for whether EquiCEval's diagnostic machinery adds value.
"""
from __future__ import annotations

from time import perf_counter

from src.benchmark.baselines.containment import NaiveContainmentBaseline
from src.benchmark.verified_evaluation import ir_from_dict

from src.experiment.adapters.common import Decision, Pair


VERDICT_TO_OUTCOME = {
    "certified": "equivalent",
    "disproved": "faulty",
    "unresolved": "unresolved",
    "unsupported": "unsupported",
}


class NaiveContainmentAdapter:
    name = "naive_containment"

    def score(self, pair: Pair) -> Decision:
        started = perf_counter()
        result = NaiveContainmentBaseline().evaluate(
            ir_from_dict(pair.reference_ir), ir_from_dict(pair.candidate_ir)
        )
        elapsed = perf_counter() - started
        return Decision(
            pair_id=pair.pair_id,
            method=self.name,
            outcome=VERDICT_TO_OUTCOME[result.verdict],
            diagnostics={
                "verdict": result.verdict,
                "score": result.score,
                "details": result.details,
            },
            cost={"elapsed_seconds": elapsed},
        )
