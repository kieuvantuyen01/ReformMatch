"""Adapter for the EquivaMap WL-structural proxy baseline (§9 #6 fallback).

The original EquivaMap pipeline needs its own LLM mapping stage and Gurobi; when
that code/licence is unavailable the honest fallback is the repository's
Weisfeiler--Lehman structural proxy, clearly labelled as a proxy rather than the
original method.
"""
from __future__ import annotations

from time import perf_counter

from src.benchmark.baselines.equivamap import EquivaMapStructuralBaseline
from src.benchmark.verified_evaluation import ir_from_dict

from src.experiment.adapters.common import Decision, Pair


VERDICT_TO_OUTCOME = {
    "certified": "equivalent",
    "disproved": "faulty",
    "unresolved": "unresolved",
    "unsupported": "unsupported",
}


class EquivaMapWLAdapter:
    name = "equivamap_wl"

    def score(self, pair: Pair) -> Decision:
        started = perf_counter()
        result = EquivaMapStructuralBaseline().evaluate(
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
                "criterion": "EquivaMap WL-structural proxy (original pipeline not run)",
                "details": result.details,
            },
            cost={"elapsed_seconds": elapsed},
        )
