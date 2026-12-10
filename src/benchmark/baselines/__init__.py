"""Baseline registry.

Every baseline is an independent method with its own criterion; they must not
import the EquiCEval engine (M0-M5). The reference-form methods reimplement
Refai & Ahmed; the others cover the mandatory baselines of the target document:

- ``refform`` / ``strong``   reference-form reimplementation (baseline #2/#3)
- ``token_match``            exact/token match (baseline #1)
- ``canonical_match``        normalization without solver context (baseline #3)
- ``sampling``               random + boundary sampling (baseline #4)
- ``naive_containment``      two-way containment, no matching/localization (#5)
- ``equivamap_wl``           EquivaMap WL-structural proxy (baseline #6)

External methods that need their own code/licence (EquivaMap LLM pipeline,
VeriSimpl/Opt-Verifier, ReLoop/Falsification) are documented gaps, not weak
reimplementations.
"""
from __future__ import annotations

from typing import Dict, Iterable

from src.benchmark.baselines.base import Baseline, BaselineResult
from src.benchmark.baselines.canonical_match import CanonicalMatchBaseline
from src.benchmark.baselines.containment import NaiveContainmentBaseline
from src.benchmark.baselines.equivamap import EquivaMapStructuralBaseline
from src.benchmark.baselines.reference_form import ReferenceFormAdapter
from src.benchmark.baselines.sampling import SamplingBaseline
from src.benchmark.baselines.token_match import ExactMatchBaseline

BASELINES: Dict[str, Baseline] = {
    "refform": ReferenceFormAdapter("refform"),
    "strong": ReferenceFormAdapter("strong"),
    "token_match": ExactMatchBaseline(),
    "canonical_match": CanonicalMatchBaseline(),
    "sampling": SamplingBaseline(),
    "naive_containment": NaiveContainmentBaseline(),
    "equivamap_wl": EquivaMapStructuralBaseline(),
}

__all__ = ["BASELINES", "Baseline", "BaselineResult", "build_baselines",
           "CanonicalMatchBaseline", "NaiveContainmentBaseline",
           "EquivaMapStructuralBaseline", "SamplingBaseline", "ExactMatchBaseline",
           "ReferenceFormAdapter"]


def build_baselines(names: Iterable[str]) -> Dict[str, Baseline]:
    return {name: BASELINES[name] for name in names}
