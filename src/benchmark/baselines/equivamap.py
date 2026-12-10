"""EquivaMap structural baseline (target doc baseline #6), offline proxy.

EquivaMap (Zhai et al., ICML 2025) finds a variable mapping with an LLM and then
verifies quasi-Karp equivalence. Running the original code requires an OpenAI key
and a Gurobi license, and it operates on LP files written by its own pipeline.

This module implements EquivaMap's *deterministic structural* criterion — a
Weisfeiler-Lehman color-refinement hash over the bipartite formulation graph
(variables / constraints / objective, with coefficient buckets on the edges),
which is invariant to variable renaming. It is the part of EquivaMap that runs
offline and without an LLM.

It is deliberately named ``equivamap_wl`` (not ``equivamap``) and documented as a
proxy: when the full pipeline is available it should be run through the external
clone ``external/EquivaMap`` and reported separately. This baseline is independent
of the EquiCEval engine.
"""
from __future__ import annotations

import hashlib
from math import isfinite
from typing import Dict, List, Tuple

from src.benchmark.baselines.base import BaselineResult


def _bucket(value: float) -> str:
    value = float(value)
    if value == 0.0:
        return "0"
    if not isfinite(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.6g}"


def _bound_bucket(value: float) -> str:
    if not isfinite(value):
        return "inf" if value > 0 else "-inf"
    return _bucket(value)


def _graph(ir):
    labels: List[str] = []
    adjacency: List[List[Tuple[str, int]]] = []

    def add_node(label: str) -> int:
        labels.append(label)
        adjacency.append([])
        return len(labels) - 1

    var_nodes: Dict[str, int] = {}
    for name in sorted(ir.variables):
        var = ir.variables[name]
        var_nodes[name] = add_node(
            f"var|{var.var_type.lower()}|{_bound_bucket(var.lower_bound)}"
            f"|{_bound_bucket(var.upper_bound)}")

    for constraint in ir.constraints:
        l1 = sum(abs(float(coef)) for coef in constraint.coeffs.values())
        scale = l1 if l1 > 1e-12 else 1.0
        node = add_node(f"con|{constraint.sense}|{_bucket(constraint.constant / scale)}")
        for name, coef in constraint.coeffs.items():
            if name in var_nodes and float(coef) != 0.0:
                adjacency[node].append((_bucket(float(coef) / scale), var_nodes[name]))
                adjacency[var_nodes[name]].append((_bucket(float(coef) / scale), node))

    if getattr(ir, "objective_coeffs", None):
        obj_l1 = sum(abs(float(coef)) for coef in ir.objective_coeffs.values())
        obj_scale = obj_l1 if obj_l1 > 1e-12 else 1.0
        obj = add_node(
            f"obj|{ir.objective_sense}|"
            f"{_bucket(float(getattr(ir, 'objective_constant', 0.0)) / obj_scale)}")
        for name, coef in ir.objective_coeffs.items():
            if name in var_nodes and float(coef) != 0.0:
                adjacency[obj].append((_bucket(float(coef) / obj_scale), var_nodes[name]))
                adjacency[var_nodes[name]].append((_bucket(float(coef) / obj_scale), obj))

    return labels, adjacency


def _wl_signature(ir, iterations: int = 3) -> str:
    labels, adjacency = _graph(ir)
    colors = [hashlib.sha1(label.encode()).hexdigest() for label in labels]
    for _ in range(iterations):
        refined = []
        for node in range(len(labels)):
            neighbors = sorted(f"{edge}:{colors[other]}"
                               for edge, other in adjacency[node])
            payload = colors[node] + "|" + ";".join(neighbors)
            refined.append(hashlib.sha1(payload.encode()).hexdigest())
        colors = refined
    signature = sorted(zip(labels, colors))
    return hashlib.sha1(repr(signature).encode()).hexdigest()


class EquivaMapStructuralBaseline:
    name = "equivamap_wl"

    def __init__(self, iterations: int = 3):
        self.iterations = iterations

    def evaluate(self, ref_ir, cand_ir) -> BaselineResult:
        ref_hash = _wl_signature(ref_ir, self.iterations)
        cand_hash = _wl_signature(cand_ir, self.iterations)
        same = ref_hash == cand_hash
        return BaselineResult(
            verdict="certified" if same else "disproved",
            score=0.0 if same else 1.0,
            details={"ref_wl": ref_hash, "cand_wl": cand_hash,
                     "criterion": "WL-structural proxy (full EquivaMap needs LLM+Gurobi)"},
        )
