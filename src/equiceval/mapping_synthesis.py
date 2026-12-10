"""Deterministic graph-guided synthesis of relational variable mappings.

The module has one deliberately narrow contract: it proposes sparse affine
relations and lets the existing two-way verifier accept or reject them.  Graph
colors and names only rank hypotheses; they never create a semantic verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import combinations
import re
import json
from math import isfinite
from fractions import Fraction
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from src.equiceval.canonical_ir import (
    AffineExpression,
    CanonicalIR,
    CanonicalVariable,
    ProjectionCertificate,
    build_projection_certificate,
)
from src.equiceval.directed_query import CounterexampleWitness, DirectedDiscrepancyEvaluator
from src.equiceval.evidence import point_is_feasible, point_violates
from src.utils.solver_wrapper import QueryBudget


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return sha256(payload.encode("utf-8")).hexdigest()[:20]


def _kind(variable: CanonicalVariable) -> str:
    return {
        "bin": "binary", "int": "integer", "cont": "continuous", "real": "continuous"
    }.get(variable.var_type.lower(), variable.var_type.lower())


def _finite_shape(value: float) -> str:
    if value == float("inf"):
        return "+inf"
    if value == float("-inf"):
        return "-inf"
    return "zero" if value == 0 else "finite"


def _normal_name(value: str) -> str:
    return "".join(char.lower() for char in value if char.isalnum())


def collapse_exchangeable_candidate_sums(
    reference: CanonicalIR, candidate: CanonicalIR
) -> Tuple[CanonicalIR, Dict[str, Dict[str, float]]]:
    """Collapse a provable raw-variable sum into one semantic coordinate.

    Variables are collapsed only when their coefficients are identical in the
    objective and in every constraint.  The model therefore depends on them
    only through their sum. Disjoint full column classes are collapsed together
    only when the resulting dimension equals the reference dimension.
    """
    surplus = len(candidate.variables) - len(reference.variables)
    if surplus < 1:
        return candidate, {}

    signatures: Dict[Tuple[Any, ...], List[str]] = {}
    for name, variable in sorted(candidate.variables.items()):
        kind = _kind(variable)
        if kind not in {"continuous", "integer", "binary"}:
            continue
        signature = (
            kind,
            candidate.objective_coeffs.get(name, 0.0),
            tuple(row.coeffs.get(name, 0.0) for row in candidate.constraints),
        )
        signatures.setdefault(signature, []).append(name)

    groups = [tuple(sorted(names)) for names in signatures.values() if len(names) > 1]
    # Disjoint full column classes: no label/name-based subset selection.
    if not groups or sum(len(g) - 1 for g in groups) != surplus:
        return candidate, {}
    new_variables = dict(candidate.variables)
    aggregates = {}
    for group in sorted(groups):
        variables = [candidate.variables[name] for name in group]
        kind = _kind(variables[0])
        if kind == "binary":
            variables = [replace(v, lower_bound=max(0, v.lower_bound),
                                 upper_bound=min(1, v.upper_bound)) for v in variables]
        if any(not isfinite(v.lower_bound) or not isfinite(v.upper_bound) for v in variables):
            return candidate, {}
        if any(v.lower_bound > v.upper_bound for v in variables):
            return candidate, {}
        if kind in {"integer", "binary"} and any(
            Fraction(str(b)).denominator != 1
            for v in variables for b in (v.lower_bound, v.upper_bound)
        ):
            return candidate, {}
        name = "__sum__" + "__".join(group)
        if name in candidate.variables or name in new_variables:
            return candidate, {}
        new_variables[name] = CanonicalVariable(
            name, "continuous" if kind == "continuous" else "integer",
            sum((Fraction(str(v.lower_bound)) for v in variables), Fraction(0)),
            sum((Fraction(str(v.upper_bound)) for v in variables), Fraction(0)),
            provenance="structurally-collapsed-exchangeable-sum", semantic_role="aggregate",
        )
        aggregates[name] = {raw: 1 for raw in group}
        for raw in group:
            del new_variables[raw]

    def collapse_coefficients(coefficients):
        out = dict(coefficients)
        for name, group in aggregates.items():
            values = {Fraction(str(out.get(raw, 0))) for raw in group}
            if len(values) != 1:
                raise ValueError("aggregate_column_mismatch")
            value = values.pop()
            for raw in group:
                out.pop(raw, None)
            if value:
                out[name] = value
        return out

    return CanonicalIR(
        candidate.problem_name + "__aggregate_projection", new_variables,
        [replace(row, coeffs=collapse_coefficients(row.coeffs)) for row in candidate.constraints],
        candidate.objective_sense, collapse_coefficients(candidate.objective_coeffs),
        candidate.objective_constant,
        {**candidate.metadata, "structural_aggregate_collapse": aggregates},
    ), aggregates



@dataclass(frozen=True)
class GraphCandidate:
    candidate: str
    reference: str
    score: float
    evidence: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate": self.candidate,
            "reference": self.reference,
            "score": self.score,
            "evidence": list(self.evidence),
        }


class GraphCandidateGenerator:
    """Create conservative variable candidate sets with WL-style refinement.

    The graph contains variable, constraint, and objective nodes.  Initial
    labels omit raw variable names and coefficient magnitudes, so simple
    scaling and renaming remain candidates.  Exact refined colors improve the
    rank, but type-compatible fallbacks are retained to avoid false pruning.
    """

    def __init__(self, iterations: int = 3, max_candidates_per_variable: int = 0):
        if iterations < 0 or max_candidates_per_variable < 0:
            raise ValueError("Invalid graph-candidate limits")
        self.iterations = iterations
        self.max_candidates = max_candidates_per_variable

    @staticmethod
    def _graph(ir: CanonicalIR):
        nodes: Dict[str, Tuple[Any, ...]] = {}
        edges: Dict[str, List[Tuple[str, str]]] = {}

        def add_node(node: str, label: Tuple[Any, ...]):
            nodes[node] = label
            edges.setdefault(node, [])

        for name, variable in ir.variables.items():
            add_node(
                f"v:{name}",
                (
                    "variable", _kind(variable), _finite_shape(variable.lower_bound),
                    _finite_shape(variable.upper_bound), bool(variable.unit),
                    len(variable.index_sets), bool(variable.is_auxiliary),
                ),
            )
        for index, constraint in enumerate(ir.constraints):
            c = constraint.flip_to_leq()
            cnode = f"c:{index}"
            add_node(cnode, ("constraint", c.sense, len(c.coeffs), c.constant == 0))
            for variable, coefficient in c.coeffs.items():
                if variable not in ir.variables or coefficient == 0:
                    continue
                vnode = f"v:{variable}"
                edge_label = "positive" if coefficient > 0 else "negative"
                edges[cnode].append((vnode, edge_label))
                edges[vnode].append((cnode, edge_label))
        objective = "objective"
        add_node(objective, ("objective", ir.objective_sense,
                             sum(value != 0 for value in ir.objective_coeffs.values())))
        sign = 1 if ir.objective_sense == "minimize" else -1
        for variable, coefficient in ir.objective_coeffs.items():
            if variable not in ir.variables or coefficient == 0:
                continue
            vnode = f"v:{variable}"
            edge_label = "positive" if sign * coefficient > 0 else "negative"
            edges[objective].append((vnode, edge_label))
            edges[vnode].append((objective, edge_label))
        return nodes, edges

    def _colors(self, ir: CanonicalIR) -> Dict[str, str]:
        nodes, edges = self._graph(ir)
        colors = {node: _stable_hash(label) for node, label in nodes.items()}
        for _ in range(self.iterations):
            colors = {
                node: _stable_hash((nodes[node], sorted(
                    (edge_label, colors[neighbor])
                    for neighbor, edge_label in edges[node]
                )))
                for node in nodes
            }
        return {node[2:]: color for node, color in colors.items() if node.startswith("v:")}

    @staticmethod
    def _compatible(candidate: CanonicalVariable, reference: CanonicalVariable) -> bool:
        ck, rk = _kind(candidate), _kind(reference)
        if ck == "binary" or rk == "binary":
            return ck == rk
        if ck == "integer" or rk == "integer":
            return ck == rk
        if ck != rk:
            return False
        if candidate.unit and reference.unit and candidate.unit.lower() != reference.unit.lower():
            # Unit conversion is handled by the legacy certificate.  The graph
            # synthesizer does not guess whether two unknown unit strings agree.
            return False
        if candidate.index_sets and reference.index_sets:
            return len(candidate.index_sets) == len(reference.index_sets)
        return True

    def generate(self, reference: CanonicalIR, candidate: CanonicalIR) -> Dict[str, List[GraphCandidate]]:
        ref_colors, cand_colors = self._colors(reference), self._colors(candidate)
        result: Dict[str, List[GraphCandidate]] = {}
        for cand_name, cand_var in sorted(candidate.variables.items()):
            ranked: List[GraphCandidate] = []
            for ref_name, ref_var in sorted(reference.variables.items()):
                if not self._compatible(cand_var, ref_var):
                    continue
                evidence: List[str] = ["type-compatible"]
                score = 2.0
                if cand_colors.get(cand_name) == ref_colors.get(ref_name):
                    score += 4.0
                    evidence.append("wl-color")
                cand_degree = sum(cand_name in row.coeffs for row in candidate.constraints)
                ref_degree = sum(ref_name in row.coeffs for row in reference.constraints)
                score += 1.0 / (1.0 + abs(cand_degree - ref_degree))
                if (candidate.objective_coeffs.get(cand_name, 0) == 0) == (
                        reference.objective_coeffs.get(ref_name, 0) == 0):
                    score += 1.0
                    evidence.append("objective-role")
                if _normal_name(cand_name) == _normal_name(ref_name):
                    score += 2.0
                    evidence.append("normalized-name")
                if (cand_var.semantic_role and ref_var.semantic_role
                        and cand_var.semantic_role == ref_var.semantic_role):
                    score += 5.0
                    evidence.append("semantic-role")
                ranked.append(GraphCandidate(cand_name, ref_name, score, tuple(evidence)))
            ranked.sort(key=lambda item: (-item.score, item.reference))
            # Zero means no heuristic pruning.  Scores determine search order
            # only; every type-compatible coordinate remains in the declared
            # mapping universe.
            result[cand_name] = (
                ranked[:self.max_candidates] if self.max_candidates else ranked
            )
        return result


@dataclass(frozen=True)
class RelationOption:
    candidate: str
    expression: AffineExpression
    relation: str
    score: float
    evidence: Tuple[str, ...] = ()
    allow_overlap: bool = False

    @property
    def reference_variables(self) -> Tuple[str, ...]:
        return tuple(sorted(self.expression.coeffs))


@dataclass
class MappingHypothesis:
    substitutions: Dict[str, AffineExpression]
    relation_classes: Dict[str, str]
    score: float
    evidence: Dict[str, List[str]] = field(default_factory=dict)

    def serializable_substitutions(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {"coeffs": dict(expr.coeffs), "constant": expr.constant}
            for name, expr in self.substitutions.items()
        }

    def signature(self) -> Tuple[Any, ...]:
        return tuple(sorted(
            (name, tuple(sorted(expr.coeffs.items())), expr.constant)
            for name, expr in self.substitutions.items()
        ))


class RelationalMappingGrammar:
    """Finite, auditable mapping grammar used by the synthesis search."""

    def __init__(self, max_group_size: int = 3, beam_width: int = 0,
                 max_hypotheses: int = 256):
        if max_group_size < 0 or beam_width < 0 or max_hypotheses < 1:
            raise ValueError("Invalid mapping-grammar limits")
        self.max_group_size = max_group_size
        self.beam_width = beam_width
        self.max_hypotheses = max_hypotheses

    @staticmethod
    def _structured_groups(reference: CanonicalIR, candidate: CanonicalIR,
                           cand_name: str, pool: List[str]) -> List[Tuple[str, ...]]:
        """Return deterministic, unbounded-size groups supported by structure.

        These groups do not enumerate arbitrary subsets.  They are complete for
        the declared structured-aggregate atoms: shared semantic role, shared
        index signature, and the full compatible pool when the candidate has a
        single semantic coordinate.  The verifier still decides semantics.
        """
        groups = set()
        cand_var = candidate.variables[cand_name]
        if len(candidate.variables) == 1 and len(pool) >= 2:
            groups.add(tuple(sorted(pool)))
        if cand_var.semantic_role:
            same_role = tuple(sorted(
                name for name in pool
                if reference.variables[name].semantic_role == cand_var.semantic_role
            ))
            if len(same_role) >= 2:
                groups.add(same_role)
        cand_digits = tuple(re.findall(r"\d+", cand_name))
        if cand_digits:
            same_index = tuple(sorted(
                name for name in pool
                if tuple(re.findall(r"\d+", name))[-len(cand_digits):] == cand_digits
            ))
            if len(same_index) >= 2:
                groups.add(same_index)
        if cand_var.index_sets:
            same_index_sets = tuple(sorted(
                name for name in pool
                if reference.variables[name].index_sets == cand_var.index_sets
            ))
            if len(same_index_sets) >= 2:
                groups.add(same_index_sets)
        return sorted(groups, key=lambda group: (len(group), group))

    @staticmethod
    def _deduplicate(options: Iterable[RelationOption]) -> List[RelationOption]:
        best: Dict[Tuple[Any, ...], RelationOption] = {}
        for option in options:
            key = (tuple(sorted(option.expression.coeffs.items())), option.expression.constant)
            current = best.get(key)
            if (current is None
                    or (option.allow_overlap and not current.allow_overlap)
                    or (option.allow_overlap == current.allow_overlap
                        and option.score > current.score)):
                best[key] = option
        return sorted(best.values(), key=lambda item: (-item.score, item.relation,
                                                        item.reference_variables))

    @staticmethod
    def _bound_affine_options(cand_name: str, cand_var: CanonicalVariable,
                              ref_name: str, ref_var: CanonicalVariable,
                              base_score: float) -> Iterable[RelationOption]:
        if _kind(cand_var) != "continuous" or _kind(ref_var) != "continuous":
            return []
        if not all(isfinite(value) for value in (
                cand_var.lower_bound, cand_var.upper_bound,
                ref_var.lower_bound, ref_var.upper_bound)):
            return []
        ref_lower, ref_upper = (Fraction(str(v)) for v in (ref_var.lower_bound, ref_var.upper_bound))
        cand_lower, cand_upper = (Fraction(str(v)) for v in (cand_var.lower_bound, cand_var.upper_bound))
        ref_span = ref_upper - ref_lower
        cand_span = cand_upper - cand_lower
        if ref_span <= 0 or cand_span <= 0:
            return []
        positive = cand_span / ref_span
        pos_offset = cand_lower - positive * ref_lower
        negative = -positive
        neg_offset = cand_upper - negative * ref_lower
        return [
            RelationOption(cand_name, AffineExpression({ref_name: positive}, pos_offset),
                           "scale-offset", base_score + 0.5, ("finite-bounds",)),
            RelationOption(cand_name, AffineExpression({ref_name: negative}, neg_offset),
                           "scale-offset", base_score - 1.0, ("reversed-finite-bounds",)),
        ]

    @staticmethod
    def _epigraph_option(reference: CanonicalIR, candidate: CanonicalIR,
                         cand_name: str) -> Optional[RelationOption]:
        """Sound affine subset of epigraph elimination.

        Supports ``min t`` with exactly one non-bound lower-envelope row
        ``g(x) - t <= 0`` (and the maximize dual).  A true multi-piece max/min
        is deliberately not flattened to an affine expression.
        """
        coefficient = Fraction(str(candidate.objective_coeffs.get(cand_name, 0)))
        if coefficient == 0 or not reference.objective_coeffs:
            return None
        sign = 1 if candidate.objective_sense == "minimize" else -1
        if sign * coefficient <= 0:
            return None
        rows = [row.flip_to_leq() for row in candidate.constraints
                if row.coeffs.get(cand_name, 0) != 0]
        expected_sign = -1 if candidate.objective_sense == "minimize" else 1
        envelope = [row for row in rows
                    if row.coeffs.get(cand_name, 0.0) * expected_sign > 0]
        if len(envelope) != 1 or len(rows) != 1:
            return None
        ref_sign = 1 if reference.objective_sense == "minimize" else -1
        cand_sign = 1 if candidate.objective_sense == "minimize" else -1
        denom = cand_sign * coefficient
        if denom <= 0:
            return None
        expression = AffineExpression(
            {name: ref_sign * Fraction(str(value)) / denom
             for name, value in reference.objective_coeffs.items() if value != 0},
            ref_sign * Fraction(str(reference.objective_constant)) / denom,
        )
        return RelationOption(
            cand_name, expression, "epigraph", 3.0,
            ("single-affine-envelope", "objective-alignment"), allow_overlap=True,
        )

    def options(self, reference: CanonicalIR, candidate: CanonicalIR,
                graph_candidates: Dict[str, List[GraphCandidate]]) -> Dict[str, List[RelationOption]]:
        per_variable: Dict[str, List[RelationOption]] = {}
        for cand_name, cand_var in sorted(candidate.variables.items()):
            options: List[RelationOption] = []
            for edge in graph_candidates.get(cand_name, []):
                ref_var = reference.variables[edge.reference]
                options.append(RelationOption(
                    cand_name, AffineExpression({edge.reference: 1.0}, 0.0),
                    "rename", edge.score, edge.evidence,
                ))
                if _kind(cand_var) == _kind(ref_var) == "binary":
                    options.append(RelationOption(
                        cand_name, AffineExpression({edge.reference: -1.0}, 1.0),
                        "binary-complement", edge.score - 1.0,
                        edge.evidence + ("binary-domain",),
                    ))
                options.extend(self._bound_affine_options(
                    cand_name, cand_var, edge.reference, ref_var, edge.score
                ))

            # Aggregation is useful only when one candidate coordinate can cover
            # multiple reference coordinates of a compatible numeric kind.
            pool = [edge.reference for edge in graph_candidates.get(cand_name, [])]
            finite_group_limit = min(self.max_group_size, len(pool))
            for size in range(2, finite_group_limit + 1):
                for group in combinations(pool, size):
                    kinds = {_kind(reference.variables[name]) for name in group}
                    if _kind(cand_var) == "binary" or "continuous" in kinds and _kind(cand_var) == "integer":
                        continue
                    scores = [next(edge.score for edge in graph_candidates[cand_name]
                                   if edge.reference == name) for name in group]
                    options.append(RelationOption(
                        cand_name, AffineExpression({name: 1.0 for name in group}, 0.0),
                        "group-sum", sum(scores) / len(scores) - 1.0,
                        ("graph-compatible-group",),
                    ))

            # Structured groups may be much larger than max_group_size (e.g.
            # 30 detailed diet variables represented by one total).  They are
            # finite atoms derived from declared structure, not arbitrary
            # heuristic subsets.
            for group in self._structured_groups(reference, candidate, cand_name, pool):
                kinds = {_kind(reference.variables[name]) for name in group}
                if (_kind(cand_var) == "binary"
                        or ("continuous" in kinds and _kind(cand_var) == "integer")):
                    continue
                scores = [
                    next(edge.score for edge in graph_candidates[cand_name]
                         if edge.reference == name)
                    for name in group
                ]
                options.append(RelationOption(
                    cand_name,
                    AffineExpression({name: 1.0 for name in group}, 0.0),
                    "structured-group-sum",
                    sum(scores) / len(scores) - 1.0,
                    ("structure-complete-group",),
                ))
                options.append(RelationOption(
                    cand_name,
                    AffineExpression({name: -1.0 for name in group}, 0.0),
                    "structured-group-sign",
                    sum(scores) / len(scores) - 2.0,
                    ("structure-complete-group", "sign-change"),
                ))

            epigraph = self._epigraph_option(reference, candidate, cand_name)
            if epigraph is not None:
                options.append(epigraph)
            per_variable[cand_name] = self._deduplicate(options)
        return per_variable

    @staticmethod
    def _may_project_without_mapping(candidate: CanonicalIR, name: str) -> bool:
        var = candidate.variables[name]
        if candidate.objective_coeffs.get(name, 0) != 0:
            return False
        lowered = name.lower()
        return (var.is_auxiliary
                or lowered.startswith(("slack", "aux", "surplus"))
                or lowered in {"s", "u", "v"})

    def stream(self, reference, candidate, graph_candidates):
        options = self.options(reference, candidate, graph_candidates)
        names = [n for n in sorted(candidate.variables)
                 if not self._may_project_without_mapping(candidate, n)
                 or candidate.objective_coeffs.get(n, 0) != 0]
        names.sort(key=lambda n: (len(options.get(n, [])), n))
        state = {"complete": False, "generated": 0,
                 "universe_digest": _stable_hash({
                     "grammar": "relational-v3-exact", "names": names,
                     "options": {n: [(o.relation, o.expression.coeffs, o.expression.constant,
                                       o.allow_overlap) for o in options.get(n, [])] for n in names},
                 })}
        def visit(position, score, chosen, used):
            if position == len(names):
                state["generated"] += 1
                yield MappingHypothesis(
                    {n: o.expression for n, o in chosen.items()},
                    {n: o.relation for n, o in chosen.items()}, score,
                    {n: list(o.evidence) for n, o in chosen.items()},
                )
                return
            name = names[position]
            for option in options.get(name, []):
                refs = set(option.reference_variables)
                if not option.allow_overlap and refs & used:
                    continue
                yield from visit(position + 1, score + option.score,
                                 {**chosen, name: option},
                                 used if option.allow_overlap else used | refs)
        def bounded():
            for hypothesis in visit(0, 0.0, {}, set()):
                if state["generated"] > self.max_hypotheses:
                    return
                yield hypothesis
            state["complete"] = True
        return bounded(), state

    def enumerate_with_metadata(self, reference, candidate, graph_candidates):
        iterator, state = self.stream(reference, candidate, graph_candidates)
        hypotheses = list(iterator)
        hypotheses.sort(key=lambda item: (-item.score, item.signature()))
        return hypotheses, state["complete"], state["generated"]

    def enumerate(self, reference: CanonicalIR, candidate: CanonicalIR,
                  graph_candidates: Dict[str, List[GraphCandidate]]) -> List[MappingHypothesis]:
        hypotheses, _, _ = self.enumerate_with_metadata(
            reference, candidate, graph_candidates
        )
        return hypotheses


@dataclass
class MappingSynthesisResult:
    certificate: Optional[ProjectionCertificate]
    hypothesis: Optional[MappingHypothesis]
    status: str
    reason: str
    trace: List[Dict[str, Any]]
    graph_candidates: Dict[str, List[Dict[str, Any]]]
    right: Optional[CounterexampleWitness] = None
    left: Optional[CounterexampleWitness] = None
    feedback_enabled: bool = True
    search_universe_digest: Optional[str] = None
    search_complete: bool = False
    hypotheses_generated: int = 0
    verification_complete: bool = False
    witness_bank: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        counterexamples_found = sum(
            len(item.get("counterexamples") or []) for item in self.trace
        )
        return {
            "status": self.status,
            "reason": self.reason,
            "hypotheses_tested": getattr(self.trace, "total", len(self.trace)),
            "hypotheses_generated": self.hypotheses_generated,
            "search_complete": self.search_complete,
            "enumeration_complete": self.search_complete,
            "verification_complete": self.verification_complete,
            "status_counts": dict(getattr(self.trace, "counts", Counter(x["status"] for x in self.trace))),
            "witness_bank": self.witness_bank,
            "trace_truncated": getattr(self.trace, "total", len(self.trace)) > len(self.trace),
            "search_universe_digest": self.search_universe_digest,
            "selected_score": self.hypothesis.score if self.hypothesis else None,
            "selected_relations": (
                dict(self.hypothesis.relation_classes) if self.hypothesis else {}
            ),
            "feedback_enabled": self.feedback_enabled,
            "counterexamples_found": counterexamples_found,
            "counterexamples_learned": (
                counterexamples_found if self.feedback_enabled else 0
            ),
            "hypotheses_pruned_by_feedback": sum(
                item.get("status") == "counterexample-pruned" for item in self.trace
            ),
            "trace": list(self.trace),
            "graph_candidates": dict(self.graph_candidates),
        }


class CounterexampleGuidedMappingSynthesizer:
    """Try ranked mappings; solver witnesses eliminate inconsistent hypotheses."""

    def __init__(self, *, graph_iterations: int = 3,
                 max_candidates_per_variable: int = 0, max_group_size: int = 3,
                 beam_width: int = 0, max_hypotheses: int = 256,
                 ambiguity_margin: float = 0.0, tolerance: float = 1e-5,
                 counterexample_feedback: bool = True):
        self.generator = GraphCandidateGenerator(
            graph_iterations, max_candidates_per_variable
        )
        self.grammar = RelationalMappingGrammar(
            max_group_size, beam_width, max_hypotheses
        )
        self.max_hypotheses = max_hypotheses
        self.ambiguity_margin = ambiguity_margin
        self.tolerance = tolerance
        self.counterexample_feedback = counterexample_feedback

    @staticmethod
    def _combined(right: CounterexampleWitness, left: CounterexampleWitness) -> str:
        if "disproved" in (right.status, left.status):
            return "disproved"
        if right.status == left.status == "certified":
            return "certified"
        if all(value.status in ("certified", "within_tolerance") for value in (right, left)):
            return "within_tolerance"
        return "unresolved"

    @staticmethod
    def _trace_entry(index: int, hypothesis: MappingHypothesis, status: str,
                     reason: str, right=None, left=None,
                     feedback_from=None) -> Dict[str, Any]:
        entry = {
            "iteration": index,
            "score": hypothesis.score,
            "relations": dict(hypothesis.relation_classes),
            "substitutions": hypothesis.serializable_substitutions(),
            "status": status,
            "reason": reason,
        }
        witnesses = []
        for item in (right, left):
            if item is not None and item.status == "disproved":
                witnesses.append({
                    "direction": item.direction,
                    "violated_constraints": list(item.violated_constraints),
                    "point": dict(item.variable_assignment),
                })
        if witnesses:
            entry["counterexamples"] = witnesses
        if feedback_from:
            entry["feedback_from_iterations"] = list(feedback_from)
        return entry

    @staticmethod
    def _counterexample_rejects(reference: CanonicalIR, projected: CanonicalIR,
                                witness: CounterexampleWitness) -> bool:
        """Return whether an earlier exact witness also refutes ``projected``.

        This is the feedback step of the finite CEGIS loop.  It is deliberately
        conservative: a hypothesis is pruned only when the stored point is a
        complete, independently replayable counterexample in the same direction.
        The check changes search order/cost, never the final semantic criterion.
        """
        if witness.status != "disproved" or not witness.variable_assignment:
            return False
        point = witness.variable_assignment
        if witness.direction == "under_constraining":
            return (
                point_is_feasible(projected, point)
                and point_violates(reference, point)
            )
        if witness.direction == "over_constraining":
            return (
                point_is_feasible(reference, point)
                and point_violates(projected, point)
            )
        return False

    def synthesize(self, reference: CanonicalIR, candidate: CanonicalIR,
                   directed: DirectedDiscrepancyEvaluator, budget: QueryBudget,
                   safety_box_bound: Optional[float] = None,
                   contract_check: Optional[
                       Callable[[CanonicalIR], Tuple[bool, str]]
                   ] = None) -> MappingSynthesisResult:
        graph = self.generator.generate(reference, candidate)
        graph_dict = {name: [item.to_dict() for item in items] for name, items in graph.items()}
        hypotheses, enumeration = self.grammar.stream(reference, candidate, graph)
        universe_digest = enumeration["universe_digest"]
        class BoundedTrace(list):
            def __init__(self):
                super().__init__()
                self.total = 0
                self.counts = Counter()
            def append(self, entry):
                self.total += 1
                self.counts[entry["status"]] += 1
                if len(self) < 128:
                    super().append(entry)
        tested = BoundedTrace()
        accepted = []
        disproved = []
        learned_counterexamples: List[Tuple[int, CounterexampleWitness]] = []
        for index, hypothesis in enumerate(hypotheses, start=1):
            if budget.remaining <= 0:
                break
            overlap_candidates = {
                name for name, relation in hypothesis.relation_classes.items()
                if relation == "epigraph"
            }
            cert = build_projection_certificate(
                reference, candidate, hypothesis.serializable_substitutions(),
                tolerance=0,
                allow_relational=True, strict_provided=True,
                overlap_candidates=overlap_candidates,
            )
            if not cert.is_verified:
                tested.append(self._trace_entry(
                    index, hypothesis, "invalid", cert.reason
                ))
                continue
            cert.relation_classes.update(hypothesis.relation_classes)
            prefix = "graph-cegis+" if self.counterexample_feedback else "graph-relational+"
            cert.detection_method = prefix + cert.detection_method
            try:
                projected = cert.project_ir(candidate, reference)
            except ValueError as exc:
                tested.append(self._trace_entry(index, hypothesis, "invalid", str(exc)))
                continue
            from src.equiceval.mapping_image import find_candidate_image_certificate
            if find_candidate_image_certificate(reference, candidate, cert, budget) is None:
                tested.append(self._trace_entry(
                    index, hypothesis, "unresolved", "candidate_image_coverage_not_certified"))
                continue
            if self.counterexample_feedback:
                feedback_from = [
                    source_iteration
                    for source_iteration, witness in learned_counterexamples
                    if self._counterexample_rejects(reference, projected, witness)
                ]
                if feedback_from:
                    tested.append(self._trace_entry(
                        index,
                        hypothesis,
                        "counterexample-pruned",
                        "rejected-by-prior-counterexample",
                        feedback_from=feedback_from,
                    ))
                    continue
            if contract_check:
                contract_ok, contract_reason = contract_check(projected)
                if contract_ok is False:
                    tested.append(self._trace_entry(index, hypothesis, "disproved", contract_reason))
                    if not disproved:
                        right = CounterexampleWitness("under_constraining", float("nan"), {}, [])
                        left = CounterexampleWitness("over_constraining", float("nan"), {}, [])
                        disproved.append((hypothesis, cert, right, left))
                    continue
            right = directed.evaluate_delta_right(
                reference, projected, safety_box_bound, budget
            )
            left = (CounterexampleWitness("over_constraining", float("nan"), {}, [])
                    if right.status == "disproved" and getattr(directed, "stop_on_witness", False)
                    else directed.evaluate_delta_left(reference, projected, safety_box_bound, budget))
            status = self._combined(right, left)
            reason = "two-way-verifier-" + status
            if status in ("certified", "within_tolerance") and contract_check:
                contract_ok, contract_reason = contract_check(projected)
                if contract_ok is not True:
                    status = "disproved" if contract_ok is False else "unresolved"
                    reason = contract_reason
            tested.append(self._trace_entry(
                index, hypothesis, status, reason, right, left
            ))
            item = (hypothesis, cert, right, left)
            if status in ("certified", "within_tolerance"):
                accepted.append(item)
                # Hypotheses are score-sorted. The first certificate is enough;
                # later mappings cannot strengthen the semantic conclusion.
                break
            if status == "disproved":
                if not disproved:
                    disproved.append(item)
                for witness in (right, left):
                    if witness.status == "disproved" and witness.variable_assignment:
                        if not any(w.variable_assignment == witness.variable_assignment
                                   and w.direction == witness.direction
                                   for _, w in learned_counterexamples):
                            learned_counterexamples.append((index, witness))

        search_complete = enumeration["complete"]
        hypotheses_generated = enumeration["generated"]
        verification_complete = bool(
            search_complete and tested.total > 0
            and sum(tested.counts[k] for k in ("disproved", "counterexample-pruned")) == tested.total
        )
        bank = [w.to_dict() for _, w in learned_counterexamples]
        if accepted:
            hypothesis, cert, right, left = accepted[0]
            cert.search_trace = tested
            semantic_status = self._combined(right, left)
            cert.mapping_status = (
                "certified-by-two-way-verifier"
                if semantic_status == "certified"
                else "numerically-accepted-by-two-way-verifier"
            )
            return MappingSynthesisResult(
                cert, hypothesis, semantic_status,
                "mapping-found-and-two-way-verified",
                tested, graph_dict, right, left,
                feedback_enabled=self.counterexample_feedback,
                search_universe_digest=universe_digest,
                search_complete=search_complete,
                hypotheses_generated=hypotheses_generated,
            )

        if disproved and verification_complete:
            # Negative aggregate statements are allowed only after every map in
            # the declared finite universe has been checked or soundly pruned.
            hypothesis, cert, right, left = disproved[0]
            cert.search_trace = tested
            cert.mapping_status = "all-declared-mappings-refuted"
            return MappingSynthesisResult(
                cert, hypothesis, "disproved", "all-declared-mappings-refuted",
                tested, graph_dict, right, left,
                feedback_enabled=self.counterexample_feedback,
                search_universe_digest=universe_digest,
                search_complete=True,
                hypotheses_generated=hypotheses_generated,
                verification_complete=True, witness_bank=bank,
            )

        return MappingSynthesisResult(
            None, None, "unresolved",
            ("mapping-resource-cap-before-complete-search"
             if not search_complete else "mapping-search-exhausted-without-decision"),
            tested, graph_dict, feedback_enabled=self.counterexample_feedback,
            search_universe_digest=universe_digest,
            search_complete=search_complete,
            hypotheses_generated=hypotheses_generated,
        )
