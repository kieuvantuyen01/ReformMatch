"""Typed, fail-closed semantic profile and replayable mapping artifacts.

The evaluator historically returned one verdict.  That remains available for
backwards compatibility, but it is now derived from the relation profile below.
Every relation is explicit about uncertainty: unsupported structure and an
incomplete search are never silently converted to ``false``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
import json
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from src.equiceval.contracts import ARGMIN, FEASIBLE_SET, OBJECTIVE_AFFINE, OBJECTIVE_VALUE


RELATION_STATUSES = frozenset(
    {"true", "false", "unknown", "unsupported", "not_applicable", "absent"}
)


def _digest(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _rational_text(value: Any) -> str:
    """Serialize an input decimal as an exact rational string."""
    return str(Fraction(str(value)))


@dataclass(frozen=True)
class RelationOutcome:
    status: str
    reason_code: Optional[str] = None
    evidence_ids: Tuple[str, ...] = ()
    verifier_status: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in RELATION_STATUSES:
            raise ValueError(f"Unknown relation status: {self.status!r}")
        if self.status in {"unknown", "unsupported", "absent"} and not self.reason_code:
            raise ValueError(f"{self.status} outcomes require a reason_code")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "evidence_ids": list(self.evidence_ids),
            "verifier_status": self.verifier_status,
        }


def relation_outcome(
    status: str,
    reason_code: Optional[str] = None,
    evidence_ids: Iterable[str] = (),
    verifier_status: Optional[str] = None,
) -> RelationOutcome:
    return RelationOutcome(status, reason_code, tuple(evidence_ids), verifier_status)


@dataclass(frozen=True)
class StructuralWitness:
    side: str
    reason_code: str
    details: Mapping[str, Any]

    @property
    def evidence_id(self) -> str:
        return "structural:" + _digest(self.to_dict())[:20]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": "structural_witness",
            "side": self.side,
            "reason_code": self.reason_code,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class MappingCertificate:
    """Portable mapping artifact using exact decimal-rational coefficients.

    The current Canonical IR stores substitutions as
    ``candidate_from_reference``. For a bijection,
    ``reference_from_candidate`` stores its verified inverse. For a genuine
    many-to-one projection it instead stores the exact declared quotient map;
    ``candidate_from_reference`` is empty and ``map_class`` remains
    ``affine_projection``.
    """

    map_id: str
    relation_classes: Mapping[str, str]
    candidate_from_reference: Mapping[str, Mapping[str, Any]]
    reference_from_candidate: Optional[Mapping[str, Mapping[str, Any]]]
    candidate_auxiliaries: Tuple[str, ...]
    reference_eliminations: Mapping[str, Mapping[str, Any]]
    search_universe_digest: Optional[str]
    search_complete: bool
    objective_projection: Optional[Mapping[str, Any]] = None
    raw_aggregate_relations: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    evidence_by_relation: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    proposal_provenance: Optional[Mapping[str, Any]] = None
    number_semantics: str = "exact rational from decimal spelling"

    @staticmethod
    def _exact_expression(expression: Any) -> Dict[str, Any]:
        return {
            "coeffs": {
                name: _rational_text(value)
                for name, value in sorted(expression.coeffs.items())
                if Fraction(str(value)) != 0
            },
            "constant": _rational_text(expression.constant),
        }

    @classmethod
    def from_projection(
        cls,
        projection: Any,
        *,
        search_universe_digest: Optional[str] = None,
        search_complete: bool = False,
        raw_aggregate_relations: Optional[Mapping[str, Mapping[str, Any]]] = None,
        evidence_by_relation: Optional[Mapping[str, Iterable[str]]] = None,
        proposal_provenance: Optional[Mapping[str, Any]] = None,
        exact_candidate_from_reference: Optional[
            Mapping[str, Mapping[str, Any]]
        ] = None,
        exact_reference_from_candidate: Optional[
            Mapping[str, Mapping[str, Any]]
        ] = None,
    ) -> "MappingCertificate":
        forward = (
            {
                name: {
                    "coeffs": dict(expression["coeffs"]),
                    "constant": str(expression["constant"]),
                }
                for name, expression in sorted(
                    exact_candidate_from_reference.items()
                )
            }
            if exact_candidate_from_reference is not None
            else {
                name: cls._exact_expression(expression)
                for name, expression in sorted(projection.affine_substitutions.items())
            }
        )
        inverse: Dict[str, Dict[str, Any]] = {}
        invertible = True
        used_reference = set()
        for candidate_name, expression in sorted(projection.affine_substitutions.items()):
            nonzero = [
                (name, Fraction(str(value)))
                for name, value in expression.coeffs.items()
                if Fraction(str(value)) != 0
            ]
            if len(nonzero) != 1:
                invertible = False
                break
            reference_name, coefficient = nonzero[0]
            if reference_name in used_reference or coefficient == 0:
                invertible = False
                break
            used_reference.add(reference_name)
            inverse[reference_name] = {
                "coeffs": {candidate_name: str(Fraction(1, 1) / coefficient)},
                "constant": str(-Fraction(str(expression.constant)) / coefficient),
            }
        exact_raw_aggregates = {
            virtual: {
                raw: _rational_text(value)
                for raw, value in sorted(expression.items())
            }
            for virtual, expression in sorted((raw_aggregate_relations or {}).items())
        }
        if exact_raw_aggregates and invertible:
            raw_inverse: Dict[str, Dict[str, Any]] = {}
            for reference_name, expression in inverse.items():
                coefficients: Dict[str, Fraction] = {}
                for candidate_name, value in expression["coeffs"].items():
                    coefficient = Fraction(value)
                    aggregate = exact_raw_aggregates.get(candidate_name)
                    if aggregate is None:
                        coefficients[candidate_name] = (
                            coefficients.get(candidate_name, Fraction(0)) + coefficient
                        )
                    else:
                        for raw_name, raw_value in aggregate.items():
                            coefficients[raw_name] = (
                                coefficients.get(raw_name, Fraction(0))
                                + coefficient * Fraction(raw_value)
                            )
                raw_inverse[reference_name] = {
                    "coeffs": {
                        name: str(value) for name, value in sorted(coefficients.items())
                    },
                    "constant": expression["constant"],
                }
            inverse = raw_inverse
        if exact_reference_from_candidate is not None:
            inverse = {
                name: {
                    "coeffs": dict(expression["coeffs"]),
                    "constant": str(expression["constant"]),
                }
                for name, expression in sorted(
                    exact_reference_from_candidate.items()
                )
            }
            invertible = True
        elif projection.existential_variables or projection.ref_eliminations:
            invertible = False

        objective_projection = (
            cls._exact_expression(projection.objective_projection)
            if projection.objective_projection is not None else None
        )
        payload = {
            "relations": dict(sorted(projection.relation_classes.items())),
            "candidate_from_reference": forward,
            "reference_from_candidate": inverse if invertible else None,
            "candidate_auxiliaries": sorted(projection.existential_variables),
            "reference_eliminations": {
                name: cls._exact_expression(expression)
                for name, expression in sorted(projection.ref_eliminations.items())
            },
            "search_universe_digest": search_universe_digest,
            "search_complete": bool(search_complete),
            "raw_aggregate_relations": exact_raw_aggregates,
        }
        # Preserve v1 map identifiers for bijective mappings.  The extra field
        # participates in the digest only when a non-square objective quotient
        # actually exists.
        if objective_projection is not None:
            payload["objective_projection"] = objective_projection
        return cls(
            map_id="map:" + _digest(payload)[:20],
            relation_classes=dict(projection.relation_classes),
            candidate_from_reference=forward,
            reference_from_candidate=inverse if invertible else None,
            candidate_auxiliaries=tuple(sorted(projection.existential_variables)),
            reference_eliminations=payload["reference_eliminations"],
            search_universe_digest=search_universe_digest,
            search_complete=bool(search_complete),
            objective_projection=objective_projection,
            raw_aggregate_relations=exact_raw_aggregates,
            evidence_by_relation={
                name: tuple(values)
                for name, values in (evidence_by_relation or {}).items()
            },
            proposal_provenance=(
                dict(proposal_provenance) if proposal_provenance is not None else None
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "map_id": self.map_id,
            "map_class": (
                "bijective_affine" if (self.reference_from_candidate is not None
                                       and not self.raw_aggregate_relations
                                       and not self.candidate_auxiliaries
                                       and not self.reference_eliminations)
                else "affine_projection"
            ),
            "relation_classes": dict(self.relation_classes),
            "candidate_from_reference": dict(self.candidate_from_reference),
            "reference_from_candidate": (
                dict(self.reference_from_candidate)
                if self.reference_from_candidate is not None else None
            ),
            "candidate_auxiliaries": list(self.candidate_auxiliaries),
            "reference_eliminations": dict(self.reference_eliminations),
            "objective_projection": (
                dict(self.objective_projection)
                if self.objective_projection is not None else None
            ),
            "search_universe_digest": self.search_universe_digest,
            "search_complete": self.search_complete,
            "raw_aggregate_relations": {
                name: dict(expression)
                for name, expression in self.raw_aggregate_relations.items()
            },
            "evidence_by_relation": {
                name: list(values) for name, values in self.evidence_by_relation.items()
            },
            "proposal_provenance": (
                dict(self.proposal_provenance)
                if self.proposal_provenance is not None else None
            ),
            "number_semantics": self.number_semantics,
        }


@dataclass(frozen=True)
class SemanticRelationProfile:
    ingestion: RelationOutcome
    alignment: RelationOutcome
    feasible_same_space: RelationOutcome
    feasible_projected: RelationOutcome
    objective_order: RelationOutcome
    optimal_value: RelationOutcome
    optimizer_set: RelationOutcome
    profile_version: str = "equiceval-semantic-profile-v1"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_version": self.profile_version,
            "ingestion": self.ingestion.to_dict(),
            "alignment": self.alignment.to_dict(),
            "feasible_same_space": self.feasible_same_space.to_dict(),
            "feasible_projected": self.feasible_projected.to_dict(),
            "objective_order": self.objective_order.to_dict(),
            "optimal_value": self.optimal_value.to_dict(),
            "optimizer_set": self.optimizer_set.to_dict(),
        }

    def derive_verdict(self, contract: str) -> str:
        """Derive the legacy verdict without turning uncertainty into false."""
        if self.ingestion.status == "false":
            return "disproved"
        if self.ingestion.status in {"unknown", "absent"}:
            return "unresolved"
        if self.ingestion.status == "unsupported":
            return "unsupported"
        required = [self.feasible_projected]
        if contract == OBJECTIVE_AFFINE:
            required.append(self.objective_order)
        elif contract == OBJECTIVE_VALUE:
            required.append(self.optimal_value)
        elif contract == ARGMIN:
            required.append(self.optimizer_set)
        elif contract != FEASIBLE_SET:
            return "unsupported"

        if any(item.status == "false" for item in required):
            return "disproved"
        if (self.alignment.status == "unsupported"
                or any(item.status == "unsupported" for item in required)):
            return "unsupported"
        if self.alignment.status != "true":
            # Failing to find an alignment is not evidence that no valid
            # alignment exists.  The only sound headline is therefore unknown.
            return "unresolved"
        if any(item.status in {"unknown", "absent", "not_applicable"} for item in required):
            return "unresolved"
        return "certified"


def empty_profile(reason_code: str = "evaluation_not_completed") -> SemanticRelationProfile:
    unknown = relation_outcome("unknown", reason_code)
    return SemanticRelationProfile(
        ingestion=unknown,
        alignment=relation_outcome("absent", "ingestion_not_established"),
        feasible_same_space=relation_outcome("absent", "alignment_not_established"),
        feasible_projected=relation_outcome("absent", "alignment_not_established"),
        objective_order=relation_outcome("absent", "feasibility_not_established"),
        optimal_value=relation_outcome("absent", "feasibility_not_established"),
        optimizer_set=relation_outcome("absent", "feasibility_not_established"),
    )
