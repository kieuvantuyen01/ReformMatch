"""LLM-assisted mapping proposals with fail-closed formal verification.

The LLM is a proposal mechanism only.  It emits a small, typed JSON object in
the direction ``reference = affine(candidate)``.  This module validates that
object, performs exact rational inversion where possible, and hands the result
to the same projection builder and two-way verifier used by deterministic
EquiCEval.  Invalid or refuted proposals can only yield ``unresolved``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from jsonschema import Draft202012Validator

from src.equiceval.canonical_ir import (
    AffineExpression,
    CanonicalIR,
    CanonicalConstraint,
    _exact_decimal_float,
    ProjectionCertificate,
    build_projection_certificate,
)
from src.equiceval.directed_query import CounterexampleWitness, DirectedDiscrepancyEvaluator
from src.llm.base import LLMClient, LLMResponse
from src.utils.solver_wrapper import QueryBudget


PROPOSAL_SCHEMA_VERSION = "equiceval-llm-mapping-proposal-v2"
DEFAULT_PROPOSAL_SCHEMA = (
    Path(__file__).resolve().parents[2] / "schemas" / "llm_mapping_proposal_v2.schema.json"
)
DEFAULT_MAPPING_PROMPT = (
    Path(__file__).resolve().parents[2] / "prompts" / "equiceval_mapping_proposer_v2.txt"
)
EXACT_NUMBER_PATTERN = re.compile(
    r"^-?(0|[1-9][0-9]*)(/[1-9][0-9]*|\.[0-9]+)?$"
)
ALLOWED_RELATION_TYPES = frozenset({
    "rename", "scale", "complement", "aggregate", "split", "slack",
    "epigraph", "objective_transform",
})


class ProposalValidationError(ValueError):
    """A proposal is malformed or cannot be compiled soundly."""


def _stable_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )


def _sha256_text(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _proposal_schema_version(schema_path: Path) -> str:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    try:
        version = schema["properties"]["schema_version"]["const"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Proposal schema must declare schema_version.const") from exc
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Proposal schema version must be a non-empty string")
    return version


def _rational(value: str) -> Fraction:
    if not isinstance(value, str) or not EXACT_NUMBER_PATTERN.fullmatch(value):
        raise ProposalValidationError(f"not an exact numeric string: {value!r}")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ProposalValidationError(f"invalid rational: {value!r}") from exc


def _number_for_prompt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == float("inf"):
        return "+inf"
    if number == float("-inf"):
        return "-inf"
    return str(value)


def serialize_typed_ir(ir: CanonicalIR) -> Dict[str, Any]:
    """Return the deterministic, label-free IR supplied to mapping proposers."""
    return {
        "problem_name": ir.problem_name,
        "variables": {
            name: {
                "type": variable.var_type,
                "lower_bound": _number_for_prompt(variable.lower_bound),
                "upper_bound": _number_for_prompt(variable.upper_bound),
                "unit": variable.unit or None,
                "is_auxiliary": bool(variable.is_auxiliary),
                "index_sets": list(variable.index_sets),
            }
            for name, variable in sorted(ir.variables.items())
        },
        "constraints": [
            {
                "name": row.name,
                "coeffs": {
                    name: _number_for_prompt(value)
                    for name, value in sorted(row.coeffs.items())
                },
                "constant": _number_for_prompt(row.constant),
                "sense": row.sense,
            }
            for row in ir.constraints
        ],
        "objective": {
            "sense": ir.objective_sense,
            "coeffs": {
                name: _number_for_prompt(value)
                for name, value in sorted(ir.objective_coeffs.items())
            },
            "constant": _number_for_prompt(ir.objective_constant),
        },
    }


@dataclass(frozen=True)
class MappingProposal:
    rank: int
    relation_types: Tuple[str, ...]
    reference_from_candidate: Mapping[str, Mapping[str, Any]]
    project_out: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "relation_types": list(self.relation_types),
            "reference_from_candidate": {
                name: {
                    "coeffs": dict(expression["coeffs"]),
                    "constant": expression["constant"],
                }
                for name, expression in self.reference_from_candidate.items()
            },
            "project_out": list(self.project_out),
        }


def parse_mapping_response(
    raw_text: str,
    *,
    schema_path: Path = DEFAULT_PROPOSAL_SCHEMA,
    max_proposals: int = 8,
) -> Tuple[MappingProposal, ...]:
    """Strictly parse one response; Markdown fences and prose are rejected."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProposalValidationError("empty_response")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ProposalValidationError("response_is_not_strict_json") from exc
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        location = "/".join(str(part) for part in first.path) or "$"
        raise ProposalValidationError(f"schema_error:{location}:{first.message}")
    raw_proposals = payload["proposals"]
    if len(raw_proposals) > max_proposals:
        raise ProposalValidationError("too_many_proposals")
    ranks = [item["rank"] for item in raw_proposals]
    if len(ranks) != len(set(ranks)):
        raise ProposalValidationError("duplicate_proposal_rank")
    if ranks != sorted(ranks):
        raise ProposalValidationError("proposal_ranks_not_sorted")
    proposals = []
    for item in raw_proposals:
        normalized_expressions: Dict[str, Dict[str, Any]] = {}
        for name, expression in item["reference_from_candidate"].items():
            constant = _rational(expression["constant"])
            normalized_coefficients: Dict[str, str] = {}
            for variable, value in expression["coeffs"].items():
                coefficient = _rational(value)
                if coefficient == 0:
                    raise ProposalValidationError("zero_coefficients_must_be_omitted")
                normalized_coefficients[variable] = str(coefficient)
            normalized_expressions[name] = {
                "coeffs": normalized_coefficients,
                "constant": str(constant),
            }
        relations = tuple(item["relation_types"])
        if not set(relations) <= ALLOWED_RELATION_TYPES:
            raise ProposalValidationError("unknown_relation_type")
        proposals.append(MappingProposal(
            rank=item["rank"],
            relation_types=relations,
            reference_from_candidate=normalized_expressions,
            project_out=tuple(item["project_out"]),
        ))
    return tuple(proposals)


@dataclass(frozen=True)
class MappingProposalBatch:
    provider_id: str
    model_id: str
    model_revision: Optional[str]
    proposal_schema_version: str
    prompt_template_sha256: str
    request_prompt_sha256: str
    raw_response_sha256: str
    request_fingerprint_sha256: Optional[str]
    proposals: Tuple[MappingProposal, ...]
    schema_status: str
    error_code: Optional[str]
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cost_usd: Optional[float]
    cache_key: str
    cache_hit: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "proposal_schema_version": self.proposal_schema_version,
            "prompt_template_sha256": self.prompt_template_sha256,
            "request_prompt_sha256": self.request_prompt_sha256,
            "raw_response_sha256": self.raw_response_sha256,
            "request_fingerprint_sha256": self.request_fingerprint_sha256,
            "proposal_count": len(self.proposals),
            "schema_status": self.schema_status,
            "error_code": self.error_code,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_seconds": self.latency_seconds,
            "cost_usd": self.cost_usd,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
        }


class MappingProposalProvider(Protocol):
    provider_id: str

    def propose(self, reference: CanonicalIR, candidate: CanonicalIR) -> MappingProposalBatch:
        """Return proposals without assigning a semantic verdict."""


class CachedMappingProposalProvider:
    """Expose another provider's frozen cache without permitting model calls."""

    def __init__(self, source: "LLMMappingProposalProvider") -> None:
        self.source = source
        self.provider_id = source.provider_id

    def propose(
        self, reference: CanonicalIR, candidate: CanonicalIR
    ) -> MappingProposalBatch:
        return self.source.propose_cached(reference, candidate)


class LLMMappingProposalProvider:
    """Wrap an existing LLM client with a frozen prompt and content cache."""

    def __init__(
        self,
        client: LLMClient,
        *,
        provider_id: str,
        model_revision: Optional[str] = None,
        prompt_path: Path = DEFAULT_MAPPING_PROMPT,
        schema_path: Path = DEFAULT_PROPOSAL_SCHEMA,
        cache_dir: Optional[Path] = None,
        max_proposals: int = 8,
        input_usd_per_million_tokens: Optional[float] = None,
        output_usd_per_million_tokens: Optional[float] = None,
    ) -> None:
        if not provider_id.strip():
            raise ValueError("provider_id must be non-empty")
        if not 1 <= max_proposals <= 8:
            raise ValueError("max_proposals must be between 1 and 8")
        self.client = client
        self.provider_id = provider_id
        self.model_revision = model_revision
        self.prompt_path = Path(prompt_path)
        self.schema_path = Path(schema_path)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_proposals = max_proposals
        self.input_rate = input_usd_per_million_tokens
        self.output_rate = output_usd_per_million_tokens
        self.prompt_template = self.prompt_path.read_text(encoding="utf-8")
        self.prompt_template_sha256 = _sha256_text(self.prompt_template)
        self.proposal_schema_version = _proposal_schema_version(self.schema_path)

    def _declared_parameters(self) -> Dict[str, Any]:
        names = (
            "temperature", "max_tokens", "top_p", "seed", "disable_thinking",
            "technical_retries", "region_name",
        )
        return {
            name: getattr(self.client, name)
            for name in names
            if hasattr(self.client, name)
        }

    def _request(self, reference: CanonicalIR, candidate: CanonicalIR) -> Tuple[str, str]:
        payload = {
            "reference_ir": serialize_typed_ir(reference),
            "candidate_ir": serialize_typed_ir(candidate),
        }
        if self.proposal_schema_version.endswith("-v1"):
            encoded = json.dumps(
                payload, ensure_ascii=False, sort_keys=True, indent=2
            )
        else:
            # Whitespace in the typed IR carries no semantics.  Compact v2
            # requests leave more context for large scheduling formulations.
            encoded = json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
        prompt = self.prompt_template.rstrip() + "\n\n" + encoded
        return prompt, _sha256_text(prompt)

    def _cache_key(self, prompt_hash: str) -> str:
        payload = {
            "provider_id": self.provider_id,
            "model_id": self.client.model_name,
            "model_revision": self.model_revision,
            "prompt_template_sha256": self.prompt_template_sha256,
            "request_prompt_sha256": prompt_hash,
            "parameters": self._declared_parameters(),
        }
        if self.proposal_schema_version.endswith("-v1"):
            # Exact backward compatibility with the frozen v1 cache keys.
            payload["schema_version"] = self.proposal_schema_version
        else:
            payload["proposal_schema_version"] = self.proposal_schema_version
        return _sha256_text(_stable_json(payload))

    def _cost(self, response: LLMResponse) -> Optional[float]:
        if (self.input_rate is None or self.output_rate is None
                or response.request_parameters.get("usage_reported") is False):
            return None
        return (
            response.input_tokens * self.input_rate
            + response.output_tokens * self.output_rate
        ) / 1_000_000

    def _batch_from_record(
        self, record: Mapping[str, Any], *, cache_key: str, cache_hit: bool
    ) -> MappingProposalBatch:
        raw_text = str(record.get("raw_text") or "")
        error_code = record.get("provider_error")
        if error_code:
            proposals = ()
            schema_status = "provider_failure"
        else:
            try:
                proposals = parse_mapping_response(
                    raw_text, schema_path=self.schema_path, max_proposals=self.max_proposals
                )
                schema_status = "valid"
            except ProposalValidationError as exc:
                proposals = ()
                schema_status = "invalid"
                error_code = str(exc)
        params = record.get("request_parameters") or {}
        return MappingProposalBatch(
            provider_id=self.provider_id,
            model_id=str(record.get("model_name") or self.client.model_name),
            model_revision=self.model_revision,
            proposal_schema_version=self.proposal_schema_version,
            prompt_template_sha256=self.prompt_template_sha256,
            request_prompt_sha256=str(record["request_prompt_sha256"]),
            raw_response_sha256=_sha256_text(raw_text),
            request_fingerprint_sha256=(
                params.get("request_fingerprint_sha256") or cache_key
            ),
            proposals=proposals,
            schema_status=schema_status,
            error_code=error_code,
            input_tokens=int(record.get("input_tokens") or 0),
            output_tokens=int(record.get("output_tokens") or 0),
            latency_seconds=float(record.get("latency_seconds") or 0.0),
            cost_usd=record.get("cost_usd"),
            cache_key=cache_key,
            cache_hit=cache_hit,
        )

    def propose(self, reference: CanonicalIR, candidate: CanonicalIR) -> MappingProposalBatch:
        prompt, prompt_hash = self._request(reference, candidate)
        cache_key = self._cache_key(prompt_hash)
        cache_path = self.cache_dir / f"{cache_key}.json" if self.cache_dir else None
        if cache_path is not None and cache_path.exists():
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            if record.get("cache_key") != cache_key:
                raise RuntimeError("mapping proposal cache key mismatch")
            return self._batch_from_record(record, cache_key=cache_key, cache_hit=True)

        try:
            response = self.client.call(prompt)
        except Exception as exc:
            record = {
                "schema_version": "equiceval-llm-mapping-cache-v1",
                "cache_key": cache_key,
                "provider_id": self.provider_id,
                "model_name": self.client.model_name,
                "model_revision": self.model_revision,
                "proposal_schema_version": self.proposal_schema_version,
                "request_prompt_sha256": prompt_hash,
                "prompt_template_sha256": self.prompt_template_sha256,
                "raw_text": "",
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_seconds": 0.0,
                "provider": getattr(self.client, "provider", "unknown"),
                "provider_region": getattr(self.client, "region_name", None),
                "stop_reason": None,
                "request_parameters": self._declared_parameters(),
                "cost_usd": None,
                "provider_error": f"{exc.__class__.__name__}:{exc}",
            }
        else:
            record = {
                "schema_version": "equiceval-llm-mapping-cache-v1",
                "cache_key": cache_key,
                "provider_id": self.provider_id,
                "model_name": response.model_name,
                "model_revision": self.model_revision,
                "proposal_schema_version": self.proposal_schema_version,
                "request_prompt_sha256": prompt_hash,
                "prompt_template_sha256": self.prompt_template_sha256,
                "raw_text": response.raw_text,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_seconds": response.latency_s,
                "provider": response.provider,
                "provider_region": response.provider_region,
                "stop_reason": response.stop_reason,
                "request_parameters": response.request_parameters,
                "cost_usd": self._cost(response),
            }
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            temporary.replace(cache_path)
        return self._batch_from_record(record, cache_key=cache_key, cache_hit=False)

    def propose_cached(
        self, reference: CanonicalIR, candidate: CanonicalIR
    ) -> MappingProposalBatch:
        """Load one exact request fingerprint; never call the wrapped model."""
        _, prompt_hash = self._request(reference, candidate)
        cache_key = self._cache_key(prompt_hash)
        if self.cache_dir is None:
            raise RuntimeError("cache_only_provider_has_no_cache_directory")
        cache_path = self.cache_dir / f"{cache_key}.json"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"cascade_cache_miss:{self.provider_id}:{cache_key}"
            )
        record = json.loads(cache_path.read_text(encoding="utf-8"))
        if record.get("cache_key") != cache_key:
            raise RuntimeError("mapping proposal cache key mismatch")
        return self._batch_from_record(record, cache_key=cache_key, cache_hit=True)


def _invert_matrix(matrix: Sequence[Sequence[Fraction]]) -> List[List[Fraction]]:
    size = len(matrix)
    if size == 0 or any(len(row) != size for row in matrix):
        raise ProposalValidationError("mapping_matrix_must_be_square")
    augmented = [list(row) + [Fraction(int(i == j)) for j in range(size)]
                 for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = next((row for row in range(column, size)
                      if augmented[row][column] != 0), None)
        if pivot is None:
            raise ProposalValidationError("mapping_matrix_is_singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    current - factor * base
                    for current, base in zip(augmented[row], augmented[column])
                ]
    return [row[size:] for row in augmented]


def _matrix_rank(matrix: Sequence[Sequence[Fraction]]) -> int:
    """Return the exact rank of a rectangular rational matrix."""
    if not matrix:
        return 0
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ProposalValidationError("mapping_matrix_has_ragged_rows")
    rows = [list(row) for row in matrix]
    pivot_row = 0
    for column in range(width):
        pivot = next(
            (row for row in range(pivot_row, len(rows)) if rows[row][column]),
            None,
        )
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        divisor = rows[pivot_row][column]
        rows[pivot_row] = [value / divisor for value in rows[pivot_row]]
        for row in range(len(rows)):
            if row == pivot_row:
                continue
            factor = rows[row][column]
            if factor:
                rows[row] = [
                    current - factor * base
                    for current, base in zip(rows[row], rows[pivot_row])
                ]
        pivot_row += 1
        if pivot_row == len(rows):
            break
    return pivot_row


def _solve_full_column_rank(
    matrix: Sequence[Sequence[Fraction]], rhs: Sequence[Fraction]
) -> List[Fraction]:
    """Solve an overdetermined exact system whose columns are independent."""
    if len(matrix) != len(rhs) or not matrix:
        raise ProposalValidationError("objective_projection_dimension_mismatch")
    width = len(matrix[0])
    if width == 0 or any(len(row) != width for row in matrix):
        raise ProposalValidationError("objective_projection_dimension_mismatch")
    augmented = [list(row) + [value] for row, value in zip(matrix, rhs)]
    pivot_row = 0
    pivot_rows: Dict[int, int] = {}
    for column in range(width):
        pivot = next(
            (
                row for row in range(pivot_row, len(augmented))
                if augmented[row][column]
            ),
            None,
        )
        if pivot is None:
            raise ProposalValidationError("mapping_matrix_not_full_row_rank")
        augmented[pivot_row], augmented[pivot] = (
            augmented[pivot], augmented[pivot_row]
        )
        divisor = augmented[pivot_row][column]
        augmented[pivot_row] = [value / divisor for value in augmented[pivot_row]]
        for row in range(len(augmented)):
            if row == pivot_row:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    current - factor * base
                    for current, base in zip(augmented[row], augmented[pivot_row])
                ]
        pivot_rows[column] = pivot_row
        pivot_row += 1
    for row in augmented:
        if all(value == 0 for value in row[:width]) and row[width] != 0:
            raise ProposalValidationError("objective_not_constant_on_mapping_fibers")
    return [augmented[pivot_rows[column]][width] for column in range(width)]


def _independent_row_indices(
    matrix: Sequence[Sequence[Fraction]], count: int
) -> List[int]:
    """Indices of ``count`` linearly independent rows of a rational matrix.

    Standard incremental Gaussian elimination; exact arithmetic only.  Used to
    select a square, invertible subsystem when a mapping has more reference
    coordinates than candidate coordinates (an over-determined map whose image
    is nevertheless the whole reference space).
    """
    width = len(matrix[0]) if matrix else 0
    basis: List[Tuple[int, List[Fraction]]] = []
    chosen: List[int] = []
    for index, row in enumerate(matrix):
        work = list(row)
        for pivot, other in basis:
            if work[pivot]:
                factor = work[pivot]
                work = [a - factor * b for a, b in zip(work, other)]
        pivot = next((k for k in range(width) if work[k]), None)
        if pivot is None:
            continue
        divisor = work[pivot]
        work = [value / divisor for value in work]
        basis.append((pivot, work))
        chosen.append(index)
        if len(chosen) == count:
            return chosen
    raise ProposalValidationError("mapping_matrix_rank_below_candidate_dimension")


def _left_null_space(
    matrix: Sequence[Sequence[Fraction]],
) -> List[List[Fraction]]:
    """Exact basis of ``{n : n^T A = 0}`` for a rational matrix ``A``.

    The vectors describe the linear relations every image point ``A y`` must
    satisfy.  When the map is over-determined these relations are the sanity
    condition that the reference model has to imply before a partial inverse
    may be used (rank-nullity, see Golub & Van Loan, *Matrix Computations*,
    4th ed., §5).
    """
    rows = len(matrix)
    columns = len(matrix[0]) if matrix else 0
    # Work on A^T (columns x rows) and compute its null space.
    transposed = [
        [matrix[row][column] for row in range(rows)] for column in range(columns)
    ]
    work = [list(row) for row in transposed]
    pivot_columns: List[int] = []
    pivot_row = 0
    for column in range(rows):
        pivot = next(
            (r for r in range(pivot_row, len(work)) if work[r][column]), None
        )
        if pivot is None:
            continue
        work[pivot_row], work[pivot] = work[pivot], work[pivot_row]
        divisor = work[pivot_row][column]
        work[pivot_row] = [value / divisor for value in work[pivot_row]]
        for r in range(len(work)):
            if r == pivot_row:
                continue
            factor = work[r][column]
            if factor:
                work[r] = [
                    a - factor * b for a, b in zip(work[r], work[pivot_row])
                ]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == len(work):
            break
    free_columns = [c for c in range(rows) if c not in set(pivot_columns)]
    basis: List[List[Fraction]] = []
    for free in free_columns:
        vector = [Fraction(0) for _ in range(rows)]
        vector[free] = Fraction(1)
        for row_index, column in enumerate(pivot_columns):
            vector[column] = -work[row_index][free]
        basis.append(vector)
    return basis


def reference_implies_equations(
    reference: CanonicalIR,
    equations: Sequence[Tuple[Dict[str, Fraction], Fraction]],
    budget: QueryBudget,
    *,
    tolerance: float = 1e-9,
    phase: str = "mapping_image",
) -> Tuple[bool, str]:
    """Check that the reference model implies every affine equation.

    Both signed inequalities require independently checked rational row
    certificates. Floating extrema within a tolerance are not proof. The test
    is sufficient for an integer source too, but is incomplete when an equation
    only follows from integrality. All searches share the per-pair budget.
    """
    from src.equiceval.evidence import find_implication_certificate
    for coefficients, constant in equations:
        for sign in (1, -1):
            target = CanonicalConstraint(
                "mapping_image", {n: sign * value for n, value in coefficients.items()},
                -sign * constant, "<=",
            )
            if find_implication_certificate(reference, target, budget, phase) is None:
                return False, "image_equation_not_exactly_certified"
    return True, ""


def _variable_kind(variable: Any) -> str:
    return {
        "bin": "binary", "int": "integer", "cont": "continuous",
        "real": "continuous",
    }.get(variable.var_type.lower(), variable.var_type.lower())


def _epigraph_expression(
    reference: CanonicalIR, candidate: CanonicalIR, candidate_name: str
) -> Optional[AffineExpression]:
    coefficient = Fraction(str(candidate.objective_coeffs.get(candidate_name, 0)))
    if coefficient == 0 or not reference.objective_coeffs:
        return None
    sign = 1 if candidate.objective_sense == "minimize" else -1
    if sign * coefficient <= 0:
        return None
    rows = [row.flip_to_leq() for row in candidate.constraints
            if row.coeffs.get(candidate_name, 0) != 0]
    expected_sign = -1 if candidate.objective_sense == "minimize" else 1
    envelope = [row for row in rows
                if row.coeffs.get(candidate_name, 0.0) * expected_sign > 0]
    if len(envelope) != 1 or len(rows) != 1:
        return None
    ref_sign = 1 if reference.objective_sense == "minimize" else -1
    cand_sign = 1 if candidate.objective_sense == "minimize" else -1
    denominator = cand_sign * coefficient
    if denominator <= 0:
        return None
    return AffineExpression(
        {
            name: ref_sign * Fraction(str(value)) / denominator
            for name, value in reference.objective_coeffs.items()
            if value != 0
        },
        ref_sign * Fraction(str(reference.objective_constant)) / denominator,
    )


@dataclass(frozen=True)
class CompiledMappingProposal:
    certificate: ProjectionCertificate
    exact_candidate_from_reference: Mapping[str, Mapping[str, Any]]
    proposal: MappingProposal


def compile_mapping_proposal(
    proposal: MappingProposal,
    reference: CanonicalIR,
    candidate: CanonicalIR,
    *,
    tolerance: float = 1e-9,
    implied_equations_check: Optional[
        Callable[[Sequence[Tuple[Dict[str, Fraction], Fraction]]], Tuple[bool, str]]
    ] = None,
) -> CompiledMappingProposal:
    """Compile ``reference=A*candidate+b`` into the engine's inverse map.

    The map is a function *candidate -> reference*, so a square inverse only
    exists when both spaces have the same number of active coordinates.  Three
    shapes are handled:

    * square: invert exactly (the original path);
    * reference has fewer coordinates than the candidate: project the extra
      candidate coordinates out (Fourier--Motzkin, ``aggregate``/``split``);
    * reference has more coordinates than the candidate but the map still has
      full column rank: the image is an affine subspace.  A partial inverse is
      only sound when the reference model implies every linear relation of that
      subspace, so the caller must supply ``implied_equations_check`` and the
      check must pass.  Otherwise the proposal is rejected (fail-closed).
    """
    reference_names = sorted(reference.variables)
    candidate_names = sorted(candidate.variables)
    supplied_refs = set(proposal.reference_from_candidate)
    if supplied_refs != set(reference_names):
        missing = sorted(set(reference_names) - supplied_refs)
        extra = sorted(supplied_refs - set(reference_names))
        raise ProposalValidationError(
            f"reference_variable_coverage_mismatch:missing={missing}:extra={extra}"
        )
    projected = set(proposal.project_out)
    unknown_projected = projected - set(candidate_names)
    if unknown_projected:
        raise ProposalValidationError(
            f"project_out_contains_unknown_variables:{sorted(unknown_projected)}"
        )

    epigraph_candidates: set[str] = set()
    if "epigraph" in proposal.relation_types:
        objective_projected = {
            name for name in projected
            if abs(candidate.objective_coeffs.get(name, 0.0)) > tolerance
        }
        if len(objective_projected) > 1:
            raise ProposalValidationError("multiple_epigraph_candidates_not_supported")
        epigraph_candidates = objective_projected

    active_candidates = sorted(set(candidate_names) - projected)
    used_candidates = set()
    exact_rows: Dict[str, Tuple[Dict[str, Fraction], Fraction]] = {}
    for ref_name in reference_names:
        raw = proposal.reference_from_candidate[ref_name]
        coefficients = {
            name: _rational(value) for name, value in raw["coeffs"].items()
        }
        unknown = set(coefficients) - set(candidate_names)
        if unknown:
            raise ProposalValidationError(
                f"mapping_references_unknown_candidate_variables:{sorted(unknown)}"
            )
        if set(coefficients) & projected:
            raise ProposalValidationError("projected_variable_used_in_reference_expression")
        used_candidates.update(coefficients)
        exact_rows[ref_name] = (coefficients, _rational(raw["constant"]))
    if used_candidates != set(active_candidates):
        missing = sorted(set(active_candidates) - used_candidates)
        raise ProposalValidationError(f"active_candidate_coverage_mismatch:{missing}")
    matrix = [
        [exact_rows[ref_name][0].get(candidate_name, Fraction(0))
         for candidate_name in active_candidates]
        for ref_name in reference_names
    ]
    if len(reference_names) > len(active_candidates):
        # Over-determined map: more reference coordinates than candidate
        # coordinates.  A partial inverse is usable only on the image
        # ``A y + b``, so the reference model must provably lie inside it.
        # Soundness follows from rank-nullity plus the implication check; see
        # docs/projection_techniques_research.md §3.
        if implied_equations_check is None:
            raise ProposalValidationError(
                "overdetermined_mapping_requires_reference_image_check"
            )
        if _matrix_rank(matrix) != len(active_candidates):
            raise ProposalValidationError(
                "mapping_matrix_rank_below_candidate_dimension"
            )
        offsets_all = [exact_rows[name][1] for name in reference_names]
        image_equations: List[Tuple[Dict[str, Fraction], Fraction]] = []
        for vector in _left_null_space(matrix):
            image_equations.append((
                {
                    reference_names[index]: vector[index]
                    for index in range(len(reference_names))
                    if vector[index]
                },
                sum(
                    vector[index] * offsets_all[index]
                    for index in range(len(reference_names))
                ),
            ))
        implied, reason = implied_equations_check(image_equations)
        if not implied:
            raise ProposalValidationError(
                f"reference_does_not_imply_mapping_image:{reason}"
            )
        selected = _independent_row_indices(matrix, len(active_candidates))
        inverse_ref_names = [reference_names[index] for index in selected]
        inverse_offsets = [exact_rows[name][1] for name in inverse_ref_names]
        matrix = [matrix[index] for index in selected]
    else:
        inverse_ref_names = list(reference_names)
        inverse_offsets = [exact_rows[name][1] for name in inverse_ref_names]
    if len(reference_names) < len(active_candidates):
        if "epigraph" in proposal.relation_types:
            raise ProposalValidationError(
                "non_square_epigraph_projection_not_supported"
            )
        all_projected_candidates = active_candidates + sorted(projected)
        non_continuous = [
            name for name in all_projected_candidates
            if _variable_kind(candidate.variables[name]) != "continuous"
        ]
        non_continuous_refs = [
            name for name in reference_names
            if _variable_kind(reference.variables[name]) != "continuous"
        ]
        if non_continuous or non_continuous_refs:
            raise ProposalValidationError(
                "non_square_discrete_projection_unsupported:"
                f"candidate={non_continuous}:reference={non_continuous_refs}"
            )
        if _matrix_rank(matrix) != len(reference_names):
            raise ProposalValidationError("mapping_matrix_not_full_row_rank")
        projected_in_objective = [
            name for name in projected
            if Fraction(str(candidate.objective_coeffs.get(name, 0))) != 0
        ]
        if projected_in_objective:
            raise ProposalValidationError(
                "projected_variable_appears_in_objective:"
                f"{sorted(projected_in_objective)}"
            )
        objective_vector = [
            Fraction(str(candidate.objective_coeffs.get(name, 0)))
            for name in active_candidates
        ]
        transposed = [
            [matrix[row][column] for row in range(len(reference_names))]
            for column in range(len(active_candidates))
        ]
        objective_weights = _solve_full_column_rank(
            transposed, objective_vector
        )
        offsets = [exact_rows[name][1] for name in reference_names]
        objective_constant = (
            Fraction(str(candidate.objective_constant))
            - sum(
                objective_weights[index] * offsets[index]
                for index in range(len(reference_names))
            )
        )
        reference_from_candidate = {
            ref_name: AffineExpression(
                {
                    name: _exact_decimal_float(value)
                    for name, value in exact_rows[ref_name][0].items()
                },
                _exact_decimal_float(exact_rows[ref_name][1]),
            )
            for ref_name in reference_names
        }
        existential = {
            name: "non-bijective affine projection fibre"
            for name in active_candidates
        }
        existential.update({
            name: "LLM-declared candidate auxiliary"
            for name in projected
        })
        relation = (
            "aggregate-projection"
            if "aggregate" in proposal.relation_types
            else "split-projection"
            if "split" in proposal.relation_types
            else "affine-projection"
        )
        certificate = ProjectionCertificate(
            is_verified=True,
            ref_eliminations=reference_from_candidate,
            existential_variables=existential,
            objective_projection=AffineExpression(
                {
                    reference_names[index]: _exact_decimal_float(value)
                    for index, value in enumerate(objective_weights)
                    if value != 0
                },
                _exact_decimal_float(objective_constant),
            ),
            reason="Exact continuous polyhedral projection from LLM proposal",
            detection_method="llm-proposal+fourier-motzkin-projection",
            warnings=[
                "The LLM proposed the affine relation; exact projection and the "
                "two-way verifier remain the semantic evidence."
            ],
            relation_classes={name: relation for name in active_candidates},
            mapping_status="verified",
        )
        return CompiledMappingProposal(certificate, {}, proposal)

    inverse = _invert_matrix(matrix)
    substitutions: Dict[str, AffineExpression] = {}
    exact_substitutions: Dict[str, Dict[str, Any]] = {}
    for cand_index, candidate_name in enumerate(active_candidates):
        coefficients = {
            inverse_ref_names[ref_index]: inverse[cand_index][ref_index]
            for ref_index in range(len(inverse_ref_names))
            if inverse[cand_index][ref_index] != 0
        }
        constant = -sum(
            inverse[cand_index][ref_index] * inverse_offsets[ref_index]
            for ref_index in range(len(inverse_ref_names))
        )
        substitutions[candidate_name] = AffineExpression(
            {name: _exact_decimal_float(value) for name, value in coefficients.items()},
            _exact_decimal_float(constant),
        )
        exact_substitutions[candidate_name] = {
            "coeffs": {name: str(value) for name, value in coefficients.items()},
            "constant": str(constant),
        }

    for candidate_name in sorted(epigraph_candidates):
        expression = _epigraph_expression(reference, candidate, candidate_name)
        if expression is None:
            raise ProposalValidationError("declared_epigraph_is_not_supported_affine_case")
        substitutions[candidate_name] = expression
        exact_substitutions[candidate_name] = {
            "coeffs": {
                name: str(Fraction(str(value)))
                for name, value in expression.coeffs.items()
            },
            "constant": str(Fraction(str(expression.constant))),
        }

    # The image check above established the equations for the reference
    # coordinates omitted by the partial inverse. Use the forward map itself
    # when restoring these coordinates in the projected candidate.
    reference_eliminations = {}
    for name in sorted(set(reference_names) - set(inverse_ref_names)):
        coefficients, constant = exact_rows[name]
        kind = _variable_kind(reference.variables[name])
        if kind == "binary":
            if len(coefficients) != 1:
                raise ProposalValidationError("binary_reference_elimination_not_supported")
            source, scale = next(iter(coefficients.items()))
            if (_variable_kind(candidate.variables[source]) != "binary"
                    or (scale, constant) not in {(1, 0), (-1, 1)}):
                raise ProposalValidationError("binary_reference_elimination_not_supported")
        elif kind == "integer" and (
            constant.denominator != 1 or any(
                _variable_kind(candidate.variables[source]) not in {"binary", "integer"}
                or scale.denominator != 1 for source, scale in coefficients.items()
            )
        ):
            raise ProposalValidationError("integer_reference_elimination_not_supported")
        reference_eliminations[name] = AffineExpression(
            {source: _exact_decimal_float(scale) for source, scale in coefficients.items()},
            _exact_decimal_float(constant),
        )

    certificate = build_projection_certificate(
        reference,
        candidate,
        substitutions,
        tolerance=tolerance,
        allow_relational=True,
        strict_provided=True,
        overlap_candidates=epigraph_candidates,
        allow_verified_dense_affine=True,
        verified_ref_eliminations=reference_eliminations,
    )
    if certificate.is_verified:
        certificate.detection_method = "llm-proposal+" + certificate.detection_method
        for candidate_name in epigraph_candidates:
            certificate.relation_classes[candidate_name] = "epigraph"
    return CompiledMappingProposal(certificate, exact_substitutions, proposal)


@dataclass
class LLMMappingVerificationResult:
    certificate: Optional[ProjectionCertificate]
    status: str
    reason: str
    right: Optional[CounterexampleWitness]
    left: Optional[CounterexampleWitness]
    trace: List[Dict[str, Any]]
    provider_attempts: List[Dict[str, Any]]
    selected_provenance: Optional[Dict[str, Any]] = None
    exact_candidate_from_reference: Optional[Mapping[str, Mapping[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        returned = sum(int(item.get("proposal_count") or 0) for item in self.provider_attempts)
        compiled = sum(
            item.get("status") in {
                "compiled", "certified", "within_tolerance", "disproved", "unresolved"
            }
            for item in self.trace
        )
        verified = sum(item.get("status") in {"certified", "within_tolerance"}
                       for item in self.trace)
        input_tokens = sum(int(item.get("input_tokens") or 0) for item in self.provider_attempts)
        output_tokens = sum(int(item.get("output_tokens") or 0) for item in self.provider_attempts)
        latency = sum(float(item.get("latency_seconds") or 0.0)
                      for item in self.provider_attempts)
        known_costs = [item.get("cost_usd") for item in self.provider_attempts
                       if item.get("cost_usd") is not None]
        return {
            "status": self.status,
            "reason": self.reason,
            "provider_attempts": list(self.provider_attempts),
            "proposals_returned": returned,
            "proposals_compiled": compiled,
            "proposal_validity_rate": (compiled / returned) if returned else None,
            "verified_rescues": verified,
            "verified_rescue_rate": (verified / returned) if returned else None,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": latency,
            "cost_usd": sum(known_costs) if known_costs else None,
            "selected_provenance": self.selected_provenance,
            "trace": list(self.trace),
        }


def _combined(right: CounterexampleWitness, left: CounterexampleWitness) -> str:
    if "disproved" in (right.status, left.status):
        return "disproved"
    if right.status == left.status == "certified":
        return "certified"
    if all(item.status in ("certified", "within_tolerance") for item in (right, left)):
        return "within_tolerance"
    return "unresolved"


def verify_llm_mapping_proposals(
    providers: Sequence[MappingProposalProvider],
    reference: CanonicalIR,
    candidate: CanonicalIR,
    directed: DirectedDiscrepancyEvaluator,
    budget: QueryBudget,
    *,
    safety_box_bound: Optional[float] = None,
    tolerance: float = 1e-5,
    contract_check: Optional[Callable[[CanonicalIR], Tuple[bool, str]]] = None,
) -> LLMMappingVerificationResult:
    """Try provider proposals; never convert their failure into ``disproved``."""
    trace: List[Dict[str, Any]] = []
    provider_attempts: List[Dict[str, Any]] = []
    for provider in providers:
        try:
            batch = provider.propose(reference, candidate)
        except Exception as exc:  # Provider failures are typed abstentions, not verdicts.
            provider_attempts.append({
                "provider_id": getattr(provider, "provider_id", "unknown"),
                "schema_status": "provider_failure",
                "error_code": f"{exc.__class__.__name__}:{exc}",
                "proposal_count": 0,
            })
            continue
        provider_attempts.append(batch.to_dict())
        if batch.schema_status != "valid":
            continue
        for proposal in batch.proposals:
            entry = {
                "provider_id": batch.provider_id,
                "model_id": batch.model_id,
                "rank": proposal.rank,
                "relation_types": list(proposal.relation_types),
            }
            try:
                compiled = compile_mapping_proposal(
                    proposal,
                    reference,
                    candidate,
                    tolerance=max(1e-9, tolerance * 1e-3),
                    implied_equations_check=(
                        lambda equations: reference_implies_equations(
                            reference, equations, budget, tolerance=tolerance
                        )
                    ),
                )
            except ProposalValidationError as exc:
                entry.update(status="invalid", reason=str(exc))
                trace.append(entry)
                continue
            certificate = compiled.certificate
            if not certificate.is_verified:
                entry.update(status="invalid", reason=certificate.reason)
                trace.append(entry)
                continue
            entry.update(status="compiled", reason="projection_certificate_built")
            try:
                projected = certificate.project_ir(candidate, reference)
            except ValueError as exc:
                entry.update(status="invalid", reason=str(exc))
                trace.append(entry)
                continue
            from src.equiceval.mapping_image import find_candidate_image_certificate
            if find_candidate_image_certificate(reference, candidate, certificate, budget) is None:
                entry.update(status="unresolved", reason="candidate_image_coverage_not_certified")
                trace.append(entry)
                continue
            right = directed.evaluate_delta_right(
                reference, projected, safety_box_bound, budget
            )
            left = directed.evaluate_delta_left(
                reference, projected, safety_box_bound, budget
            )
            status = _combined(right, left)
            reason = "two-way-verifier-" + status
            if status in {"certified", "within_tolerance"} and contract_check:
                contract_ok, contract_reason = contract_check(projected)
                if contract_ok is not True:
                    status = "disproved" if contract_ok is False else "unresolved"
                    reason = contract_reason
            entry.update(status=status, reason=reason)
            trace.append(entry)
            if status in {"certified", "within_tolerance"}:
                certificate.mapping_status = (
                    "certified-by-two-way-verifier"
                    if status == "certified"
                    else "numerically-accepted-by-two-way-verifier"
                )
                provenance = {
                    **batch.to_dict(),
                    "proposal_rank": proposal.rank,
                    "relation_types": list(proposal.relation_types),
                    "reference_from_candidate": proposal.to_dict()[
                        "reference_from_candidate"
                    ],
                    "project_out": list(proposal.project_out),
                    "evidence_role": "proposal_only_not_semantic_evidence",
                }
                return LLMMappingVerificationResult(
                    certificate,
                    status,
                    "llm-proposal-formally-verified",
                    right,
                    left,
                    trace,
                    provider_attempts,
                    provenance,
                    compiled.exact_candidate_from_reference,
                )
    return LLMMappingVerificationResult(
        None,
        "unresolved",
        "llm-proposals-not-certified",
        None,
        None,
        trace,
        provider_attempts,
    )
