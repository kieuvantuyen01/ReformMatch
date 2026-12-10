"""Track A semantics-preserving rewrites (equiceval_v3.tex §8.1).

Track A certifies *equivalent* representations of a base instance so every
checker's false-positive rate can be measured.  The target document lists the
rewrites that must be covered:

    đổi tên biến, hoán vị chỉ số, nhân ràng buộc với số dương,
    đổi cận thành ràng buộc tường minh, thêm ràng buộc dư, gộp/tách
    khi có chứng minh bảo toàn.

Design rules
------------
* Coefficients are produced with :class:`decimal.Decimal` so scaling a decimal
  input never introduces binary floating-point drift.  The target document
  forbids creating labels from float transforms and assuming equivalence.
* Variants are deterministic for a given base instance and RNG seed.
* Every rewrite keeps the variable *names* (except the two bijection rewrites),
  so the independent oracle's same-name containment path can certify it.
  ``variable_renaming`` uses a separator/case change that preserves the
  case/separator-insensitive canonical key, so it stays certifiable at any
  size.  ``index_permutation`` performs a genuine variable bijection and is only
  emitted for instances small enough for the oracle's bounded bijection search;
  it is skipped (not forced to an unknown label) for the two 15-variable
  families.
* A rewrite that cannot be applied safely is skipped, never approximated.

The helper :func:`canonical_serialization_sha256` hashes the serialized
representation only.  It is a dedup/reporting hash, **not** a canonical
semantic hash and never evidence of equivalence.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR, CanonicalVariable
from src.benchmark.verified_evaluation import ir_to_dict

# Rewrites explicitly required by the target document, plus the positive-affine
# objective rewrite the contract already accepts.
TRANSFORM_KINDS: Tuple[str, ...] = (
    "variable_renaming",
    "index_permutation",
    "positive_row_scaling",
    "bounds_to_explicit_constraints",
    "redundant_implied_constraint",
    "aggregate_decompose",
    "positive_affine_objective",
)

_INTEGER_TYPES = ("binary", "bin", "integer", "int")
_CONTINUOUS_SCALE_FACTORS = (2, 3, 5, 7)
_AFFINE_FACTORS = (2, 3, 5)
_IMPLIED_WEIGHTS = (Decimal("0.5"), Decimal("1"), Decimal("1.5"), Decimal("2"))
_MAX_BIJECTION_VARIABLES = 8


def _dec(value: float) -> Decimal:
    return Decimal(str(value))


def _dec_mul(value: float, factor) -> float:
    return float(_dec(value) * Decimal(str(factor)))


def _clone(
    ir: CanonicalIR,
    name: str,
    variables: Optional[Dict[str, CanonicalVariable]] = None,
    constraints: Optional[List[CanonicalConstraint]] = None,
    objective_coeffs: Optional[Dict[str, float]] = None,
    objective_constant: Optional[float] = None,
    metadata: Optional[Dict] = None,
) -> CanonicalIR:
    return CanonicalIR(
        problem_name=name,
        variables=variables if variables is not None else dict(ir.variables),
        constraints=constraints if constraints is not None else list(ir.constraints),
        objective_sense=ir.objective_sense,
        objective_coeffs=(
            objective_coeffs if objective_coeffs is not None else dict(ir.objective_coeffs)
        ),
        objective_constant=(
            objective_constant if objective_constant is not None else ir.objective_constant
        ),
        metadata=metadata if metadata is not None else dict(ir.metadata),
    )


def _tag(ir: CanonicalIR, kind: str, **params) -> CanonicalIR:
    metadata = dict(ir.metadata)
    metadata["representation_change"] = {"kind": kind, **params}
    return _clone(ir, ir.problem_name, metadata=metadata)


def canonical_serialization_sha256(ir: CanonicalIR) -> str:
    """Deterministic hash of the serialized representation (dedup/reporting only).

    This is intentionally *not* a canonical semantic hash: two mathematically
    equivalent but differently serialized models must hash differently so both
    survive deduplication.  It carries no equivalence evidence.
    """
    payload = json.dumps(
        ir_to_dict(ir), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


# ── 1. variable renaming (canonical-key preserving) ─────────────────────────

def _canonical_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _cosmetic_name(name: str) -> str:
    """Change the identifier string while preserving its canonical key."""
    tokens = re.findall(r"[A-Za-z]+|\d+", name)
    return "_".join(token.upper() for token in tokens) if tokens else name.upper()


def _variable_renaming(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    mapping = {name: _cosmetic_name(name) for name in ir.variables}
    if any(mapping[name] == name for name in mapping):
        return None
    if len(set(mapping.values())) != len(mapping):
        return None
    if any(_canonical_key(new) != _canonical_key(old) for old, new in mapping.items()):
        return None
    new_vars = {
        mapping[name]: _replace_name(var, mapping[name])
        for name, var in ir.variables.items()
    }
    new_constraints = [
        CanonicalConstraint(
            name=c.name,
            coeffs={mapping[v]: a for v, a in c.coeffs.items()},
            constant=c.constant,
            sense=c.sense,
            scale_factor=c.scale_factor,
        )
        for c in ir.constraints
    ]
    new_obj = {mapping[v]: a for v, a in ir.objective_coeffs.items()}
    candidate = _clone(
        ir, f"{ir.problem_name}_renamed",
        variables=new_vars, constraints=new_constraints, objective_coeffs=new_obj,
    )
    return _tag(candidate, "variable_renaming", mapping=mapping)


# ── 2. index permutation (genuine bijection, bounded size) ──────────────────

def _index_permutation(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    names = sorted(ir.variables)
    if len(names) > _MAX_BIJECTION_VARIABLES:
        return None
    if len(names) < 2:
        return None
    fresh = [f"u{i}" for i in range(len(names))]
    shuffled = list(fresh)
    for _ in range(100):
        rng.shuffle(shuffled)
        if shuffled != fresh:
            break
    else:
        return None
    mapping = dict(zip(names, shuffled))
    new_vars = {
        mapping[name]: _replace_name(var, mapping[name])
        for name, var in ir.variables.items()
    }
    new_constraints = [
        CanonicalConstraint(
            name=c.name,
            coeffs={mapping[v]: a for v, a in c.coeffs.items()},
            constant=c.constant,
            sense=c.sense,
            scale_factor=c.scale_factor,
        )
        for c in ir.constraints
    ]
    new_obj = {mapping[v]: a for v, a in ir.objective_coeffs.items()}
    candidate = _clone(
        ir, f"{ir.problem_name}_index_permuted",
        variables=new_vars, constraints=new_constraints, objective_coeffs=new_obj,
    )
    return _tag(candidate, "index_permutation", mapping=mapping)


def _replace_name(var: CanonicalVariable, name: str) -> CanonicalVariable:
    return CanonicalVariable(
        name=name,
        var_type=var.var_type,
        lower_bound=var.lower_bound,
        upper_bound=var.upper_bound,
        provenance=var.provenance,
        semantic_role=var.semantic_role,
        requirement_id=var.requirement_id,
        unit=var.unit,
        is_auxiliary=var.is_auxiliary,
        index_sets=list(var.index_sets),
    )


# ── 3. positive row scaling (exact decimal) ─────────────────────────────────

def _positive_row_scaling(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    if not ir.constraints:
        return None
    constraints = []
    factors: Dict[str, int] = {}
    for constraint in ir.constraints:
        factor = rng.choice(_CONTINUOUS_SCALE_FACTORS)
        factors[constraint.name] = factor
        constraints.append(CanonicalConstraint(
            name=f"{constraint.name}_times_{factor}",
            coeffs={name: _dec_mul(value, factor) for name, value in constraint.coeffs.items()},
            constant=_dec_mul(constraint.constant, factor),
            sense=constraint.sense,
            scale_factor=constraint.scale_factor,
        ))
    candidate = _clone(ir, f"{ir.problem_name}_row_scaled", constraints=constraints)
    return _tag(candidate, "positive_row_scaling", factors=factors)


# ── 4. bounds to explicit constraints ───────────────────────────────────────

def _bounds_to_explicit_constraints(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    new_vars: Dict[str, CanonicalVariable] = {}
    extra: List[CanonicalConstraint] = []
    moved = 0
    for name, var in ir.variables.items():
        if var.var_type.lower() in ("binary", "bin"):
            new_vars[name] = _replace_name(var, name)
            continue
        lower, upper = var.lower_bound, var.upper_bound
        moved_var = _replace_name(var, name)
        if lower != float("-inf"):
            extra.append(CanonicalConstraint(
                name=f"bound_lb_{name}", coeffs={name: -1.0}, constant=float(lower), sense="<=",
            ))
            moved_var.lower_bound = float("-inf")
            moved += 1
        if upper != float("inf"):
            extra.append(CanonicalConstraint(
                name=f"bound_ub_{name}", coeffs={name: 1.0}, constant=-float(upper), sense="<=",
            ))
            moved_var.upper_bound = float("inf")
            moved += 1
        new_vars[name] = moved_var
    if moved == 0:
        return None
    candidate = _clone(
        ir, f"{ir.problem_name}_explicit_bounds",
        variables=new_vars, constraints=list(ir.constraints) + extra,
    )
    return _tag(candidate, "bounds_to_explicit_constraints", moved_bounds=moved)


# ── 5. redundant implied constraint ─────────────────────────────────────────

def _redundant_implied_constraint(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    continuous = {
        name for name, var in ir.variables.items()
        if var.var_type.lower() not in _INTEGER_TYPES
    }
    eligible = [
        c for c in ir.constraints
        if c.sense == "<=" and c.coeffs and set(c.coeffs).issubset(continuous)
    ]
    if len(eligible) < 2:
        return None
    c1, c2 = rng.sample(eligible, 2)
    k1 = rng.choice(_IMPLIED_WEIGHTS)
    k2 = rng.choice(_IMPLIED_WEIGHTS)
    coeffs: Dict[str, float] = {}
    for var, coeff in c1.coeffs.items():
        coeffs[var] = coeffs.get(var, 0.0) + float(_dec(coeff) * k1)
    for var, coeff in c2.coeffs.items():
        coeffs[var] = coeffs.get(var, 0.0) + float(_dec(coeff) * k2)
    constant = float(_dec(c1.constant) * k1 + _dec(c2.constant) * k2)
    implied = CanonicalConstraint(
        name=f"implied_{c1.name}_{c2.name}",
        coeffs={v: a for v, a in coeffs.items() if a != 0},
        constant=constant,
        sense="<=",
    )
    existing = {(tuple(sorted(c.coeffs.items())), c.constant, c.sense) for c in ir.constraints}
    if (tuple(sorted(implied.coeffs.items())), implied.constant, implied.sense) in existing:
        return None
    candidate = _clone(
        ir, f"{ir.problem_name}_implied",
        constraints=list(ir.constraints) + [implied],
    )
    return _tag(candidate, "redundant_implied_constraint",
                sources=[c1.name, c2.name], weights=[float(k1), float(k2)])


# ── 6. aggregate / decompose ────────────────────────────────────────────────

def _aggregate_decompose(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    for index, constraint in enumerate(ir.constraints):
        if constraint.sense != "==":
            continue
        pos = CanonicalConstraint(
            name=f"{constraint.name}_leq", coeffs=dict(constraint.coeffs),
            constant=constraint.constant, sense="<=",
        )
        neg = CanonicalConstraint(
            name=f"{constraint.name}_geq",
            coeffs={v: -a for v, a in constraint.coeffs.items()},
            constant=-constraint.constant, sense="<=",
        )
        constraints = [c for i, c in enumerate(ir.constraints) if i != index]
        constraints.extend([pos, neg])
        candidate = _clone(ir, f"{ir.problem_name}_decomposed", constraints=constraints)
        return _tag(candidate, "aggregate_decompose", mode="decompose_equality",
                    source=constraint.name)

    # Merge only rows with an *identical* coefficient vector: the tighter row
    # (smaller constant in canonical a·x + c <= 0 form) implies the looser one.
    # Comparing key sets is not enough — opposite-sign rows such as
    # ``nutrient1_min`` and ``nutrient1_max`` share keys but constrain opposite
    # directions, so dropping one would change the feasible set.
    le = [c for c in ir.constraints if c.sense == "<=" and c.coeffs]
    for i in range(len(le)):
        for j in range(i + 1, len(le)):
            if le[i].coeffs != le[j].coeffs:
                continue
            if le[i].constant == le[j].constant:
                continue
            if le[i].constant <= le[j].constant:
                keep, drop = le[i], le[j]
            else:
                keep, drop = le[j], le[i]
            constraints = [c for c in ir.constraints if c.name != drop.name]
            candidate = _clone(ir, f"{ir.problem_name}_aggregated", constraints=constraints)
            return _tag(candidate, "aggregate_decompose", mode="merge_redundant",
                        kept=keep.name, dropped=drop.name)
    return None


# ── 7. positive affine objective ────────────────────────────────────────────

def _positive_affine_objective(ir: CanonicalIR, rng: random.Random) -> Optional[CanonicalIR]:
    factor = rng.choice(_AFFINE_FACTORS)
    shift = rng.randint(-20, 20)
    objective_coeffs = {
        name: _dec_mul(value, factor) for name, value in ir.objective_coeffs.items()
    }
    objective_constant = _dec_mul(ir.objective_constant, factor) + shift
    candidate = _clone(
        ir, f"{ir.problem_name}_affine_objective",
        objective_coeffs=objective_coeffs, objective_constant=objective_constant,
    )
    return _tag(candidate, "positive_affine_objective", factor=factor, shift=shift)


# ── entry point ─────────────────────────────────────────────────────────────

_BUILDERS = (
    ("variable_renaming", _variable_renaming),
    ("index_permutation", _index_permutation),
    ("positive_row_scaling", _positive_row_scaling),
    ("bounds_to_explicit_constraints", _bounds_to_explicit_constraints),
    ("redundant_implied_constraint", _redundant_implied_constraint),
    ("aggregate_decompose", _aggregate_decompose),
    ("positive_affine_objective", _positive_affine_objective),
)


def equivalent_variants(
    reference: CanonicalIR, rng: random.Random,
) -> List[Tuple[str, CanonicalIR]]:
    """Return the semantics-preserving variants of ``reference``.

    ``None``-returning builders (not applicable) are skipped.  Candidates whose
    serialized representation equals the reference or another variant are
    removed so the base-instance dedup contract holds.
    """
    reference_hash = canonical_serialization_sha256(reference)
    seen = {reference_hash}
    variants: List[Tuple[str, CanonicalIR]] = []
    for kind, builder in _BUILDERS:
        candidate = builder(reference, rng)
        if candidate is None:
            continue
        candidate_hash = canonical_serialization_sha256(candidate)
        if candidate_hash in seen:
            continue
        seen.add(candidate_hash)
        variants.append((kind, candidate))
    return variants


def reference_variants(
    reference: CanonicalIR, rng: random.Random,
) -> List[Tuple[str, CanonicalIR]]:
    """The two variants of the original (v1) artifact: row scaling + affine objective.

    Kept separate so ``generate_multi_instance_benchmark --profile v1`` can
    reproduce the artifact named by the target document (two correct variants per
    base) while ``equivalent_variants`` serves the optional extended profile.
    """
    candidates = [
        ("positive_row_scaling", _positive_row_scaling(reference, rng)),
        ("positive_affine_objective", _positive_affine_objective(reference, rng)),
    ]
    return [(kind, candidate) for kind, candidate in candidates if candidate is not None]
