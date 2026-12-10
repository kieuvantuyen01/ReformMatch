"""Independent equivalence labels beyond the integer-identity oracle.

``verified_evaluation.enumerate_oracle`` only handles integer variables with
identical names. Many benchmark pairs are continuous (Diet) or rename variables,
so they were left unlabelled. This module adds two independent checks:

1. **Exact bijection match** for pure variable renaming (any variable type):
   tries every reference/candidate name bijection and compares bounds,
   constraints (up to positive scaling) and the objective exactly.
2. **LP containment** for continuous/mixed pairs with identical names: proves
   ``P_ref ⊆ P_cand`` and ``P_cand ⊆ P_ref`` by maximizing each row of one model
   over the other (scipy/HiGHS). Equivalent labels are sound because both
   polyhedra are contained in each other.

Not-equivalent labels always carry a witness that is re-verified with exact
rational arithmetic (and integrality), so a numerical solver verdict alone never
becomes a label. These checks do not use any EquiCEval mapping, normalization or
verifier helper.
"""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from itertools import permutations, product
from math import ceil, floor, isfinite, prod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog

from src.benchmark.verified_evaluation import enumerate_oracle
from src.equiceval.contracts import ARGMIN, FEASIBLE_SET, OBJECTIVE_AFFINE, OBJECTIVE_VALUE

DEFAULT_RELATIVE_TOLERANCE = 1e-7
_EXACT_SLACK = Fraction(1, 10 ** 9)
MILP_MAX_ASSIGNMENTS = 4096
_INTEGER_TYPES = ("integer", "int", "binary", "bin")


def _frac(x) -> Fraction:
    return Fraction(str(x))


# ── exact canonical rows ────────────────────────────────────────────────────

def _leq_rows(ir) -> List[Tuple[Dict[str, Fraction], Fraction]]:
    """Every constraint normalized to ``a·x + b <= 0``; equalities become two rows."""
    rows: List[Tuple[Dict[str, Fraction], Fraction]] = []
    for c in ir.constraints:
        coeffs = {v: _frac(a) for v, a in c.coeffs.items()}
        b = _frac(c.constant)
        sense = c.sense
        if sense == "<=":
            rows.append((coeffs, b))
        elif sense == ">=":
            rows.append(({v: -a for v, a in coeffs.items()}, -b))
        elif sense == "==":
            rows.append((coeffs, b))
            rows.append(({v: -a for v, a in coeffs.items()}, -b))
        else:
            raise ValueError(f"Unsupported constraint sense: {sense}")
    return rows


def _row_key(coeffs: Dict[str, Fraction], b: Fraction):
    scale = sum(abs(a) for a in coeffs.values()) + abs(b)
    if scale == 0:
        return ("trivial",)
    return tuple(sorted((v, a / scale) for v, a in coeffs.items())) + (b / scale,)


def _bound_key(value: float):
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return _frac(value)


def _var_key(var):
    return (var.var_type.lower(), _bound_key(var.lower_bound), _bound_key(var.upper_bound))


def _signed_objective(ir):
    sign = 1 if ir.objective_sense == "minimize" else -1
    coeffs = {v: sign * _frac(a) for v, a in ir.objective_coeffs.items()}
    return coeffs, sign * _frac(ir.objective_constant)


def _proportional(a: Dict[str, Fraction], b: Dict[str, Fraction]) -> bool:
    """True when ``a`` and ``b`` are positive multiples (same argmin direction)."""
    ratio = None
    for v in set(a) | set(b):
        x, y = a.get(v, Fraction(0)), b.get(v, Fraction(0))
        if x == 0 and y == 0:
            continue
        if x == 0 or y == 0:
            return False
        current = x / y
        if current <= 0:
            return False
        if ratio is None:
            ratio = current
        elif current != ratio:
            return False
    return True


def _positive_affine_details(a: Dict[str, Fraction], a_const: Fraction,
                             b: Dict[str, Fraction], b_const: Fraction):
    """Exact check for ``a_objective = scale*b_objective + shift``."""
    active_a = {name: value for name, value in a.items() if value != 0}
    active_b = {name: value for name, value in b.items() if value != 0}
    if set(active_a) != set(active_b):
        return None
    if not active_a:
        scale = Fraction(1)
    else:
        first = next(iter(sorted(active_a)))
        scale = active_a[first] / active_b[first]
        if scale <= 0 or any(active_a[name] != scale * active_b[name]
                             for name in active_a):
            return None
    return {"a": float(scale), "b": float(a_const - scale * b_const),
            "equation": "reference = a * candidate + b"}


# ── 0. canonical name alignment (comparison-only, no EquiCEval mapping) ──────

def _canonical_key(name: str) -> str:
    """Case- and separator-insensitive key: ``x_1_2`` and ``x12`` both give ``x12``."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _canonical_name_map(reference, candidate):
    """Map candidate variable names onto reference names by canonical form.

    Returns a dict ``candidate_name -> reference_name`` only when the mapping is a
    complete bijection that preserves variable type. This mirrors the comparison-side
    renaming used by the baselines but never touches the EquiCEval mapping/normalization
    modules; it is a lexical key, not a proof of semantics. Bounds are intentionally
    *not* compared here: an LLM may state ``e_1`` as unbounded while the reference
    records the redundant explicit bound ``ub=20``; the containment oracle decides
    semantic equivalence, including whether that bound is redundant.
    """
    ref_by_key = {}
    for name in reference.variables:
        key = _canonical_key(name)
        if key in ref_by_key:
            return None
        ref_by_key[key] = name

    mapping = {}
    used = set()
    for cname, cvar in candidate.variables.items():
        rname = ref_by_key.get(_canonical_key(cname))
        if rname is None or rname in used:
            return None
        rvar = reference.variables[rname]
        if cvar.var_type.lower() != rvar.var_type.lower():
            return None
        mapping[cname] = rname
        used.add(rname)
    if len(mapping) != len(reference.variables):
        return None
    return mapping


def _aligned_pair(reference, candidate):
    """Return ``(reference, candidate)`` with candidate variables renamed to reference names.

    Only renames when the canonical bijection is complete and type/bound preserving;
    otherwise returns the original candidate (so downstream steps keep their old
    ``None`` behaviour).
    """
    mapping = _canonical_name_map(reference, candidate)
    if not mapping:
        return reference, candidate
    renamed_vars = {}
    for cname, cvar in candidate.variables.items():
        rname = mapping[cname]
        renamed_vars[rname] = replace(cvar, name=rname)
    renamed_constraints = [
        replace(c, coeffs={mapping.get(v, v): a for v, a in c.coeffs.items()})
        for c in candidate.constraints
    ]
    renamed_obj = {mapping.get(v, v): a for v, a in candidate.objective_coeffs.items()}
    aligned = replace(
        candidate,
        variables=renamed_vars,
        constraints=renamed_constraints,
        objective_coeffs=renamed_obj,
    )
    return reference, aligned


# ── 1. exact renaming bijection ─────────────────────────────────────────────

def _renaming_label(reference, candidate, contract):
    rnames = sorted(reference.variables)
    cnames = sorted(candidate.variables)
    if len(rnames) != len(cnames):
        return None
    if set(rnames) == set(cnames):
        # Same names: only the identity mapping can be a rename; this still
        # catches pure positive row scaling without any factorial search.
        candidates = [tuple(rnames)]
    else:
        # A full bijection search is exponential; keep it bounded.
        if len(cnames) > 8:
            return None
        candidates = permutations(cnames)
    ref_rows = sorted(_row_key(c, b) for c, b in _leq_rows(reference))
    ref_obj, ref_const = _signed_objective(reference)
    for perm in candidates:
        pi = dict(zip(perm, rnames))  # candidate variable -> reference variable
        if any(_var_key(candidate.variables[c]) != _var_key(reference.variables[r])
               for c, r in pi.items()):
            continue
        cand_rows = sorted(
            _row_key({pi[v]: a for v, a in c.items()}, b) for c, b in _leq_rows(candidate))
        if cand_rows != ref_rows:
            continue
        if contract == OBJECTIVE_VALUE:
            cand_obj, cand_const = _signed_objective(candidate)
            if cand_const != ref_const:
                continue
            remapped = {pi.get(v, v): a for v, a in cand_obj.items()}
            if remapped != ref_obj:
                continue
        elif contract in (OBJECTIVE_AFFINE, ARGMIN):
            cand_obj, _ = _signed_objective(candidate)
            remapped = {pi.get(v, v): a for v, a in cand_obj.items()}
            if not _proportional(ref_obj, remapped):
                continue
        is_identity = all(pi[c] == c for c in pi)
        method = ("independent_scaled_row_match" if is_identity
                  else "independent_renaming_bijection")
        return True, {"method": method, "mapping": pi, "contract": contract}
    return None


# ── 2. LP containment (identical names) ─────────────────────────────────────

def _bounds(ir, names):
    out = []
    for v in names:
        var = ir.variables[v]
        lo, hi = var.lower_bound, var.upper_bound
        if var.var_type.lower() in ("binary", "bin"):
            lo, hi = 0.0, 1.0
        out.append((None if not isfinite(lo) else float(lo),
                    None if not isfinite(hi) else float(hi)))
    return out


def _build_lp(ir, names):
    A, b = [], []
    for coeffs, k in _leq_rows(ir):
        row = [float(coeffs.get(v, 0)) for v in names]
        if all(x == 0.0 for x in row):
            if k > 0:  # 0 <= -k is impossible
                A.append([0.0] * len(names))
                b.append(-1.0)
            continue
        A.append(row)
        b.append(float(-k))
    matrix = np.array(A, dtype=float).reshape(-1, len(names)) if A else np.zeros((0, len(names)))
    return matrix, np.array(b, dtype=float), _bounds(ir, names)


def _bound_exact_rows(ir, names):
    rows = []
    for v in names:
        var = ir.variables[v]
        lo, hi = var.lower_bound, var.upper_bound
        if var.var_type.lower() in ("binary", "bin"):
            lo, hi = 0.0, 1.0
        if isfinite(lo):
            rows.append(({v: _frac(-1)}, _frac(lo)))
        if isfinite(hi):
            rows.append(({v: _frac(1)}, -_frac(hi)))
    return rows


def _normalized_rows(ir, names):
    rows = list(_leq_rows(ir)) + _bound_exact_rows(ir, names)
    out = []
    for coeffs, k in rows:
        scale = sum(abs(a) for a in coeffs.values()) + abs(k)
        if scale == 0:
            continue
        out.append((np.array([float(coeffs.get(v, 0) / scale) for v in names]),
                    float(k / scale)))
    return out


def _max_row(source, a, b):
    matrix, rhs, bounds = source
    res = linprog(c=[-x for x in a], A_ub=matrix if len(matrix) else None,
                  b_ub=rhs if len(rhs) else None, bounds=bounds, method="highs")
    # scipy ``linprog`` status: 0 optimal, 1 iteration limit, 2 infeasible,
    # 3 unbounded, 4 numerical. The old code mapped 2 -> "unbounded", conflating
    # infeasible with unbounded; keep the two apart so callers can decide.
    if res.status == 3:
        return "unbounded", None, None
    if res.status == 2:
        return "infeasible", None, None
    if res.status != 0 or res.x is None:
        return "unknown", None, None
    return "ok", float(np.dot(a, res.x) + b), res.x


def _exact_feasible(ir, point, names, tolerance=_EXACT_SLACK) -> bool:
    p = {}
    for v in names:
        x = point[v]
        if not isfinite(x):
            return False
        p[v] = _frac(x)
    for v in names:
        var = ir.variables[v]
        lo, hi = var.lower_bound, var.upper_bound
        if var.var_type.lower() in ("binary", "bin"):
            lo, hi = 0.0, 1.0
        if var.var_type.lower() in ("integer", "int", "binary", "bin") and p[v].denominator != 1:
            return False
        if isfinite(lo) and p[v] < _frac(lo):
            return False
        if isfinite(hi) and p[v] > _frac(hi):
            return False
    for coeffs, b in _leq_rows(ir):
        value = sum(a * p[v] for v, a in coeffs.items()) + b
        if value <= 0:
            continue
        scale = sum(abs(a) for a in coeffs.values()) + abs(b)
        if value <= tolerance * max(scale, Fraction(1)):
            continue
        return False
    return True


def _exact_violates(ir, point, names, tolerance=_EXACT_SLACK) -> bool:
    p = {v: _frac(point[v]) for v in names}
    for coeffs, b in list(_leq_rows(ir)) + _bound_exact_rows(ir, names):
        value = sum(a * p[v] for v, a in coeffs.items()) + b
        scale = sum(abs(a) for a in coeffs.values()) + abs(b)
        if value > tolerance * max(scale, Fraction(1)):
            return True
    return False


def replay_feasible_set_counterexample(reference, candidate, point):
    """Independently verify a proposed point as a feasible-set counterexample.

    The proposal may come from a generator or another system, but no label is
    trusted.  A false label is returned only when exact rational replay shows
    that the point is feasible in exactly one of the two formulations.
    """
    names = sorted(reference.variables)
    if names != sorted(candidate.variables):
        return None, {
            "method": "independent_rational_witness_replay",
            "reason": "identity coordinates required",
        }
    if not isinstance(point, dict) or any(name not in point for name in names):
        return None, {
            "method": "independent_rational_witness_replay",
            "reason": "point does not assign every variable",
        }
    try:
        reference_feasible = _exact_feasible(reference, point, names)
        candidate_feasible = _exact_feasible(candidate, point, names)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None, {
            "method": "independent_rational_witness_replay",
            "reason": "point could not be replayed",
        }
    if reference_feasible == candidate_feasible:
        return None, {
            "method": "independent_rational_witness_replay",
            "reason": "point has the same feasibility status in both models",
            "reference_feasible": reference_feasible,
            "candidate_feasible": candidate_feasible,
        }
    return False, {
        "method": "independent_rational_witness_replay",
        "contract": FEASIBLE_SET,
        "counterexample": {
            "kind": "feasible_set",
            "point": {name: point[name] for name in names},
            "reference_feasible": reference_feasible,
            "candidate_feasible": candidate_feasible,
        },
    }


def _contains(source_ir, source_lp, target_ir, target_rows, names, tol):
    for a, b in target_rows:
        status, value, x = _max_row(source_lp, a, b)
        if status == "infeasible":
            # Empty source feasible set is contained in every target set.
            return "contained", None
        if status != "ok":
            return status, None
        if value <= tol:
            continue
        point = {v: float(x[i]) for i, v in enumerate(names)}
        if _exact_feasible(source_ir, point, names) and _exact_violates(target_ir, point, names):
            return "violated", point
        return "unknown", None
    return "contained", None


def _objective_label(reference, candidate, names, ref_lp, tol):
    ref_obj, ref_const = _signed_objective(reference)
    cand_obj, cand_const = _signed_objective(candidate)
    diff = {v: ref_obj.get(v, 0) - cand_obj.get(v, 0) for v in names}
    dconst = ref_const - cand_const
    if all(a == 0 for a in diff.values()) and dconst == 0:
        return True, {"method": "independent_lp_containment",
                      "objective": "identical", "contract": "feasible_set_and_objective_value"}
    for sign in (1.0, -1.0):
        a = np.array([sign * float(diff[v]) for v in names])
        if not np.any(a) and sign * float(dconst) == 0.0:
            continue
        status, value, x = _max_row(ref_lp, a, sign * float(dconst))
        if status != "ok":
            return None, None
        if abs(value) <= tol:
            continue
        point = {v: float(x[i]) for i, v in enumerate(names)}
        if _exact_feasible(reference, point, names) and abs(
                sum(diff[v] * _frac(point[v]) for v in names) + dconst) > _EXACT_SLACK:
            return False, {"method": "independent_lp_containment",
                           "counterexample": {"kind": "objective_value", "point": point},
                           "contract": "feasible_set_and_objective_value"}
        return None, None
    return True, {"method": "independent_lp_containment",
                  "objective": "equal_on_feasible_set", "contract": "feasible_set_and_objective_value"}


def _lp_label(reference, candidate, contract, tolerance=DEFAULT_RELATIVE_TOLERANCE):
    names = sorted(reference.variables)
    if names != sorted(candidate.variables):
        return None
    ref_lp = _build_lp(reference, names)
    cand_lp = _build_lp(candidate, names)
    ref_rows = _normalized_rows(reference, names)
    cand_rows = _normalized_rows(candidate, names)

    status, point = _contains(reference, ref_lp, candidate, cand_rows, names, tolerance)
    if status == "violated":
        return False, {"method": "independent_lp_containment",
                       "counterexample": {"kind": "feasible_set", "point": point},
                       "contract": contract}
    if status != "contained":
        return None

    status, point = _contains(candidate, cand_lp, reference, ref_rows, names, tolerance)
    if status == "violated":
        return False, {"method": "independent_lp_containment",
                       "counterexample": {"kind": "feasible_set", "point": point},
                       "contract": contract}
    if status != "contained":
        return None

    if contract == OBJECTIVE_VALUE:
        label, evidence = _objective_label(reference, candidate, names, ref_lp, tolerance)
        if label is None:
            return None
        return label, evidence
    if contract in (OBJECTIVE_AFFINE, ARGMIN):
        ref_obj, ref_const = _signed_objective(reference)
        cand_obj, cand_const = _signed_objective(candidate)
        alignment = _positive_affine_details(
            ref_obj, ref_const, cand_obj, cand_const)
        if alignment is not None:
            return True, {"method": "independent_lp_containment",
                          "objective": ("positive_affine" if contract == OBJECTIVE_AFFINE
                                        else "same_argmin_certified_by_positive_affine"),
                          "alignment": alignment, "contract": contract}
        if contract == OBJECTIVE_AFFINE:
            # A failed global coefficient check does not refute an identity on
            # a constrained feasible domain. This legacy oracle has no domain
            # certificate here; preserve unknown rather than manufacture a label.
            return None
        # Non-proportionality alone does not prove different optimizer sets.
        return None
    return True, {"method": "independent_lp_containment", "kind": "feasible_set",
                  "contract": contract}


# ── 3. mixed-integer containment (enumeration over discrete vars + LP) ───────

def _integer_domain(var):
    low, high = var.lower_bound, var.upper_bound
    if var.var_type.lower() in ("binary", "bin"):
        low, high = max(0.0, low), min(1.0, high)
    if not isfinite(low) or not isfinite(high):
        return None
    return range(ceil(low), floor(high) + 1)


def _substitute_point(ir, assignment):
    """Fix discrete vars at their assigned value via explicit equalities.

    The returned IR keeps all variables, so ``_build_lp``/``_normalized_rows`` can
    be reused unchanged with the full name list.
    """
    from src.equiceval.canonical_ir import CanonicalConstraint

    fixed = [
        CanonicalConstraint(f"fix_{name}", {name: 1.0}, -float(value), "==")
        for name, value in assignment.items()
    ]
    return replace(ir, constraints=list(ir.constraints) + fixed)


def _contains_fixed(source_ir, source_lp, target_ir, target_rows, names, tol):
    for a, b in target_rows:
        status, value, x = _max_row(source_lp, a, b)
        if status == "infeasible":
            # Empty source feasible set is contained in every target set.
            return "contained", None
        if status != "ok":
            return status, None
        if value <= tol:
            continue
        point = {v: float(x[i]) for i, v in enumerate(names)}
        if _exact_feasible(source_ir, point, names) and _exact_violates(target_ir, point, names):
            return "violated", point
        return "unknown", None
    return "contained", None


def _mixed_integer_label(reference, candidate, contract, tolerance=DEFAULT_RELATIVE_TOLERANCE):
    """Two-way containment for mixed-integer pairs with matching (aligned) names.

    Discrete variables are enumerated; for each assignment both sides are solved as
    LPs over the continuous variables. Equivalent labels are sound (both feasible
    regions contained); not-equivalent labels carry an exact rational witness.
    """
    names = sorted(reference.variables)
    if names != sorted(candidate.variables):
        return None
    discrete = [n for n in names
                if reference.variables[n].var_type.lower() in _INTEGER_TYPES
                or candidate.variables[n].var_type.lower() in _INTEGER_TYPES]
    continuous = [n for n in names if n not in discrete]

    domains = []
    for name in discrete:
        dref = _integer_domain(reference.variables[name])
        dcand = _integer_domain(candidate.variables[name])
        if dref is None or dcand is None:
            return None
        span = range(min(dref.start, dcand.start), max(dref.stop, dcand.stop))
        domains.append(list(span))
    if not domains:
        return None
    count = prod(len(d) for d in domains)
    if count > MILP_MAX_ASSIGNMENTS:
        return None, {"method": "independent_milp_containment",
                      "reason": "assignment limit exceeded", "assignments": count}

    # Confirm both sides are linear (no nonlinear metadata) before trusting LP.
    for ir in (reference, candidate):
        if ir.metadata.get("nonlinear") or ir.metadata.get("has_nonlinear_terms") or ir.metadata.get("unsupported_features"):
            return None, {"method": "unavailable", "reason": "unsupported input semantics"}

    has_binary = any(reference.variables[n].var_type.lower() in ("binary", "bin")
                     or candidate.variables[n].var_type.lower() in ("binary", "bin")
                     for n in discrete)
    witness = None
    checked = 0
    for combo in product(*domains):
        assignment = dict(zip(discrete, combo))
        ref_fixed = _substitute_point(reference, assignment)
        cand_fixed = _substitute_point(candidate, assignment)
        ref_lp = _build_lp(ref_fixed, names)
        cand_lp = _build_lp(cand_fixed, names)
        ref_rows = _normalized_rows(ref_fixed, names)
        cand_rows = _normalized_rows(cand_fixed, names)

        status, point = _contains_fixed(reference, ref_lp, cand_fixed, cand_rows, names, tolerance)
        if status == "violated":
            witness = {"kind": "feasible_set", "point": {**point, **assignment}}
            break
        if status != "contained":
            return None, {"method": "independent_milp_containment",
                          "reason": "subproblem not certified"}
        status, point = _contains_fixed(candidate, cand_lp, ref_fixed, ref_rows, names, tolerance)
        if status == "violated":
            witness = {"kind": "feasible_set", "point": {**point, **assignment}}
            break
        if status != "contained":
            return None, {"method": "independent_milp_containment",
                          "reason": "subproblem not certified"}
        checked += 1

    if witness is not None:
        return False, {"method": "independent_milp_containment",
                       "counterexample": witness, "contract": contract,
                       "assignments_checked": checked, "has_binary": has_binary}

    if contract == FEASIBLE_SET:
        return True, {"method": "independent_milp_containment", "kind": "feasible_set",
                      "contract": contract, "assignments": checked}

    if contract in (OBJECTIVE_AFFINE, ARGMIN, OBJECTIVE_VALUE):
        ref_obj, ref_const = _signed_objective(reference)
        cand_obj, cand_const = _signed_objective(candidate)
        alignment = _positive_affine_details(ref_obj, ref_const, cand_obj, cand_const)
        if alignment is not None and (contract != OBJECTIVE_VALUE
                or (alignment["a"] == 1 and alignment["b"] == 0)):
            kind = ("positive_affine" if contract != ARGMIN
                    else "same_argmin_certified_by_positive_affine")
            return True, {"method": "independent_milp_containment", "objective": kind,
                          "alignment": alignment, "contract": contract,
                          "assignments": checked}
        if contract == OBJECTIVE_AFFINE:
            return None, {"method": "independent_milp_containment",
                          "reason": "global mismatch is inconclusive on feasible domain",
                          "contract": contract, "assignments_checked": checked}
        return None, {"method": "independent_milp_containment",
                      "reason": "objective not certified", "contract": contract}
    return None, {"method": "independent_milp_containment",
                  "reason": f"unsupported contract {contract!r}"}


# ── entry point ─────────────────────────────────────────────────────────────

def independent_label(reference, candidate, contract,
                       tolerance=DEFAULT_RELATIVE_TOLERANCE):
    """Label a pair independently; ``label`` is True/False/None (unknown)."""
    reference, candidate = _aligned_pair(reference, candidate)
    label, evidence = enumerate_oracle(reference, candidate, contract)
    if label is not None:
        return label, evidence
    renamed = _renaming_label(reference, candidate, contract)
    if renamed is not None:
        return renamed
    lp = _lp_label(reference, candidate, contract, tolerance)
    if lp is not None:
        return lp
    milp = _mixed_integer_label(reference, candidate, contract, tolerance)
    if milp is not None:
        return milp
    return None, evidence
