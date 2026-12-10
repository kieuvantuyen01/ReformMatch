"""Regression tests for binary-bound soundness in exact projection/lattice replay."""

import pytest

from src.experiment.fresh import exact, exact_v5
from src.utils.solver_wrapper import QueryBudget
from tools.reformmatch_next import verifier


def _mk_ir(name, variables, constraints, obj=None):
    return {
        "problem_name": name,
        "variables": {
            n: {"name": n, "var_type": vt, "lower_bound": lb, "upper_bound": ub, "is_auxiliary": False}
            for n, vt, lb, ub in variables
        },
        "constraints": [
            {"name": cn, "coeffs": c, "constant": k, "sense": s}
            for cn, c, k, s in constraints
        ],
        "objective_sense": "minimize",
        "objective_coeffs": obj or {},
        "objective_constant": "0",
    }


def _mk_map(exprs):
    return {
        "direction": "reference_from_candidate",
        "expressions": {n: {"coeffs": c, "constant": str(k)} for n, (c, k) in exprs.items()},
    }


@pytest.mark.parametrize(
    "label,ref,cand,mapping",
    [
        (
            "shifted_binary_milp",
            _mk_ir("r1a", [("x", "binary", 0, 1), ("w", "continuous", 0, 1)], [("c1", {"x": "1"}, "-1", "==")], {"x": "1"}),
            _mk_ir("c1a", [("y", "binary", 0, 1), ("w", "continuous", 0, 1)], [], {"y": "1"}),
            _mk_map({"x": ({"y": "1"}, 1), "w": ({"w": "1"}, 0)}),
        ),
        (
            "shifted_binary_lattice",
            _mk_ir("r1b", [("x", "binary", 0, 1), ("z", "integer", 0, 5000)], [("c1", {"x": "1"}, "-1", "==")], {"x": "1"}),
            _mk_ir("c1b", [("y", "binary", 0, 1), ("z", "integer", 0, 5000)], [], {"y": "1"}),
            _mk_map({"x": ({"y": "1"}, 1), "z": ({"z": "1"}, 0)}),
        ),
        (
            "binary_vs_012_milp",
            _mk_ir("r2a", [("x", "binary", 0, 1), ("w", "continuous", 0, 1)], [], {"x": "1"}),
            _mk_ir("c2a", [("y", "integer", 0, 2), ("w", "continuous", 0, 1)], [], {"y": "1"}),
            _mk_map({"x": ({"y": "1"}, 0), "w": ({"w": "1"}, 0)}),
        ),
        (
            "binary_vs_012_lattice",
            _mk_ir("r2b", [("x", "binary", 0, 1), ("z", "integer", 0, 5000)], [], {"x": "1"}),
            _mk_ir("c2b", [("y", "integer", 0, 2), ("z", "integer", 0, 5000)], [], {"y": "1"}),
            _mk_map({"x": ({"y": "1"}, 0), "z": ({"z": "1"}, 0)}),
        ),
        (
            "empty_ref_vs_nonempty_cand",
            _mk_ir("r3", [("x", "binary", 0, 1), ("w", "continuous", 0, 1)], [("c1", {"x": "1"}, "1", "<=")], {"x": "1"}),
            _mk_ir("c3", [("y", "binary", 0, 1), ("w", "continuous", 0, 1)], [], {"y": "1"}),
            _mk_map({"x": ({"y": "1"}, 2), "w": ({"w": "1"}, 0)}),
        ),
    ],
)
def test_projected_context_does_not_inject_phantom_binary_bounds(label, ref, cand, mapping):
    proof = exact_v5.produce(ref, cand, mapping, QueryBudget(15))
    assert proof["verdict"] == "disproved", f"{label} was not disproved: {proof}"
    assert verifier.replay(ref, cand, proof) is True
    assert "_lb_r:" not in str(proof) and "_ub_r:" not in str(proof)
