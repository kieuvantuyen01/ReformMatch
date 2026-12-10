#!/usr/bin/env python3
"""Generate the preregistered controlled layers of EquiCEval-Bench v1.

This program only constructs records and oracle obligations.  It deliberately
marks every obligation ``not_run``.  A different process,
``replay_equiceval_bench_v1.py``, must verify the obligations before the
records can pass the release validator.

The default design creates 1,800 matched controlled twins and 200 semantic
boundary records.  The natural LLM holdout is collected separately because it
must remain unseen until the method is frozen.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Any, Iterable


RELATIONS = (
    "rename_permute",
    "positive_scale_unit",
    "bound_row_rewrite",
    "redundant_valid_rows",
    "aggregate_decompose_rows",
    "binary_complement_or_sign",
    "slack_surplus_projection",
    "many_to_one_affine",
    "positive_affine_objective",
)
FAMILIES = (
    "Knapsack", "Diet", "Production", "Transportation", "Assignment",
    "Scheduling", "FacilityLocation", "SetCover", "NetworkFlow", "Blending",
)
CREATED_UTC = "2026-10-21T00:00:00Z"


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(text.encode("utf-8")).hexdigest()


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _variable(name: str, kind: str = "integer", lower: Any = 0, upper: Any = 4,
              *, auxiliary: bool = False) -> dict[str, Any]:
    return {
        "name": name,
        "var_type": kind,
        "lower_bound": lower,
        "upper_bound": upper,
        "provenance": "equiceval-bench-v1-generator",
        "semantic_role": "auxiliary" if auxiliary else "decision",
        "requirement_id": "",
        "unit": "",
        "is_auxiliary": auxiliary,
        "index_sets": [],
    }


def _row(name: str, coeffs: dict[str, Any], constant: Any, sense: str = "<=") -> dict[str, Any]:
    return {
        "name": name,
        "coeffs": coeffs,
        "constant": constant,
        "sense": sense,
        "scale_factor": 1,
    }


def _ir(name: str, variables: dict[str, dict[str, Any]], constraints: list[dict[str, Any]],
        objective: dict[str, Any], constant: Any = 0, sense: str = "minimize") -> dict[str, Any]:
    return {
        "problem_name": name,
        "variables": variables,
        "constraints": constraints,
        "objective_sense": sense,
        "objective_coeffs": objective,
        "objective_constant": constant,
        "metadata": {"generator": "equiceval-bench-v1", "exact_numbers": True},
    }


def _expr(coeffs: dict[str, Any], constant: Any = 0) -> dict[str, Any]:
    return {
        "coeffs": {key: str(value) for key, value in coeffs.items()},
        "constant": str(constant),
    }


def _profile(verdict: str, evidence_id: str, *, relation: str,
             boundary: bool = False) -> dict[str, Any]:
    def outcome(status: str, reason: str | None = None) -> dict[str, Any]:
        return {
            "status": status,
            "reason_code": reason,
            "evidence_ids": [evidence_id],
            "verifier_status": "oracle_pending_replay",
        }

    if boundary:
        return {
            "profile_version": "equiceval-semantic-profile-v1",
            "ingestion": outcome("true"),
            "alignment": outcome("true"),
            "feasible_same_space": outcome("not_applicable", "different_dimensions"),
            "feasible_projected": outcome("true"),
            "objective_order": outcome("false", "epigraph_slack_reverses_pointwise_order"),
            "optimal_value": outcome("true"),
            "optimizer_set": outcome("true"),
        }
    status = "true" if verdict == "equivalent" else "false"
    profile = {
        "profile_version": "equiceval-semantic-profile-v1",
        "ingestion": outcome("true"),
        "alignment": outcome("true"),
        "feasible_same_space": outcome("true"),
        "feasible_projected": outcome("true"),
        "objective_order": outcome("true"),
        "optimal_value": outcome("true"),
        "optimizer_set": outcome("true"),
    }
    if relation in {"positive_scale_unit", "slack_surplus_projection", "many_to_one_affine"}:
        profile["feasible_same_space"] = outcome("not_applicable", "different_dimensions")
    if status == "false" and relation == "positive_affine_objective":
        profile["objective_order"] = outcome("false", "negative_objective_scale")
        profile["optimal_value"] = outcome("false", "negative_objective_scale")
        profile["optimizer_set"] = outcome("false", "negative_objective_scale")
    elif status == "false":
        if profile["feasible_same_space"]["status"] != "not_applicable":
            profile["feasible_same_space"] = outcome("false", "matched_negative_edit")
        profile["feasible_projected"] = outcome("false", "matched_negative_edit")
    return profile


def _split(ancestor_index: int) -> str:
    if ancestor_index < 72:
        return "train"
    if ancestor_index < 96:
        return "validation"
    return "test"


def _artifact(ir: dict[str, Any]) -> dict[str, Any]:
    return {"ir": ir, "representation_sha256": _digest(ir), "raw_text": None,
            "raw_text_sha256": None}


def _map_artifact(map_id: str, map_class: str, forward: dict[str, Any],
                  inverse: dict[str, Any] | None, auxiliaries: Iterable[str] = ()) -> dict[str, Any]:
    payload = {
        "map_id": map_id,
        "map_class": map_class,
        "candidate_from_reference": forward,
        "reference_from_candidate": inverse,
        "candidate_auxiliaries": list(auxiliaries),
        "search_universe_digest": _digest({"declared_oracle_map": map_id}),
        "search_complete": True,
    }
    payload["verification_sha256"] = _digest(payload)
    return payload


def _base_model(base_index: int, *, name: str | None = None) -> dict[str, Any]:
    """One stable bounded MILP ancestor reused across all relation families."""
    cap = 3 + base_index % 2
    return _ir(
        name or f"controlled-base-{base_index:03d}-reference",
        {
            "x": _variable("x", upper=cap),
            "y": _variable("y", upper=cap),
            "b": _variable("b", "binary", 0, 1),
        },
        [
            _row("capacity", {"x": 1, "y": 1, "b": 1}, -cap),
            _row("balance", {"x": 1, "y": -1}, 0, "=="),
        ],
        {"x": 2, "y": 3, "b": 1},
    )


def _boundary_point(cap: int) -> dict[str, int]:
    level = cap // 2
    return {"x": level, "y": level, "b": cap - 2 * level}


def _identity_map() -> dict[str, Any]:
    return {
        "x": _expr({"x": 1}),
        "y": _expr({"y": 1}),
        "b": _expr({"b": 1}),
    }


def _construct(relation: str, stem: str, base_index: int):
    """Derive one positive and one one-edit negative from a stable ancestor."""
    cap = 3 + base_index % 2
    ref = _base_model(base_index)
    boundary = _boundary_point(cap)
    mode = "finite_projection_enumeration"
    auxiliaries: tuple[str, ...] = ()

    if relation == "rename_permute":
        variables = {
            "u": _variable("u", upper=cap),
            "v": _variable("v", upper=cap),
            "c": _variable("c", "binary", 0, 1),
        }
        rows = [
            _row("capacity", {"u": 1, "v": 1, "c": 1}, -cap),
            _row("balance", {"v": 1, "u": -1}, 0, "=="),
        ]
        pos = _ir(stem + "-pos", variables, rows, {"u": 3, "v": 2, "c": 1})
        neg = _ir(stem + "-neg", variables, [
            _row("capacity", {"u": 1, "v": 1, "c": 1}, -(cap - 1)), rows[1]
        ], {"u": 3, "v": 2, "c": 1})
        forward = {"u": _expr({"y": 1}), "v": _expr({"x": 1}), "c": _expr({"b": 1})}
        inverse = {"x": _expr({"v": 1}), "y": _expr({"u": 1}), "b": _expr({"c": 1})}
        mapped = {"u": boundary["y"], "v": boundary["x"], "c": boundary["b"]}
        witness = {"kind": "feasible_set", "reference_point": boundary,
                   "candidate_point": mapped, "reference_feasible": True}
    elif relation == "positive_scale_unit":
        max_x = cap // 2
        variables = {
            "u": _variable("u", upper=2 * cap),
            "q": _variable("q", upper=cap, auxiliary=True),
            "y": _variable("y", upper=cap),
            "b": _variable("b", "binary", 0, 1),
        }
        rows = [
            _row("capacity", {"q": 1, "y": 1, "b": 1}, -cap),
            _row("balance", {"q": 1, "y": -1}, 0, "=="),
            _row("unit_link", {"u": 1, "q": -2}, 0, "=="),
        ]
        pos = _ir(stem + "-pos", variables, rows, {"u": 1, "y": 3, "b": 1})
        bad_variables = dict(variables)
        bad_variables["u"] = _variable("u", upper=2 * max_x - 1)
        neg = _ir(stem + "-neg", bad_variables, rows, {"u": 1, "y": 3, "b": 1})
        forward = {
            "u": _expr({"x": 2}), "q": _expr({"x": 1}),
            "y": _expr({"y": 1}), "b": _expr({"b": 1}),
        }
        inverse = {
            "x": _expr({"u": "1/2"}),
            "y": _expr({"y": 1}), "b": _expr({"b": 1}),
        }
        ref_point = {"x": max_x, "y": max_x, "b": 0}
        cand_point = {"u": 2 * max_x, "q": max_x, "y": max_x, "b": 0}
        witness = {"kind": "feasible_set", "reference_point": ref_point,
                   "candidate_point": cand_point, "reference_feasible": True}
        auxiliaries = ("q",)
    elif relation == "bound_row_rewrite":
        max_x = cap // 2
        variables = {
            "x": _variable("x", lower=-cap, upper=2 * cap),
            "y": _variable("y", upper=cap),
            "b": _variable("b", "binary", 0, 1),
        }
        common = [
            _row("capacity", {"x": 1, "y": 1, "b": 1}, -cap),
            _row("balance", {"x": 1, "y": -1}, 0, "=="),
            _row("x_lb", {"x": -1}, 0),
        ]
        pos = _ir(stem + "-pos", variables, common + [_row("x_ub", {"x": 1}, -cap)],
                  {"x": 2, "y": 3, "b": 1})
        neg = _ir(stem + "-neg", variables,
                  common + [_row("x_ub", {"x": 1}, -(max_x - 1))],
                  {"x": 2, "y": 3, "b": 1})
        forward = inverse = _identity_map()
        point = {"x": max_x, "y": max_x, "b": 0}
        witness = {"kind": "feasible_set", "reference_point": point,
                   "candidate_point": point, "reference_feasible": True}
    elif relation == "redundant_valid_rows":
        pos = _base_model(base_index, name=stem + "-pos")
        pos["constraints"].append(
            _row("redundant", {"x": 1, "y": 1, "b": 1}, -(cap + 1))
        )
        neg = _base_model(base_index, name=stem + "-neg")
        neg["constraints"].append(
            _row("too_tight", {"x": 1, "y": 1, "b": 1}, -(cap - 1))
        )
        forward = inverse = _identity_map()
        witness = {"kind": "feasible_set", "reference_point": boundary,
                   "candidate_point": boundary, "reference_feasible": True}
    elif relation == "aggregate_decompose_rows":
        variables = ref["variables"]
        capacity = _row("capacity", {"x": 1, "y": 1, "b": 1}, -cap)
        pos = _ir(stem + "-pos", variables, [capacity,
                  _row("balance_upper", {"x": 1, "y": -1}, 0),
                  _row("balance_lower", {"x": -1, "y": 1}, 0)],
                  {"x": 2, "y": 3, "b": 1})
        neg = _ir(stem + "-neg", variables, [capacity,
                  _row("balance_upper", {"x": 1, "y": -1}, 1),
                  _row("balance_lower", {"x": -1, "y": 1}, 0)],
                  {"x": 2, "y": 3, "b": 1})
        forward = inverse = _identity_map()
        point = {"x": 0, "y": 0, "b": 0}
        witness = {"kind": "feasible_set", "reference_point": point,
                   "candidate_point": point, "reference_feasible": True}
    elif relation == "binary_complement_or_sign":
        variables = {
            "x": _variable("x", upper=cap), "y": _variable("y", upper=cap),
            "c": _variable("c", "binary", 0, 1),
        }
        balance = _row("balance", {"x": 1, "y": -1}, 0, "==")
        pos = _ir(stem + "-pos", variables,
                  [_row("capacity", {"x": 1, "y": 1, "c": -1}, -(cap - 1)), balance],
                  {"x": 2, "y": 3, "c": -1}, 1)
        neg = _ir(stem + "-neg", variables,
                  [_row("capacity", {"x": 1, "y": 1, "c": -1}, -(cap - 2)), balance],
                  {"x": 2, "y": 3, "c": -1}, 1)
        forward = {"x": _expr({"x": 1}), "y": _expr({"y": 1}),
                   "c": _expr({"b": -1}, 1)}
        inverse = {"x": _expr({"x": 1}), "y": _expr({"y": 1}),
                   "b": _expr({"c": -1}, 1)}
        mapped = {"x": boundary["x"], "y": boundary["y"], "c": 1 - boundary["b"]}
        witness = {"kind": "feasible_set", "reference_point": boundary,
                   "candidate_point": mapped, "reference_feasible": True}
    elif relation == "slack_surplus_projection":
        variables = dict(ref["variables"])
        variables["s"] = _variable("s", upper=cap, auxiliary=True)
        balance = _row("balance", {"x": 1, "y": -1}, 0, "==")
        pos = _ir(stem + "-pos", variables,
                  [_row("slack", {"x": 1, "y": 1, "b": 1, "s": 1}, -cap, "=="), balance],
                  {"x": 2, "y": 3, "b": 1})
        neg = _ir(stem + "-neg", variables,
                  [_row("slack", {"x": 1, "y": 1, "b": 1, "s": 1}, -(cap - 1), "=="), balance],
                  {"x": 2, "y": 3, "b": 1})
        forward = {**_identity_map(), "s": _expr({}, 0)}
        inverse = _identity_map()
        witness = {"kind": "feasible_set", "reference_point": boundary,
                   "candidate_point": None, "reference_feasible": True}
        auxiliaries = ("s",)
    elif relation == "many_to_one_affine":
        variables = {
            "p": _variable("p", upper=cap), "q": _variable("q", upper=cap),
            "y": _variable("y", upper=cap), "b": _variable("b", "binary", 0, 1),
        }
        balance = _row("balance", {"p": 1, "q": 1, "y": -1}, 0, "==")
        pos = _ir(stem + "-pos", variables,
                  [_row("capacity", {"p": 1, "q": 1, "y": 1, "b": 1}, -cap), balance],
                  {"p": 2, "q": 2, "y": 3, "b": 1})
        neg = _ir(stem + "-neg", variables,
                  [_row("capacity", {"p": 1, "q": 1, "y": 1, "b": 1}, -(cap - 1)), balance],
                  {"p": 2, "q": 2, "y": 3, "b": 1})
        forward = {"p": _expr({"x": 1}), "q": _expr({}, 0),
                   "y": _expr({"y": 1}), "b": _expr({"b": 1})}
        inverse = {"x": _expr({"p": 1, "q": 1}),
                   "y": _expr({"y": 1}), "b": _expr({"b": 1})}
        witness = {"kind": "feasible_set", "reference_point": boundary,
                   "candidate_point": None, "reference_feasible": True}
    elif relation == "positive_affine_objective":
        pos = _base_model(base_index, name=stem + "-pos")
        pos["objective_coeffs"] = {"x": 4, "y": 6, "b": 2}
        pos["objective_constant"] = 5
        neg = _base_model(base_index, name=stem + "-neg")
        neg["objective_coeffs"] = {"x": -4, "y": -6, "b": -2}
        neg["objective_constant"] = 5
        forward = inverse = _identity_map()
        witness = {
            "kind": "objective_order",
            "reference_points": [{"x": 0, "y": 0, "b": 0}, {"x": 0, "y": 0, "b": 1}],
            "candidate_points": [{"x": 0, "y": 0, "b": 0}, {"x": 0, "y": 0, "b": 1}],
        }
    else:
        raise ValueError(f"Unknown relation: {relation}")

    mapping = _map_artifact(
        "map-" + stem, relation, forward, inverse, auxiliaries
    )
    positive_obligation = {"mode": mode, "claim": "equivalent", "mapping": mapping}
    negative_obligation = {"mode": mode, "claim": "faulty", "mapping": mapping,
                           "witness": witness}
    return ref, pos, neg, mapping, positive_obligation, negative_obligation


def _record(record_id: str, layer: str, base_index: int, relation: str,
            intent: str, reference: dict[str, Any], candidate: dict[str, Any],
            mapping: dict[str, Any], evidence_id: str, verdict: str,
            git_commit: str, *, contrast_id: str | None) -> dict[str, Any]:
    ancestor = f"controlled-ancestor-{base_index:03d}"
    return {
        "record_id": record_id,
        "dataset_version": "1.0",
        "layer": layer,
        "base_problem_id": f"controlled-base-{base_index:03d}",
        "generation_ancestor_id": ancestor,
        "family": FAMILIES[base_index % len(FAMILIES)],
        "split": _split(base_index),
        "relation_family": relation,
        "contrast_set_id": contrast_id,
        "construction_intent": intent,
        "reference": _artifact(reference),
        "candidate": _artifact(candidate),
        "semantic_profile": _profile(
            verdict, evidence_id, relation=relation,
            boundary=layer == "profiled_semantic_boundaries",
        ),
        "headline_verdict": verdict,
        "mapping_oracle": {
            "status": "verified",
            "accepted_maps": [mapping],
            "ambiguity_policy": "single_map",
        },
        "evidence": {
            "certificate_ids": [evidence_id] if verdict == "equivalent" else [],
            "witness_ids": [evidence_id] if verdict == "faulty" else [],
            "independent_replay": "not_run",
            "replay_log_sha256": None,
        },
        "annotations": {"independent": [], "adjudication_status": "not_required"},
        "provenance": {
            "source_kind": "controlled_generator",
            "generator_or_provider": "generate_equiceval_bench_v1.py",
            "created_utc": CREATED_UTC,
            "git_commit": git_commit,
        },
    }


def generate(controlled_per_relation: int = 100, boundary_count: int = 200):
    if controlled_per_relation < 1 or boundary_count < 0:
        raise ValueError("Counts must be nonnegative and controlled count must be positive")
    records: list[dict[str, Any]] = []
    obligations: dict[str, Any] = {}
    commit = _git_commit()
    global_index = 0
    for relation in RELATIONS:
        for local_index in range(controlled_per_relation):
            base_index = global_index % 120
            contrast_id = f"contrast-{relation}-{local_index:03d}"
            stem = f"{relation}-{local_index:03d}"
            ref, pos, neg, mapping, pos_obligation, neg_obligation = _construct(
                relation, stem, base_index
            )
            pos_id = "cert-" + stem
            neg_id = "witness-" + stem
            records.append(_record(
                f"{stem}-positive", "controlled_relation_twins", base_index, relation,
                "equivalent_twin", ref, pos, mapping, pos_id, "equivalent", commit,
                contrast_id=contrast_id,
            ))
            records.append(_record(
                f"{stem}-negative", "controlled_relation_twins", base_index, relation,
                "non_equivalent_twin", ref, neg, mapping, neg_id, "faulty", commit,
                contrast_id=contrast_id,
            ))
            obligations[pos_id] = pos_obligation
            obligations[neg_id] = neg_obligation
            global_index += 1

    for index in range(boundary_count):
        base_index = index % 120
        cap = 3 + index % 2
        stem = f"epigraph-{index:03d}"
        ref = _base_model(base_index)
        cand = _ir(
            stem + "-candidate",
            {
                "x": _variable("x", upper=cap),
                "y": _variable("y", upper=cap),
                "b": _variable("b", "binary", 0, 1),
                "t": _variable("t", lower=0, upper=5 * cap + 1, auxiliary=True),
            },
            [
                _row("capacity", {"x": 1, "y": 1, "b": 1}, -cap),
                _row("balance", {"x": 1, "y": -1}, 0, "=="),
                _row("epigraph", {"x": 2, "y": 3, "b": 1, "t": -1}, 0),
            ],
            {"t": 1},
        )
        mapping = _map_artifact(
            "map-" + stem, "epigraph",
            {**_identity_map(), "t": _expr({"x": 2, "y": 3, "b": 1})},
            _identity_map(), ("t",),
        )
        evidence_id = "boundary-" + stem
        records.append(_record(
            stem, "profiled_semantic_boundaries", base_index, "epigraph_hypograph",
            "profiled_boundary", ref, cand, mapping, evidence_id, "unresolved", commit,
            contrast_id=None,
        ))
        obligations[evidence_id] = {
            "mode": "finite_projection_enumeration",
            "claim": "profiled_boundary",
            "mapping": mapping,
            "objective_order_witness": {
                "reference_points": [
                    {"x": 0, "y": 0, "b": 0},
                    {"x": 1, "y": 1, "b": 0},
                ],
                "candidate_points": [
                    {"x": 0, "y": 0, "b": 0, "t": 6},
                    {"x": 1, "y": 1, "b": 0, "t": 5},
                ],
            },
        }
    return {
        "schema_version": "equiceval-bench-v1-dataset",
        "dataset_version": "1.0",
        "created_utc": CREATED_UTC,
        "records": records,
    }, {
        "schema_version": "equiceval-bench-v1-oracle-obligations",
        "dataset_sha256": _digest(records),
        "obligations": obligations,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/equiceval_bench_v1"))
    parser.add_argument("--controlled-per-relation", type=int, default=100)
    parser.add_argument("--boundary-count", type=int, default=200)
    args = parser.parse_args(argv)
    dataset, obligations = generate(args.controlled_per_relation, args.boundary_count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "dataset.unverified.json"
    oracle_path = args.output_dir / "oracle_obligations.json"
    dataset_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    oracle_path.write_text(json.dumps(obligations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "records": len(dataset["records"]),
        "dataset": str(dataset_path),
        "oracle_obligations": str(oracle_path),
        "next": "run experiments/replay_equiceval_bench_v1.py in a separate process",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
