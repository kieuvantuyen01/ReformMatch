"""Balanced natural-language problems for Track C.

Track C uses the same ten parametric LP/MILP families as Tracks A/B, but its
input is a natural-language statement rather than an equivalent/mutant IR pair.
The pilot and test pools are disjoint at the base-problem level.
"""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from src.benchmark.parametric_instances import FAMILIES, make_parametric_instance
from src.benchmark.verified_evaluation import ir_to_dict
from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR


SCHEMA_VERSION = "equiceval-track-c-natural-v1"
GENERATOR_SEED = 20261004
# Track A/B v1 uses indices 0--11.  Track C starts at index 12 so that neither
# its pilot nor its locked test problems were seen while developing A/B.
PILOT_INDEX = 12
TEST_INDICES = (13, 14, 15, 16)
EXPECTED_POOL_COUNTS = {"pilot": 10, "test": 40}
EVALUATION_STATUS = "REFERENCE_IR_AVAILABLE_EVALUATION_PENDING"


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _mapping(values: dict[Any, Any]) -> str:
    return ", ".join(f"{key}={_fmt(value)}" for key, value in values.items())


def _matrix(rows: dict[Any, dict[Any, Any]]) -> str:
    return "; ".join(f"{row}: {_mapping(values)}" for row, values in rows.items())


def render_natural_problem(reference) -> str:
    """Render a self-contained statement faithful to one generated reference IR."""
    family = reference.metadata["family"]
    p = reference.metadata["parameters"]
    if family == "Knapsack":
        return (
            "A planner has five indivisible items. For item i, binary variable xi equals "
            "1 when the item is selected and 0 otherwise. The item weights are "
            f"{_mapping(p['weights'])}; the item values are {_mapping(p['values'])}. "
            f"The total selected weight must not exceed {p['capacity']}. Maximize the "
            "total value of the selected items. Formulate the complete optimization model."
        )
    if family == "AircraftAssignment":
        return (
            "There are three aircraft (a=1,2,3) and two routes (r=1,2). Binary variable "
            "xar equals 1 when aircraft a is assigned to route r. The passenger capacities "
            f"are {_mapping(p['seats'])}. Route demands are {_mapping(p['demands'])}. "
            f"The assignment costs are {_mapping(p['costs'])}. Each aircraft may be assigned "
            "to at most two routes. On every route, total assigned passenger capacity must "
            "meet or exceed demand. Minimize total assignment cost and formulate the complete "
            "optimization model."
        )
    if family == "Diet":
        return (
            "Choose nonnegative continuous servings food1, food2, and food3, with at most "
            "10 servings of each food. The nutrient content per serving is "
            f"{_matrix(p['content'])}. Required nutrient limits are {_matrix(p['limits'])}. "
            f"Costs per serving are {_mapping(p['costs'])}. Minimize total cost while keeping "
            "every nutrient intake between its stated minimum and maximum. Formulate the "
            "complete optimization model."
        )
    if family == "AircraftLanding":
        bounds = {
            f"aircraft{i}": (
                reference.variables[f"x{i}"].lower_bound,
                reference.variables[f"x{i}"].upper_bound,
            )
            for i in range(1, 4)
        }
        bounds_text = ", ".join(
            f"{name}=[{_fmt(low)},{_fmt(high)}]"
            for name, (low, high) in bounds.items()
        )
        return (
            "Schedule three aircraft. Let xi be the continuous landing time of aircraft i. "
            f"Landing-time windows are {bounds_text}; target times are "
            f"{_mapping(p['targets'])}. Earliness and lateness penalties per time unit are "
            f"{_mapping(p['penalties'])}. For each pair, whichever aircraft lands second must "
            f"be separated from the first by at least: {_mapping(p['separation'])}. The order "
            "is a decision. Minimize total earliness and lateness penalty. Use nonnegative "
            "earliness/late variables ei and li bounded above by 10, binary order variables "
            "zij where zij=1 means i lands before j, and Big-M value "
            f"{_fmt(p['big_m'])}. Formulate the complete optimization model."
        )
    if family == "Transportation":
        return (
            "Ship a divisible product from two sources to three destinations. Continuous "
            "nonnegative variable xsd is the amount shipped from source s to destination d. "
            f"Source supplies are {_mapping(p['supplies'])}; destination demands are "
            f"{_mapping(p['demands'])}; unit shipping costs are {_mapping(p['costs'])}. "
            "Shipments leaving a source cannot exceed its supply, and shipments entering a "
            "destination must meet or exceed its demand. Minimize total shipping cost and "
            "formulate the complete optimization model."
        )
    if family == "ProductionPlanning":
        return (
            "Choose continuous nonnegative production quantities p1, p2, and p3. Unit profits "
            f"are {_mapping(p['profits'])}. Per-unit resource use is {_matrix(p['usage'])}. "
            f"Resource capacities are {_mapping(p['capacities'])}. Maximize total profit "
            "without exceeding any resource capacity. Formulate the complete optimization model."
        )
    if family == "SetCovering":
        incidence = {
            f"element{element}": ",".join(sets)
            for element, sets in p["incidence"].items()
        }
        return (
            "Choose among six sets using binary variables y1,...,y6. Set selection costs are "
            f"{_mapping(p['costs'])}. The sets that cover each required element are "
            f"{_mapping(incidence)}. Every element must be covered by at least one selected "
            "set. Minimize total selection cost and formulate the complete optimization model."
        )
    if family == "SchedulingMakespan":
        return (
            "Schedule two jobs on two machines. Continuous variable sij is the start time of "
            "job i on machine j. Each job must finish on machine 1 before starting on machine "
            "2, and a machine can process at most one job at a time. Processing times are "
            f"{_mapping(p['processing_times'])}. All start times and makespan C are between 0 "
            f"and the planning horizon {_fmt(p['big_m'])}. Use binary order variables z1 and "
            "z2 for the two machines. Minimize C and formulate the complete optimization model."
        )
    if family == "FacilityLocation":
        return (
            "Decide which of three facilities to open and assign each of four customers to "
            "exactly one open facility. Binary variable fi indicates whether facility i is "
            "open, and binary variable xci indicates whether customer c is assigned to "
            f"facility i. Opening costs are {_mapping(p['opening_costs'])}; assignment costs "
            f"are {_mapping(p['assignment_costs'])}. Minimize total opening and assignment "
            "cost and formulate the complete optimization model."
        )
    if family == "PortfolioOptimization":
        return (
            "Allocate the entire portfolio across four assets. Continuous variable wi is the "
            f"fraction invested in asset i. Expected returns are {_mapping(p['returns'])}; "
            f"linear risk scores are {_mapping(p['risk_scores'])}; maximum asset weights are "
            f"{_mapping(p['maximum_weights'])}. Total weight must equal 1 and weighted risk "
            f"must not exceed {_fmt(p['risk_limit'])}. Maximize expected return and formulate "
            "the complete optimization model."
        )
    raise ValueError(f"No Track C renderer for family {family}")


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_track_c_reference(family: str, instance_index: int, seed: int) -> CanonicalIR:
    """Build one reference, correcting the legacy AircraftLanding disjunction.

    The A/B v1 artifact is immutable and retains the legacy generator output.  Track C
    records this scoped correction instead of silently claiming that the old Big-M rows
    express the natural-language separation disjunction.
    """
    reference = make_parametric_instance(family, instance_index, seed)
    if family != "AircraftLanding":
        return reference

    big_m = float(reference.metadata["parameters"]["big_m"])
    separation = reference.metadata["parameters"]["separation"]
    constraints = [
        constraint
        for constraint in reference.constraints
        if constraint.name.startswith("landing_definition_")
    ]
    witness = dict(reference.metadata["known_feasible_point"])
    for key, raw_sep in separation.items():
        left, right = (int(value) for value in key.split(","))
        sep = float(raw_sep)
        # z_lr=1 means left lands before right:
        # x_right - x_left >= sep - M(1-z_lr).
        constraints.extend(
            [
                CanonicalConstraint(
                    f"separation_{left}_{right}_left_before_right",
                    {
                        f"x{right}": -1.0,
                        f"x{left}": 1.0,
                        f"z{left}{right}": big_m,
                    },
                    sep - big_m,
                    "<=",
                ),
                CanonicalConstraint(
                    f"separation_{left}_{right}_right_before_left",
                    {
                        f"x{left}": -1.0,
                        f"x{right}": 1.0,
                        f"z{right}{left}": big_m,
                    },
                    sep - big_m,
                    "<=",
                ),
                CanonicalConstraint(
                    f"order_link_{left}_{right}",
                    {f"z{left}{right}": 1.0, f"z{right}{left}": 1.0},
                    -1.0,
                    "==",
                ),
            ]
        )
        witness[f"z{left}{right}"] = 1.0
        witness[f"z{right}{left}"] = 0.0

    metadata = copy.deepcopy(reference.metadata)
    metadata["known_feasible_point"] = witness
    metadata["generation"] = "family_specific_parametric_v1_track_c_patch1"
    metadata["reference_corrections"] = [
        {
            "id": "aircraft_landing_big_m_disjunction_patch1",
            "reason": (
                "legacy v1 rows could deactivate both separation directions; Track C "
                "uses z_ij=1 iff aircraft i precedes aircraft j"
            ),
        }
    ]
    return CanonicalIR(
        problem_name=reference.problem_name,
        variables=dict(reference.variables),
        constraints=constraints,
        objective_sense=reference.objective_sense,
        objective_coeffs=dict(reference.objective_coeffs),
        objective_constant=reference.objective_constant,
        metadata=metadata,
    )


def build_track_c_dataset(seed: int = GENERATOR_SEED) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    source_id = 0
    for family in FAMILIES:
        for pool, indices in (("pilot", (PILOT_INDEX,)), ("test", TEST_INDICES)):
            for instance_index in indices:
                reference = make_track_c_reference(family, instance_index, seed)
                question = render_natural_problem(reference)
                reference_ir = ir_to_dict(reference)
                source_id += 1
                records.append(
                    {
                        "problem_id": reference.problem_name,
                        "source_id": source_id,
                        "family": family,
                        "pool": pool,
                        "base_instance_id": reference.problem_name,
                        "instance_index": instance_index,
                        "instance_seed": reference.metadata["instance_seed"],
                        "question": question,
                        "question_sha256": hashlib.sha256(
                            question.encode("utf-8")
                        ).hexdigest(),
                        "reference_ir": reference_ir,
                        "reference_ir_sha256": _sha256_json(reference_ir),
                        "reference_optimal_value": None,
                        "self_containment_status": "pass",
                    }
                )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "EquiCEval-TrackC-10Family-v1",
        "status": "reference_ir_available_generation_not_run",
        "source": {
            "generator": "src.benchmark.parametric_instances",
            "generator_seed": seed,
            "families": list(FAMILIES),
            "relationship_to_tracks_ab": (
                "same ten generators and seed as A/B v1, but disjoint base instances; "
                "A/B v1 uses indices 0-11 and Track C uses indices 12-16"
            ),
        },
        "design": {
            "independent_unit": "base_instance_id",
            "pilot": "one validation problem per family (instance index 12)",
            "test": "four held-out problems per family (instance indices 13-16)",
            "pilot_problem_count": 10,
            "test_problem_count": 40,
            "human_audit_required_before_paper_metrics": True,
        },
        "problems": records,
    }


@dataclass(frozen=True)
class TrackCProblem:
    problem_id: str
    source_id: int
    family: str
    question: str
    question_sha256: str
    reference_optimal_value: float | None
    self_containment_status: str
    pool: str
    base_instance_id: str
    reference_ir: dict[str, Any]
    reference_ir_sha256: str
    source_namespace: str = "TrackC"


@dataclass(frozen=True)
class TrackCDataset:
    path: Path
    file_sha256: str
    schema_version: str
    dataset_name: str
    source: dict[str, Any]
    design: dict[str, Any]
    problems: tuple[TrackCProblem, ...]
    evaluation_status: str = EVALUATION_STATUS

    @classmethod
    def load(cls, path: Path | str) -> "TrackCDataset":
        dataset_path = Path(path).resolve()
        payload = dataset_path.read_bytes()
        raw = json.loads(payload)
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported Track C dataset schema")
        problems = []
        for record in raw.get("problems", []):
            question = record.get("question")
            reference_ir = record.get("reference_ir")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("Track C question must be non-empty")
            if record.get("question_sha256") != hashlib.sha256(
                question.encode("utf-8")
            ).hexdigest():
                raise ValueError(f"Question hash mismatch for {record.get('problem_id')}")
            if record.get("reference_ir_sha256") != _sha256_json(reference_ir):
                raise ValueError(f"Reference IR hash mismatch for {record.get('problem_id')}")
            problems.append(
                TrackCProblem(
                    problem_id=str(record["problem_id"]),
                    source_id=int(record["source_id"]),
                    family=str(record["family"]),
                    question=question,
                    question_sha256=record["question_sha256"],
                    reference_optimal_value=record.get("reference_optimal_value"),
                    self_containment_status=str(record["self_containment_status"]),
                    pool=str(record["pool"]),
                    base_instance_id=str(record["base_instance_id"]),
                    reference_ir=reference_ir,
                    reference_ir_sha256=record["reference_ir_sha256"],
                )
            )
        counts = Counter(problem.pool for problem in problems)
        if dict(counts) != EXPECTED_POOL_COUNTS:
            raise ValueError(f"Unexpected Track C pool counts: {dict(counts)}")
        family_pool_counts = Counter((problem.family, problem.pool) for problem in problems)
        for family in FAMILIES:
            if family_pool_counts[(family, "pilot")] != 1:
                raise ValueError(f"Pilot must contain one {family} problem")
            if family_pool_counts[(family, "test")] != 4:
                raise ValueError(f"Test must contain four {family} problems")
        if len({problem.problem_id for problem in problems}) != len(problems):
            raise ValueError("Duplicate Track C problem id")
        return cls(
            path=dataset_path,
            file_sha256=hashlib.sha256(payload).hexdigest(),
            schema_version=raw["schema_version"],
            dataset_name=str(raw["dataset_name"]),
            source=dict(raw["source"]),
            design=dict(raw["design"]),
            problems=tuple(problems),
        )

    def select(
        self,
        statuses: Iterable[str] = ("pass",),
        source_ids: Sequence[int] | None = None,
        pools: Iterable[str] = ("test",),
    ) -> tuple[TrackCProblem, ...]:
        wanted_statuses = set(statuses)
        wanted_pools = set(pools)
        wanted_ids = set(source_ids) if source_ids is not None else None
        selected = tuple(
            problem
            for problem in self.problems
            if problem.self_containment_status in wanted_statuses
            and problem.pool in wanted_pools
            and (wanted_ids is None or problem.source_id in wanted_ids)
        )
        if wanted_ids is not None and {p.source_id for p in selected} != wanted_ids:
            raise ValueError("Requested Track C source ids are missing from the selected pool")
        return selected
