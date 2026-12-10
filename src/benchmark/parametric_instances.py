"""Deterministic, family-specific LP/MILP instance generation for paper benchmarks.

Each generated model is a new *base instance*: its costs, capacities, demands, or
processing times are sampled from a recorded seed.  This differs from an
equivalent reformulation, which keeps the same mathematical problem and merely
changes its representation.

The generators also store one feasible point.  That point is not accepted as a
label on trust: the certification stage replays it with exact rational
arithmetic whenever it is proposed as a counterexample.
"""
from __future__ import annotations

import random
from math import isfinite
from typing import Callable, Dict, Tuple

from src.equiceval.canonical_ir import CanonicalConstraint, CanonicalIR, CanonicalVariable


FAMILIES = (
    "AircraftAssignment",
    "AircraftLanding",
    "Diet",
    "FacilityLocation",
    "Knapsack",
    "PortfolioOptimization",
    "ProductionPlanning",
    "SchedulingMakespan",
    "SetCovering",
    "Transportation",
)


def _var(name: str, kind: str, lower: float = 0.0, upper: float = float("inf"),
         role: str = "", unit: str = "") -> CanonicalVariable:
    return CanonicalVariable(
        name=name,
        var_type=kind,
        lower_bound=lower,
        upper_bound=upper,
        semantic_role=role,
        requirement_id=f"param_{name}",
        unit=unit,
    )


def _leq(name: str, coeffs: Dict[str, float], rhs: float) -> CanonicalConstraint:
    return CanonicalConstraint(name, coeffs, -float(rhs), "<=")


def _geq(name: str, coeffs: Dict[str, float], rhs: float) -> CanonicalConstraint:
    return CanonicalConstraint(
        name, {key: -value for key, value in coeffs.items()}, float(rhs), "<="
    )


def _eq(name: str, coeffs: Dict[str, float], rhs: float) -> CanonicalConstraint:
    return CanonicalConstraint(name, coeffs, -float(rhs), "==")


def _metadata(family: str, instance_id: str, seed: int, witness: Dict[str, float],
              parameters: Dict) -> Dict:
    return {
        "family": family,
        "base_instance_id": instance_id,
        "instance_seed": seed,
        "generation": "family_specific_parametric_v1",
        "known_feasible_point": witness,
        "parameters": parameters,
    }


def _knapsack(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    names = [f"x{i}" for i in range(1, 6)]
    weights = {name: rng.randint(2, 12) for name in names}
    values = {name: rng.randint(8, 35) for name in names}
    chosen = set(rng.sample(names, 2))
    witness = {name: float(name in chosen) for name in names}
    selected_weight = sum(weights[name] for name in chosen)
    capacity = min(sum(weights.values()) - 1, selected_weight + rng.randint(0, 5))
    return CanonicalIR(
        instance_id,
        {name: _var(name, "binary", 0, 1, f"select_{name}") for name in names},
        [_leq("capacity", weights, capacity)],
        "maximize",
        values,
        metadata=_metadata("Knapsack", instance_id, seed, witness, {
            "weights": weights, "values": values, "capacity": capacity,
        }),
    )


def _aircraft_assignment(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    names = [f"x{aircraft}{route}" for aircraft in range(1, 4) for route in range(1, 3)]
    seats = {(a, r): rng.randint(35, 90) for a in range(1, 4) for r in range(1, 3)}
    costs = {f"x{a}{r}": rng.randint(80, 320) for a in range(1, 4) for r in range(1, 3)}
    witness = {name: 1.0 for name in names}
    demands = {
        r: max(1, int(0.60 * sum(seats[a, r] for a in range(1, 4))))
        for r in range(1, 3)
    }
    constraints = [
        _leq(f"availability_{a}", {f"x{a}1": 1, f"x{a}2": 1}, 2)
        for a in range(1, 4)
    ]
    constraints.extend(
        _geq(
            f"demand_{r}",
            {f"x{a}{r}": seats[a, r] for a in range(1, 4)},
            demands[r],
        )
        for r in range(1, 3)
    )
    return CanonicalIR(
        instance_id,
        {name: _var(name, "binary", 0, 1, f"assign_{name}") for name in names},
        constraints,
        "minimize",
        costs,
        metadata=_metadata("AircraftAssignment", instance_id, seed, witness, {
            "seats": {f"{a},{r}": value for (a, r), value in seats.items()},
            "costs": costs,
            "demands": demands,
        }),
    )


def _diet(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    foods = [f"food{i}" for i in range(1, 4)]
    nutrients = [f"nutrient{i}" for i in range(1, 3)]
    amounts = {food: rng.randint(2, 6) for food in foods}
    witness = {food: float(value) for food, value in amounts.items()}
    content = {
        nutrient: {food: rng.randint(2, 12) for food in foods}
        for nutrient in nutrients
    }
    constraints = []
    limits = {}
    for nutrient in nutrients:
        intake = sum(content[nutrient][food] * amounts[food] for food in foods)
        low = max(1, int(0.70 * intake))
        high = int(1.35 * intake) + 1
        constraints.extend([
            _geq(f"{nutrient}_min", content[nutrient], low),
            _leq(f"{nutrient}_max", content[nutrient], high),
        ])
        limits[nutrient] = {"min": low, "max": high}
    costs = {food: rng.randint(10, 50) / 10 for food in foods}
    return CanonicalIR(
        instance_id,
        {food: _var(food, "continuous", 0, 10, f"amount_{food}", "serving")
         for food in foods},
        constraints,
        "minimize",
        costs,
        metadata=_metadata("Diet", instance_id, seed, witness, {
            "content": content, "limits": limits, "costs": costs,
        }),
    )


def _aircraft_landing(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    gap12, gap23 = rng.randint(3, 5), rng.randint(3, 5)
    landing = {"x1": float(rng.randint(3, 5))}
    landing["x2"] = landing["x1"] + gap12
    landing["x3"] = landing["x2"] + gap23
    targets = {f"x{i}": landing[f"x{i}"] + rng.choice([-1, 0, 1]) for i in range(1, 4)}
    witness: Dict[str, float] = dict(landing)
    for i in range(1, 4):
        delta = landing[f"x{i}"] - targets[f"x{i}"]
        witness[f"e{i}"] = max(0.0, -delta)
        witness[f"l{i}"] = max(0.0, delta)
    for left, right in ((1, 2), (1, 3), (2, 3)):
        witness[f"z{left}{right}"] = 0.0
        witness[f"z{right}{left}"] = 1.0

    big_m = 100.0
    separation = {(1, 2): 2.0, (1, 3): 3.0, (2, 3): 2.0}
    variables: Dict[str, CanonicalVariable] = {}
    for i in range(1, 4):
        x = landing[f"x{i}"]
        variables[f"x{i}"] = _var(f"x{i}", "continuous", max(0, x - 2), x + 2,
                                         f"landing_time_{i}", "minute")
        variables[f"e{i}"] = _var(f"e{i}", "continuous", 0, 10, f"earliness_{i}", "minute")
        variables[f"l{i}"] = _var(f"l{i}", "continuous", 0, 10, f"lateness_{i}", "minute")
    for left, right in ((1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)):
        name = f"z{left}{right}"
        variables[name] = _var(name, "binary", 0, 1, f"order_{left}_{right}")
    constraints = [
        _eq(f"landing_definition_{i}", {f"x{i}": 1, f"l{i}": -1, f"e{i}": 1},
            targets[f"x{i}"])
        for i in range(1, 4)
    ]
    for (left, right), sep in separation.items():
        constraints.extend([
            _geq(f"separation_{left}_{right}_a",
                 {f"x{left}": 1, f"x{right}": -1, f"z{left}{right}": -big_m},
                 -(big_m - sep)),
            _geq(f"separation_{left}_{right}_b",
                 {f"x{right}": 1, f"x{left}": -1, f"z{right}{left}": big_m}, sep),
            _eq(f"order_link_{left}_{right}",
                {f"z{left}{right}": 1, f"z{right}{left}": 1}, 1),
        ])
    objective = {}
    for i in range(1, 4):
        early = rng.randint(2, 10)
        objective[f"e{i}"] = early
        objective[f"l{i}"] = early + rng.randint(2, 10)
    return CanonicalIR(
        instance_id, variables, constraints, "minimize", objective,
        metadata=_metadata("AircraftLanding", instance_id, seed, witness, {
            "landing_witness": landing, "targets": targets, "separation": {
                f"{a},{b}": value for (a, b), value in separation.items()
            }, "big_m": big_m, "penalties": objective,
        }),
    )


def _transportation(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    demands = {destination: 2 * rng.randint(15, 45) for destination in range(1, 4)}
    flows = {
        f"x{source}{destination}": float(demands[destination] // 2)
        for source in range(1, 3) for destination in range(1, 4)
    }
    half_total = sum(demands.values()) / 2
    supplies = {source: half_total + rng.randint(2, 12) for source in range(1, 3)}
    costs = {name: rng.randint(1, 12) for name in flows}
    constraints = [
        _leq(f"supply_{source}",
             {f"x{source}{destination}": 1 for destination in range(1, 4)},
             supplies[source])
        for source in range(1, 3)
    ]
    constraints.extend(
        _geq(f"demand_{destination}",
             {f"x{source}{destination}": 1 for source in range(1, 3)},
             demands[destination])
        for destination in range(1, 4)
    )
    return CanonicalIR(
        instance_id,
        {name: _var(name, "continuous", 0, float("inf"), f"flow_{name}", "unit")
         for name in flows},
        constraints,
        "minimize",
        costs,
        metadata=_metadata("Transportation", instance_id, seed, flows, {
            "demands": demands, "supplies": supplies, "costs": costs,
        }),
    )


def _production(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    products = [f"p{i}" for i in range(1, 4)]
    resources = [f"resource{i}" for i in range(1, 4)]
    quantities = {product: rng.randint(3, 10) for product in products}
    witness = {product: float(value) for product, value in quantities.items()}
    usage = {
        resource: {product: rng.randint(1, 7) for product in products}
        for resource in resources
    }
    capacities = {
        resource: int(1.30 * sum(usage[resource][p] * quantities[p] for p in products)) + 1
        for resource in resources
    }
    profits = {product: rng.randint(10, 50) for product in products}
    return CanonicalIR(
        instance_id,
        {product: _var(product, "continuous", 0, float("inf"), f"quantity_{product}")
         for product in products},
        [_leq(resource, usage[resource], capacities[resource]) for resource in resources],
        "maximize",
        profits,
        metadata=_metadata("ProductionPlanning", instance_id, seed, witness, {
            "usage": usage, "capacities": capacities, "profits": profits,
        }),
    )


def _set_covering(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    sets = [f"y{i}" for i in range(1, 7)]
    incidence = {}
    for element in range(1, 7):
        covered = rng.sample(sets, rng.randint(2, 4))
        incidence[element] = covered
    witness = {name: 1.0 for name in sets}
    costs = {name: rng.randint(1, 12) for name in sets}
    return CanonicalIR(
        instance_id,
        {name: _var(name, "binary", 0, 1, f"choose_{name}") for name in sets},
        [_geq(f"cover_{element}", {name: 1 for name in covered}, 1)
         for element, covered in incidence.items()],
        "minimize",
        costs,
        metadata=_metadata("SetCovering", instance_id, seed, witness, {
            "incidence": incidence, "costs": costs,
        }),
    )


def _scheduling(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    processing = {f"p{job}{machine}": rng.randint(2, 7)
                  for job in range(1, 3) for machine in range(1, 3)}
    big_m = float(sum(processing.values()) + 10)
    p11, p12 = processing["p11"], processing["p12"]
    p21, p22 = processing["p21"], processing["p22"]
    witness = {
        "s11": 0.0,
        "s12": float(p11),
        "s21": float(p11),
        "s22": float(max(p11 + p21, p11 + p12)),
        "z1": 1.0,
        "z2": 1.0,
    }
    witness["C"] = max(
        witness["s11"] + p11, witness["s12"] + p12,
        witness["s21"] + p21, witness["s22"] + p22,
    )
    variables = {
        name: _var(name, "continuous", 0, big_m, f"start_{name}", "time")
        for name in ("s11", "s12", "s21", "s22")
    }
    variables.update({
        "z1": _var("z1", "binary", 0, 1, "order_machine_1"),
        "z2": _var("z2", "binary", 0, 1, "order_machine_2"),
        "C": _var("C", "continuous", 0, big_m, "makespan", "time"),
    })
    constraints = [
        _geq("makespan_11", {"C": 1, "s11": -1}, p11),
        _geq("makespan_12", {"C": 1, "s12": -1}, p12),
        _geq("makespan_21", {"C": 1, "s21": -1}, p21),
        _geq("makespan_22", {"C": 1, "s22": -1}, p22),
        _geq("technology_1", {"s12": 1, "s11": -1}, p11),
        _geq("technology_2", {"s22": 1, "s21": -1}, p21),
        _leq("no_overlap_1a", {"s11": 1, "s21": -1, "z1": big_m}, big_m - p11),
        _leq("no_overlap_1b", {"s21": 1, "s11": -1, "z1": -big_m}, -p21),
        _leq("no_overlap_2a", {"s12": 1, "s22": -1, "z2": big_m}, big_m - p12),
        _leq("no_overlap_2b", {"s22": 1, "s12": -1, "z2": -big_m}, -p22),
    ]
    return CanonicalIR(
        instance_id, variables, constraints, "minimize", {"C": 1},
        metadata=_metadata("SchedulingMakespan", instance_id, seed, witness, {
            "processing_times": processing, "big_m": big_m,
        }),
    )


def _facility_location(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    facilities = range(1, 4)
    customers = range(1, 5)
    variables = {f"f{facility}": _var(f"f{facility}", "binary", 0, 1,
                                                   f"open_facility_{facility}")
                 for facility in facilities}
    variables.update({
        f"x{customer}{facility}": _var(
            f"x{customer}{facility}", "binary", 0, 1,
            f"assign_customer_{customer}_facility_{facility}",
        )
        for customer in customers for facility in facilities
    })
    witness = {name: 0.0 for name in variables}
    witness["f1"] = 1.0
    for customer in customers:
        witness[f"x{customer}1"] = 1.0
    constraints = [
        _eq(f"serve_{customer}",
            {f"x{customer}{facility}": 1 for facility in facilities}, 1)
        for customer in customers
    ]
    constraints.extend(
        _leq(f"link_{facility}",
             {**{f"x{customer}{facility}": 1 for customer in customers},
              f"f{facility}": -len(customers)}, 0)
        for facility in facilities
    )
    opening = {f"f{facility}": rng.randint(8, 30) for facility in facilities}
    assignment = {f"x{customer}{facility}": rng.randint(1, 12)
                  for customer in customers for facility in facilities}
    objective = {**opening, **assignment}
    return CanonicalIR(
        instance_id, variables, constraints, "minimize", objective,
        metadata=_metadata("FacilityLocation", instance_id, seed, witness, {
            "opening_costs": opening, "assignment_costs": assignment,
        }),
    )


def _portfolio(rng: random.Random, instance_id: str, seed: int) -> CanonicalIR:
    assets = [f"w{i}" for i in range(1, 5)]
    witness = {asset: 0.25 for asset in assets}
    returns = {asset: rng.randint(5, 20) / 100 for asset in assets}
    risks = {asset: rng.randint(3, 18) / 100 for asset in assets}
    maximum = {asset: rng.choice([0.50, 0.60, 0.70]) for asset in assets}
    witness_risk = sum(risks[a] * witness[a] for a in assets)
    risk_limit = round(witness_risk + 0.02, 4)
    return CanonicalIR(
        instance_id,
        {asset: _var(asset, "continuous", 0, maximum[asset], f"weight_{asset}", "fraction")
         for asset in assets},
        [
            _eq("budget", {asset: 1 for asset in assets}, 1),
            _leq("risk_limit", risks, risk_limit),
        ],
        "maximize",
        returns,
        metadata=_metadata("PortfolioOptimization", instance_id, seed, witness, {
            "returns": returns, "risk_scores": risks,
            "maximum_weights": maximum, "risk_limit": risk_limit,
        }),
    )


_FACTORIES: Dict[str, Callable[[random.Random, str, int], CanonicalIR]] = {
    "AircraftAssignment": _aircraft_assignment,
    "AircraftLanding": _aircraft_landing,
    "Diet": _diet,
    "FacilityLocation": _facility_location,
    "Knapsack": _knapsack,
    "PortfolioOptimization": _portfolio,
    "ProductionPlanning": _production,
    "SchedulingMakespan": _scheduling,
    "SetCovering": _set_covering,
    "Transportation": _transportation,
}


def make_parametric_instance(family: str, instance_index: int, seed: int) -> CanonicalIR:
    """Return one deterministic base instance and its recorded feasible point."""
    if family not in _FACTORIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    if instance_index < 0:
        raise ValueError("instance_index must be non-negative")
    instance_seed = seed + FAMILIES.index(family) * 100_000 + instance_index
    instance_id = f"{family}_base_{instance_index + 1:03d}"
    return _FACTORIES[family](random.Random(instance_seed), instance_id, instance_seed)


def validate_known_feasible_point(ir: CanonicalIR, tolerance: float = 1e-9) -> Tuple[bool, str]:
    """Check the stored point directly, without calling a solver."""
    point = ir.metadata.get("known_feasible_point")
    if not isinstance(point, dict) or set(point) != set(ir.variables):
        return False, "known_feasible_point must assign every variable exactly once"
    for name, variable in ir.variables.items():
        value = point[name]
        if not isinstance(value, (int, float)) or not isfinite(float(value)):
            return False, f"{name} is not finite"
        if value < variable.lower_bound - tolerance or value > variable.upper_bound + tolerance:
            return False, f"{name} violates its bounds"
        if variable.var_type.lower() in ("integer", "int", "binary", "bin"):
            if abs(value - round(value)) > tolerance:
                return False, f"{name} violates integrality"
    for constraint in ir.constraints:
        value = sum(coefficient * point[name]
                    for name, coefficient in constraint.coeffs.items()) + constraint.constant
        if constraint.sense == "<=" and value > tolerance:
            return False, f"{constraint.name} is violated by {value}"
        if constraint.sense == ">=" and value < -tolerance:
            return False, f"{constraint.name} is violated by {value}"
        if constraint.sense == "==" and abs(value) > tolerance:
            return False, f"{constraint.name} is violated by {value}"
    return True, "verified"
