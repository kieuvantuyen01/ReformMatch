"""Natural-language problem statements for Track C (equiceval_v3.tex §8.3).

The target document requires real LLM outputs over at least 40 problems from
multiple families, each with a reference formulation so the independent oracle
can label candidates.  We render statements from the deterministic parametric
instances (``src.benchmark.parametric_instances``) instead of collecting
unverified external text: the reference IR and its recorded feasible point then
remain the authoritative ground truth.

The statement pins the decision-variable names to the reference IR names, as the
experiment plan requires, and describes the data and rules in prose so the LLM
still has to build the model itself.
"""
from __future__ import annotations

from typing import Dict, List

from src.equiceval.canonical_ir import CanonicalIR


def _num(value) -> str:
    if value is None:
        return "inf"
    if isinstance(value, float):
        if value == float("inf"):
            return "+inf"
        if value == float("-inf"):
            return "-inf"
        if value.is_integer():
            return str(int(value))
        return f"{value:g}"
    return str(value)


def _bounds(var) -> str:
    return f"{_num(var.lower_bound)} <= {var.name} <= {_num(var.upper_bound)}"


def _variable_block(ir: CanonicalIR) -> str:
    lines = ["Decision variables (use exactly these names and types):"]
    for name, var in ir.variables.items():
        lines.append(f"  - {name}: {var.var_type} [{_bounds(var)}]")
    return "\n".join(lines)


def _objective_line(ir: CanonicalIR) -> str:
    terms = " + ".join(
        f"{_num(coeff)}*{name}" for name, coeff in ir.objective_coeffs.items()
    ) or "0"
    constant = ir.objective_constant
    if constant:
        terms += f" + {_num(constant)}"
    direction = "minimize" if ir.objective_sense == "minimize" else "maximize"
    return f"Objective: {direction} {terms}."


def _render_knapsack(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    items = list(p["weights"])
    table = "\n".join(
        f"  - {name}: value {_num(p['values'][name])}, weight {_num(p['weights'][name])}"
        for name in items
    )
    return (
        "A firm must choose which items to pack. Each item can be selected at "
        "most once and the total weight must not exceed the knapsack capacity. "
        "Selecting an item contributes its value.\n\n"
        f"Items:\n{table}\n\nKnapsack capacity: {_num(p['capacity'])}.\n\n"
        f"{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_aircraft_assignment(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    seats = {k: v for k, v in p["seats"].items()}
    costs = p["costs"]
    demands = p["demands"]
    rows = []
    for name in ir.variables:
        aircraft = name[1]
        route = name[2]
        rows.append(
            f"  - {name}: aircraft {aircraft} on route {route}, seats "
            f"{_num(seats.get(f'{aircraft},{route}'))}, cost {_num(costs.get(name))}"
        )
    demand_text = "; ".join(f"route {r} needs at least {_num(d)} seats"
                            for r, d in demands.items())
    return (
        "An airline assigns aircraft to routes. Each aircraft-route pair is a "
        "binary decision. Each aircraft can fly at most two assignments in "
        "total. Every route must receive at least its required seat capacity.\n\n"
        f"Options:\n" + "\n".join(rows) + "\n\n"
        f"Route requirements: {demand_text}.\n\n"
        f"{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_diet(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    content = p["content"]
    limits = p["limits"]
    costs = p["costs"]
    foods = [name for name in ir.variables]
    header = "Foods (continuous servings): " + ", ".join(foods) + "."
    cost_row = ", ".join(f"{food} costs {_num(costs[food])}" for food in foods)
    nutrient_rows = []
    for nutrient, values in content.items():
        composition = ", ".join(f"{food}: {_num(values[food])}" for food in foods)
        bounds = limits[nutrient]
        nutrient_rows.append(
            f"  - {nutrient}: {composition}; intake between "
            f"{_num(bounds['min'])} and {_num(bounds['max'])}"
        )
    return (
        "A diet must be composed from the available foods. Each food yields a "
        "fixed amount of each nutrient per serving. The total intake of every "
        "nutrient must stay within its allowed band.\n\n"
        f"{header}\nCosts: {cost_row}.\n\nNutrients:\n" + "\n".join(nutrient_rows)
        + f"\n\n{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_aircraft_landing(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    targets = p["targets"]
    penalties = p["penalties"]
    separation = p["separation"]
    big_m = p["big_m"]
    target_row = ", ".join(f"{name}: {_num(targets[name])}" for name in targets)
    penalty_row = ", ".join(f"{name}: {_num(penalties[name])}" for name in penalties)
    sep_row = ", ".join(f"({pair}): {_num(value)}" for pair, value in separation.items())
    return (
        "An air-traffic controller schedules three landing times. Aircraft i has "
        "a planned landing time x_i and deviations are penalised by earliness e_i "
        "and lateness l_i, both non-negative, with l_i - e_i = x_i - target_i. "
        "Pairwise separation requires enough time between two aircraft, enforced "
        "with the binary order variables z_ij (z_ij + z_ji = 1) and a big-M "
        "disjunction.\n\n"
        f"Target landing times: {target_row}.\n"
        f"Earliness/lateness penalties: {penalty_row}.\n"
        f"Required separations: {sep_row}.\n"
        f"Big-M constant: {_num(big_m)}.\n\n"
        f"{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_transportation(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    supplies = p["supplies"]
    demands = p["demands"]
    costs = p["costs"]
    supply_row = ", ".join(f"source {s}: {_num(v)}" for s, v in supplies.items())
    demand_row = ", ".join(f"destination {d}: {_num(v)}" for d, v in demands.items())
    cost_rows = []
    for name in ir.variables:
        source = name[1]
        destination = name[2]
        cost_rows.append(
            f"  - {name}: source {source} -> destination {destination}, cost {_num(costs[name])}"
        )
    return (
        "A company ships a homogeneous good from sources to destinations. Each "
        "source has a supply limit and each destination a demand that must be "
        "met. Shipping along a lane has a unit cost.\n\n"
        f"Supplies: {supply_row}.\nDemands: {demand_row}.\n"
        "Shipping lanes and unit costs:\n" + "\n".join(cost_rows)
        + f"\n\n{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_production(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    usage = p["usage"]
    capacities = p["capacities"]
    profits = p["profits"]
    products = list(ir.variables)
    profit_row = ", ".join(f"{product}: {_num(profits[product])}" for product in products)
    resource_rows = []
    for resource, values in usage.items():
        composition = ", ".join(f"{product}: {_num(values[product])}" for product in products)
        resource_rows.append(
            f"  - {resource}: usage per unit ({composition}); capacity "
            f"{_num(capacities[resource])}"
        )
    return (
        "A factory chooses production quantities of several products to maximise "
        "profit. Each product consumes resources according to fixed usage rates, "
        "and every resource has a finite capacity.\n\n"
        f"Unit profits: {profit_row}.\n\nResources:\n" + "\n".join(resource_rows)
        + f"\n\n{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_set_covering(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    incidence = p["incidence"]
    costs = p["costs"]
    cover_rows = []
    for element, sets in incidence.items():
        cover_rows.append(f"  - element {element} is covered by {', '.join(sets)}")
    cost_row = ", ".join(f"{name}: {_num(costs[name])}" for name in ir.variables)
    return (
        "A service provider selects which sets to open so that every element is "
        "covered by at least one selected set, minimising total opening cost.\n\n"
        f"Set costs: {cost_row}.\n\nCoverage:\n" + "\n".join(cover_rows)
        + f"\n\n{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_scheduling(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    processing = p["processing_times"]
    big_m = p["big_m"]
    proc_row = ", ".join(f"{name}: {_num(value)}" for name, value in processing.items())
    return (
        "A two-job, two-machine flow shop minimises the makespan C. Job i starts "
        "on machine j at s_ij, and machine 1 must finish before machine 2 starts "
        "for the same job (technology constraints). Two jobs cannot overlap on a "
        "machine, encoded with the binary ordering variables z1 and z2 and a "
        "big-M disjunction. C is at least each job's completion time.\n\n"
        f"Processing times: {proc_row}.\nBig-M constant: {_num(big_m)}.\n\n"
        f"{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_facility_location(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    opening = p["opening_costs"]
    assignment = p["assignment_costs"]
    facilities = sorted({name for name in ir.variables if name.startswith("f")})
    customers = sorted({name[1] for name in ir.variables if name.startswith("x")})
    open_row = ", ".join(f"{name}: {_num(opening[name])}" for name in facilities)
    assign_rows = []
    for name in ir.variables:
        if name.startswith("x"):
            assign_rows.append(
                f"  - {name}: customer {name[1]} served by facility {name[2]}, "
                f"cost {_num(assignment.get(name))}"
            )
    return (
        "An uncapacitated facility-location problem opens facilities and assigns "
        "each customer to exactly one open facility, minimising opening and "
        "assignment costs. A customer may only be assigned to a facility that is "
        "open.\n\n"
        f"Facility opening: {open_row}.\n"
        f"Customers: {', '.join(customers)}.\n"
        "Assignment costs:\n" + "\n".join(assign_rows)
        + f"\n\n{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


def _render_portfolio(ir: CanonicalIR) -> str:
    p = ir.metadata["parameters"]
    returns = p["returns"]
    risks = p["risk_scores"]
    maximum = p["maximum_weights"]
    risk_limit = p["risk_limit"]
    rows = []
    for name in ir.variables:
        rows.append(
            f"  - {name}: expected return {_num(returns[name])}, risk score "
            f"{_num(risks[name])}, maximum weight {_num(maximum[name])}"
        )
    return (
        "An investor allocates a unit budget across assets to maximise expected "
        "return. Weights are non-negative, sum to one, respect a per-asset cap, "
        "and the weighted linear risk score must not exceed the risk limit.\n\n"
        f"Risk limit: {_num(risk_limit)}.\n\nAssets:\n" + "\n".join(rows)
        + f"\n\n{_variable_block(ir)}\n\n{_objective_line(ir)}"
    )


_RENDERERS = {
    "Knapsack": _render_knapsack,
    "AircraftAssignment": _render_aircraft_assignment,
    "Diet": _render_diet,
    "AircraftLanding": _render_aircraft_landing,
    "Transportation": _render_transportation,
    "ProductionPlanning": _render_production,
    "SetCovering": _render_set_covering,
    "SchedulingMakespan": _render_scheduling,
    "FacilityLocation": _render_facility_location,
    "PortfolioOptimization": _render_portfolio,
}


def render_problem_text(family: str, reference: CanonicalIR) -> str:
    """Render one base instance as a natural-language problem statement."""
    if family not in _RENDERERS:
        raise ValueError(f"No Track C renderer for family {family!r}")
    return _RENDERERS[family](reference)
