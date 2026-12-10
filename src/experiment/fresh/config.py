"""One validated protocol and method registry for the fresh v2 study."""
from copy import deepcopy
from fractions import Fraction
from math import isfinite
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "configs/equiceval_fresh_study_v2.json"
CORE = {
    "g0_p0": ("G0", "P0", True, True),
    "g1_p0": ("G1", "P0", True, True),
    "g0_p1": ("G0", "P1", True, True),
    "g1_p1_fixed_no_feedback": ("G1", "P1", False, False),
    "g1_p1_graph_no_feedback": ("G1", "P1", True, False),
    "g1_p1_fixed_feedback": ("G1", "P1", False, True),
    "g1_p1_graph_feedback": ("G1", "P1", True, True),
}
LLM_METHODS = {"llm_gpt_oss", "hybrid_gpt_oss", "hybrid_qwen", "hybrid_cascade"}
PROJECTION_MAX = {"continuous_aux": 4, "derived_rows": 20000, "integer_box_points": 4096}


def protocol(value=None):
    data = deepcopy(value) if value is not None else json.loads(PROTOCOL.read_text())
    if data.get("version") not in {"equiceval-fresh-study-v2", "equiceval-fresh-study-v3", "equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
        raise ValueError("Unsupported fresh protocol version")
    if data.get("version") in {"equiceval-fresh-study-v3", "equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
        search = data.get("search", {})
        if search.get("schedule") != "staged" or any(type(search.get(k)) is not int or search[k] <= 0
                for k in ("legacy_prefix_hypotheses", "frontier_limit")):
            raise ValueError("Invalid staged search limits")
    if data.get("version") in {"equiceval-fresh-study-v4", "equiceval-fresh-study-v5"}:
        from .recent_baselines import METHODS
        spec = data.get("independent", {})
        if (spec.get("dataset") != "Bench4Opt" or spec.get("test_bases") != 24
                or spec.get("development_bases") != 8 or set(data.get("supplementary_methods", [])) != METHODS):
            raise ValueError("Independent v4 design or method registry differs")
        if set(data["registered_methods"]) != set(CORE) | {"llm_gpt_oss", "hybrid_gpt_oss"}:
            raise ValueError("Optional methods require separate validation before registration")
        minimum = data["primary"].get("minimum_positive_bases_for_inference")
        if type(minimum) is not int or minimum < 2:
            raise ValueError("Paired inference requires at least two positive base clusters")
    if data.get("version") == "equiceval-fresh-study-v5":
        expected = {"llm_gpt_oss", "equivamap_proposals_p1", "sover_proposals_p1", "orsmt_mappings_p1", "sover_full_ir_linear_p1", "sover_affine_full_ir_p1"}
        if (len(data["primary"].get("controls", [])) != 6 or set(data["primary"]["controls"]) != expected
                or data["primary"].get("multiplicity") != "bonferroni" or data["primary"]["minimum_effect"] != .05
                or data["evaluation"]["max_development_rounds"] != 3 or data["evaluation"]["confirmation_attempts"] != 1
                or data["accounting"]["missing_usage"] != "bounded_unknown"):
            raise ValueError("V5 locked comparisons, stopping rule or accounting differ")
    for name in ("max_hypotheses", "max_atoms", "max_counterexamples", "memory_mb", "threads"):
        if type(data["resources"][name]) is not int or data["resources"][name] <= 0:
            raise ValueError("Invalid resource limit: " + name)
    if data["resources"]["threads"] != 1:
        raise ValueError("The study requires one solver thread")
    if not 1 <= data["g1"]["support"] <= 3 or not data["g1"]["coefficients"]:
        raise ValueError("Invalid finite grammar")
    coefficients = [Fraction(a) for a in data["g1"]["coefficients"]]
    if any(not a for a in coefficients) or len(set(coefficients)) != len(coefficients):
        raise ValueError("Grammar coefficients must be unique and nonzero")
    for key, maximum in PROJECTION_MAX.items():
        if type(data["projection_limits"][key]) is not int or not 0 < data["projection_limits"][key] <= maximum:
            raise ValueError("Projection limit exceeds the supported envelope")
    for name in ("total", "pilot", "main", "reserve"):
        value = data["budget_usd"][name]
        if type(value) not in {int, float} or not isfinite(value) or value <= 0:
            raise ValueError("Invalid LLM budget")
    phases = [data["hybrid"][key] for key in ("core_seconds", "llm_max_seconds", "verification_reserved_seconds")]
    if any(type(v) not in {int, float} or not isfinite(v) or v <= 0 for v in phases) or sum(phases) > data["resources"]["llm_comparison_seconds"]:
        raise ValueError("Invalid Hybrid phase allocation")
    if sum(data["budget_usd"][k] for k in ("pilot", "main", "reserve")) != data["budget_usd"]["total"]:
        raise ValueError("Budget phase limits do not sum to the total")
    methods = data["registered_methods"]
    if len(set(methods)) != len(methods) or set(methods) - (set(CORE) | LLM_METHODS):
        raise ValueError("Invalid registered methods")
    return data


def fingerprint(data=None):
    from src.equiceval.replay import digest
    return digest(protocol(data))


def grammar_fingerprint(data, grammar):
    from src.equiceval.replay import digest
    from .workflow import file_hash
    payload = {"version": "fresh-grammar-v5" if data["version"] == "equiceval-fresh-study-v5" else "fresh-grammar-v2", "grammar": grammar, "extension": data["g1"],
                   "search": data.get("search"),
                   "g0_source": file_hash(ROOT / "src/equiceval/mapping_synthesis.py"),
                   "search_source": file_hash(Path(__file__).with_name("method.py"))}
    if data["version"] == "equiceval-fresh-study-v5":
        payload["v5_search_source"] = file_hash(Path(__file__).with_name("search_v5.py"))
    return digest(payload)
