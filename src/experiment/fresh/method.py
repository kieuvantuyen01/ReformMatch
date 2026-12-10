"""Seven component ablations; G0 uses the unchanged v3 grammar implementation.

G0/P0 assembles the pinned existing grammar/compiler/checker. The historical
full Core launcher (with its own shortcuts) is a separate regression run.
No gold labels or supplied maps enter discovery.
"""
from dataclasses import replace
from fractions import Fraction as Q
from itertools import combinations, product, zip_longest
from time import perf_counter

from src.benchmark.verified_evaluation import ir_from_dict
from src.equiceval.mapping_synthesis import GraphCandidateGenerator, RelationalMappingGrammar
from src.equiceval.llm_mapping import MappingProposal, compile_mapping_proposal, _solve_full_column_rank
from src.equiceval.mapping_config import MappingConfig
from src.equiceval.replay import digest
from src.experiment.adapters.common import Pair
from src.experiment.adapters.equiceval_adapter import EquiCEvalAdapter
from src.utils.solver_wrapper import QueryBudget
from .exact import produce, replay, validate_map, Incomplete, expression, point_is_feasible
from .config import CORE, LLM_METHODS, protocol, fingerprint, grammar_fingerprint
from .results import result as new_result, accept, abstain

COEFFICIENTS = (Q(-2), Q(-1), Q(-1, 2), Q(1, 2), Q(1), Q(2))
VARIANTS = CORE


def _oriented_proposals(ref, cand, grammar, graph_order, budget, max_hypotheses=50000, settings=None):
    """A common, finite atom set. Only enumeration order changes in ablations.

G1 includes every G0 option plus weighted atoms with overlap. G0 options are
generated with their original graph scores even in the fixed-order arm, then
sorted lexically: disabling graph must not change membership of the grammar.
"""
    config = protocol(settings)
    coefficients = tuple(Q(a) for a in config["g1"]["coefficients"])
    atom_count = 0
    generator = GraphCandidateGenerator(3, 0)
    base = RelationalMappingGrammar(3, 0, max_hypotheses)
    candidates = generator.generate(ref, cand)
    opts = base.options(ref, cand, candidates)
    names = [n for n in sorted(cand.variables) if not base._may_project_without_mapping(cand, n)
             or cand.objective_coeffs.get(n, 0)]
    options = {}
    for n in names:
        atoms = [(o.expression, o.allow_overlap, o.score) for o in opts.get(n, [])]
        atom_count += len(atoms)
        if atom_count > config["resources"]["max_atoms"]:
            raise Incomplete("grammar_atom_limit")
        if grammar == "G1":
            from src.equiceval.canonical_ir import AffineExpression
            pool = [e.reference for e in candidates.get(n, [])]
            scores = {e.reference: e.score for e in candidates.get(n, [])}
            if config.get("search", {}).get("schedule") == "staged":
                discrete = cand.variables[n].var_type.lower() in {"integer", "int", "binary", "bin"}
                pool = [v for v, spec in ref.variables.items()
                        if (spec.var_type.lower() in {"integer", "int", "binary", "bin"}) == discrete]
                scores = {v: scores.get(v, 0) for v in pool}
            for size in range(1, min(config["g1"]["support"], len(pool))+1):
                for support in combinations(sorted(pool), size):
                    for weights in product(coefficients, repeat=size):
                        if budget.remaining <= 0:
                            raise Incomplete("grammar_construction_time_limit")
                        atom_count += 1
                        if atom_count > config["resources"]["max_atoms"]:
                            raise Incomplete("grammar_atom_limit")
                        score = sum(scores[v] for v in support)/size - size - sum(abs(a-1) for a in weights)/10
                        atoms.append((AffineExpression(dict(zip(support, weights)), Q(0)), True, score))
        dedup = {}
        for e, overlap, score in atoms:
            key = digest({"coeffs": e.coeffs, "constant": e.constant})
            old = dedup.get(key)
            if old is None or overlap and not old[1]:
                dedup[key] = (e, overlap, score)
        options[n] = sorted(dedup.values(), key=lambda t: ((-t[2],) if graph_order else ()) +
                            (tuple(sorted(t[0].coeffs.items())), t[0].constant))
    # Variable order is fixed in both arms. Graph only orders each atom pool.
    names.sort(key=lambda n: (len(options[n]), n))
    def visit(i, used, chosen):
        if budget.remaining <= 0:
            raise Incomplete("mapping_time_limit")
        if i == len(names):
            yield {"direction": "candidate_from_reference", "expressions": chosen}
            return
        n = names[i]
        for e, overlap, _ in options[n]:
            support = set(e.coeffs)
            if not overlap and support & used:
                continue
            encoded = {"coeffs": {v: str(a) for v, a in e.coeffs.items()}, "constant": str(e.constant)}
            yield from visit(i+1, used if overlap else used | support, {**chosen, n: encoded})
    for i, mapping in enumerate(visit(0, set(), {})):
        if i >= max_hypotheses:
            raise Incomplete("hypothesis_limit")
        yield mapping


def proposals(ref, cand, grammar, graph_order, budget, max_hypotheses=None, settings=None):
    config = protocol(settings)
    max_hypotheses = max_hypotheses if max_hypotheses is not None else config["resources"]["max_hypotheses"]
    if grammar == "G1" and config["version"] == "equiceval-fresh-study-v5":
        from .search_v5 import proposals as v5_proposals
        yield from v5_proposals(ref, cand, graph_order, budget, max_hypotheses, config, _legacy_proposals)
        return
    if grammar == "G1" and config.get("search", {}).get("schedule") == "staged":
        from .search import staged_proposals
        yield from staged_proposals(ref, cand, graph_order, budget, max_hypotheses, config,
                                    _legacy_proposals)
        return
    yield from _legacy_proposals(ref, cand, grammar, graph_order, budget, max_hypotheses, config)


def _legacy_proposals(ref, cand, grammar, graph_order, budget, max_hypotheses, config):
    reverse = _oriented_proposals(ref, cand, grammar, graph_order, budget, max_hypotheses, config)
    if grammar == "G0":
        yield from reverse
        return
    forward = _oriented_proposals(cand, ref, grammar, graph_order, budget, max_hypotheses, config)
    count = 0
    for pair in zip_longest(reverse, forward):
        for index, mapping in enumerate(pair):
            if mapping is None:
                continue
            if index:
                if set(mapping["expressions"]) != set(ref.variables):
                    continue
                mapping = {**mapping, "direction": "reference_from_candidate"}
            if count >= max_hypotheses:
                raise Incomplete("hypothesis_limit")
            count += 1
            yield mapping


def p0_expressions(reference, candidate, mapping):
    from .exact import validate_input
    ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
    validate_input(ref)
    validate_input(cand)
    validate_map(ref, cand, mapping)
    expressions = mapping["expressions"]
    if mapping["direction"] == "reference_from_candidate":
        used = {n for e in expressions.values() for n, a in e["coeffs"].items() if Q(str(a))}
        proposal = MappingProposal(1, ("sparse-affine",), expressions, tuple(sorted(set(cand.variables)-used)))
        compiled = compile_mapping_proposal(proposal, ref, cand)
        if not compiled.certificate.is_verified or not compiled.exact_candidate_from_reference:
            raise Incomplete("p0_mapping_not_compilable")
        expressions = compiled.exact_candidate_from_reference
    if not expressions:
        raise Incomplete("p0_mapping_missing")
    return expressions


def p0_profile(legacy_proof):
    # P0 remains a feasibility/objective-affine baseline. Its historical
    # optimality annotations are not independent v2 value/argmin evidence.
    old = legacy_proof or {}
    diagnostic = old.get("diagnostic") or {}
    objective = diagnostic.get("objective_alignment_evidence") or {}
    return {"feasible_projected": "true" if old.get("verdict") == "certified" else "unknown",
            "objective_affine": "true" if old.get("verdict") == "certified" else
                "false" if objective.get("status") == "disproved" else "unknown",
            "optimal_value": "unknown", "optimizer_set": "unknown"}


def p0(reference, candidate, mapping, seconds, max_hypotheses=50000):
    """Reuse the pinned compiler/verifier for exactly the supplied map."""
    expressions = p0_expressions(reference, candidate, mapping)
    config = MappingConfig(max_hypotheses=max_hypotheses, solver_timeout_seconds=seconds)
    pair = Pair("provided", None, reference, candidate, None, "feasible_set_and_objective_affine", expressions)
    result = EquiCEvalAdapter(mapping_config=config, mode="early_stop", run_precheck=False,
                             diagnostic_components=False).score(pair)
    d = result.diagnostics
    profile = p0_profile(d.get("proof"))
    return {"version": "fresh-p0-wrapper-v1", "kind": "p0", "mapping": mapping,
            "verdict": d["verdict"] if d["verdict"] in {"certified", "disproved"} else "unknown",
            "profile": profile, "legacy_proof": d.get("proof"),
            "legacy_pair": {"provided_substitutions": expressions},
            "solver_calls": result.cost.get("solver_calls", 0),
            "checked": d.get("replay_status") == "checked_in_process"}


def replay_any(reference, candidate, proof):
    from .verification import replay_proof
    return replay_proof(reference, candidate, proof)


def witness_prunes(ref, cand, mapping, bank):
    for source, point in bank:
        try:
            if source == "reference":
                if mapping["direction"] == "candidate_from_reference":
                    if set(mapping["expressions"]) != set(cand.variables):
                        continue  # cannot fix an existential variable to refute it
                    y = {n: expression(e, point) for n, e in mapping["expressions"].items()}
                else:
                    rn, cn = sorted(ref.variables), sorted(cand.variables)
                    matrix = [[Q(str(mapping["expressions"][n]["coeffs"].get(v, 0))) for v in cn] for n in rn]
                    rhs = [point[n]-Q(str(mapping["expressions"][n].get("constant", 0))) for n in rn]
                    y = dict(zip(cn, _solve_full_column_rank(matrix, rhs)))
                if not point_is_feasible(cand, y, snap=False, tolerance=0):
                    return True
            elif source == "candidate" and mapping["direction"] == "reference_from_candidate":
                x = {n: expression(e, point) for n, e in mapping["expressions"].items()}
                if not point_is_feasible(ref, x, snap=False, tolerance=0):
                    return True
        except (ValueError, KeyError):
            continue
    return False


def evaluate(record, method, *, task="discovery", seconds=30, settings=None, study=None, providers=None, phase="main"):
    config = protocol(settings)
    if method in LLM_METHODS:
        from .hybrid import evaluate as hybrid_evaluate
        return hybrid_evaluate(record, method, seconds=seconds, settings=config, study=study, providers=providers, phase=phase)
    if task not in {"supplied", "discovery"}:
        raise ValueError("Unknown evaluation task")
    grammar, projection, graph, feedback = VARIANTS[method]
    reference, candidate = record["reference_ir"], record["candidate_ir"]
    result = new_result(record, method, task)
    result.update(grammar=grammar, projection=projection, grammar_hash=grammar_fingerprint(config, grammar),
                  protocol_sha256=fingerprint(config))
    if candidate is None:
        return abstain(result, record.get("collection_status", "candidate_absent"), "absent")
    if task == "supplied" and not record.get("supplied_mapping"):
        return abstain(result, "supplied_mapping_missing", "unsupported")
    ref, cand = ir_from_dict(reference), ir_from_dict(candidate)
    started, budget = perf_counter(), QueryBudget(seconds)
    result["reason"] = "search_exhausted_without_certificate"
    bank, legacy_calls = [], 0
    from .verification import verify
    from .exact import prescreen, validate_input
    try:
        validate_input(ref)
        validate_input(cand)
    except (ValueError, TypeError) as exc:
        return abstain(result, str(exc), "unsupported")
    if config["prescreen"]["enabled"]:
        pre_budget = QueryBudget(min(config["prescreen"]["max_seconds"], seconds*config["prescreen"]["budget_fraction"]))
        proof = prescreen(reference, candidate, pre_budget, config["projection_limits"])
        budget.calls.extend(pre_budget.calls)
        if proof and replay_any(reference, candidate, proof) and budget.remaining > 0:
            result["scope"] = "global_emptiness_mismatch"
            accept(result, proof, perf_counter()-started)
            result.update(elapsed_seconds=perf_counter()-started, solver_calls=len(budget.calls))
            return result
    try:
        maps = [record["supplied_mapping"]] if task == "supplied" else proposals(ref, cand, grammar, graph, budget, settings=config)
        for mapping in maps:
            if budget.remaining <= 0:
                raise Incomplete("pair_time_limit")
            result["hypotheses"] += 1
            try:
                validate_map(ref, cand, mapping)
                if feedback and witness_prunes(ref, cand, mapping, bank):
                    result["pruned"] += 1
                    continue
                phase = getattr(budget, 'proposal_phase', None)
                if phase is not None and phase.remaining <= 0:
                    continue
                result["verifier_calls"] += 1
                verification_budget = QueryBudget(min(budget.remaining, phase.remaining)) if phase is not None else budget
                try:
                    proof = verify(reference, candidate, mapping, verification_budget, projection=projection, settings=config)
                finally:
                    if verification_budget is not budget:
                        budget.calls.extend(verification_budget.calls)
                legacy_calls += proof.get("solver_calls", 0)
                if proof["verdict"] in {"certified", "disproved"}:
                    if not replay_any(reference, candidate, proof):
                        raise RuntimeError("fresh_evidence_replay_failed")
                    if proof["verdict"] == "certified" or task == "supplied":
                        accept(result, proof, perf_counter()-started)
                        break
                if feedback:
                    for name, ob in proof.get("obligations", {}).items():
                        if ob["status"] == "false" and name in {"backward", "candidate_image"}:
                            prefix, source = ("r:", "reference") if name == "backward" else ("c:", "candidate")
                            if len(bank) < config["resources"]["max_counterexamples"]:
                                bank.append((source, {n[len(prefix):]: Q(v) for n, v in ob["point"].items()}))
            except (Incomplete, ValueError) as exc:
                result["reason"] = str(exc)
    except Incomplete as exc:
        result["reason"] = str(exc)
    if budget.remaining <= 0:
        abstain(result, "pair_time_limit")
    result.update(elapsed_seconds=perf_counter()-started, solver_calls=len(budget.calls)+legacy_calls, counterexamples=len(bank))
    return result
