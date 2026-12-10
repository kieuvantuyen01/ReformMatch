"""V5 soundness, shared-verifier parity, bounded accounting and campaign gates."""
from copy import deepcopy
from fractions import Fraction as Q
import json
from pathlib import Path
import pytest

from src.experiment.fresh.config import ROOT, protocol
from src.experiment.fresh.design import model, variable, row
from src.experiment.fresh.exact import Incomplete
from src.experiment.fresh.exact_v5 import produce, replay
from src.experiment.fresh.verification import verify, replay_proof
from src.experiment.fresh.oracle import audit
from src.utils.solver_wrapper import QueryBudget


def settings():
    return protocol(json.loads((ROOT/"configs/equiceval_fresh_study_v5.json").read_text()))


def relation(expressions):
    return {"direction":"reference_from_candidate", "expressions":expressions}


def test_v5_equality_objective_needs_no_numerical_point_and_tamper_fails(monkeypatch):
    ref = model({"x":variable("continuous", "-inf", "inf")}, [], {"x":"5787252326741353/10000000000000"})
    cand = model({"y":variable("continuous", "-inf", "inf")}, [], {"y":"5787252326741353/5000000000000"}, constant=3)
    mapping = relation({"x":{"coeffs":{"y":"1"},"constant":"0"}})
    def no_solver(*a,**k):raise AssertionError("a solver is unnecessary")
    monkeypatch.setattr(QueryBudget,"solve",no_solver)
    proof = verify(ref,cand,mapping,QueryBudget(5),settings=settings())
    assert proof["verdict"]=="certified" and proof["objective"]["a"]=="1/2" and proof["objective"]["b"]=="-3/2"
    assert replay_proof(ref,cand,proof)
    bad=deepcopy(proof);key=next(iter(bad["objective"]["upper"]["weights"]));bad["objective"]["upper"]["weights"][key]="99"
    assert not replay(ref,cand,bad)


@pytest.mark.parametrize("reverse",[False,True])
def test_unbounded_integer_unimodular_proof_and_independent_oracle(reverse,monkeypatch):
    from src.experiment.fresh.data_v5 import transform
    ref=model({"a":variable("integer",0,"inf"),"b":variable("integer",0,"inf"),"c":variable("integer",0,"inf")},
              [row({"a":2,"b":-1},-3)],{"a":3,"b":7,"c":1})
    cand,_,mapping=transform(ref,"sparse_affine")
    if reverse:
        ref,cand=cand,ref;mapping={**mapping,"direction":"candidate_from_reference"}
    proof=produce(ref,cand,mapping,QueryBudget(10))
    assert proof["verdict"]=="certified" and proof["kind"]=="lattice_bijection"
    assert audit(ref,cand,mapping,5000)["label"] is True
    monkeypatch.setattr(QueryBudget,"solve",lambda *a,**k: (_ for _ in ()).throw(AssertionError("replay used solver")))
    assert replay(ref,cand,proof)
    bad=deepcopy(proof);bad["lattice"]["inverse"][0][0]="9"
    assert not replay(ref,cand,bad)
    assert proof["profile"]["optimal_value"]=="unknown"


def test_nonunimodular_integer_holes_are_not_relaxed_away():
    ref=model({"x":variable("integer",0,"inf")},[],{"x":1})
    cand=model({"y":variable("integer",0,"inf")},[],{"y":2})
    mapping=relation({"x":{"coeffs":{"y":"2"},"constant":"0"}})
    with pytest.raises(Incomplete):produce(ref,cand,mapping,QueryBudget(2))
    ref["variables"]["x"]["upper_bound"]="2";cand["variables"]["y"]["upper_bound"]="1"
    proof=produce(ref,cand,mapping,QueryBudget(2))
    assert proof["verdict"]=="disproved" and proof["kind"]=="finite_enumeration" and replay(ref,cand,proof)
    proof["reference_points"].pop()
    assert not replay(ref,cand,proof)


def test_finite_integer_hull_equivalence_keeps_enumeration_and_optimum_fields():
    ref=model({"x":variable("integer",0,1)},[],{"x":1})
    cand=model({"y":variable("integer",0,2)},[row({"y":2},-3)],{"y":1})
    mapping=relation({"x":{"coeffs":{"y":"1"},"constant":"0"}})
    proof=produce(ref,cand,mapping,QueryBudget(2))
    assert proof["verdict"]=="certified" and proof["kind"]=="finite_enumeration" and replay(ref,cand,proof)
    assert proof["profile"]["optimal_value"]==proof["profile"]["optimizer_set"]=="true"


def test_epigraph_still_does_not_certify_domain_objective():
    ref=model({"x":variable("continuous",0,1)},[],{"x":1})
    cand=model({"y":variable("continuous",0,1),"t":variable("continuous",0,2)},[row({"y":1,"t":-1})],{"t":1})
    mapping=relation({"x":{"coeffs":{"y":"1"},"constant":"0"}})
    proof=produce(ref,cand,mapping,QueryBudget(5))
    assert proof["verdict"]!="certified" and replay(ref,cand,proof)


def test_large_coordinate_search_certifies_before_weighted_atom_allocation():
    from src.experiment.fresh.method import evaluate
    ref=model({f"x{i}":variable("continuous",0,1) for i in range(36)},[],{f"x{i}":i+1 for i in range(36)})
    config=settings();config["resources"]["max_atoms"]=1
    result=evaluate({"record_id":"unlabelled","reference_ir":ref,"candidate_ir":ref},"g1_p1_graph_feedback",seconds=30,settings=config)
    assert result["verdict"]=="certified" and result["hypotheses"]==1 and result["replay_passed"]


def test_lazy_graph_fixed_candidate_membership_is_identical_on_complete_small_universe():
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.experiment.fresh.search_v5 import lazy_weighted
    config=settings();ref=ir_from_dict(model({"x":variable()},[],{"x":1}));cand=ir_from_dict(model({"y":variable()},[],{"y":1}))
    values=[{json.dumps(m,sort_keys=True) for m in lazy_weighted(ref,cand,g,QueryBudget(5),config)} for g in (False,True)]
    assert values[0]==values[1] and len(values[0])==12


def test_graph_ranking_keeps_full_two_coordinate_weighted_universe():
    from src.benchmark.verified_evaluation import ir_from_dict
    from src.experiment.fresh.search_v5 import lazy_weighted
    ref=ir_from_dict(model({"a":variable(),"b":variable()},[],{"a":1,"b":3}))
    cand=ir_from_dict(model({"u":variable(),"v":variable()},[],{"u":3,"v":1}))
    sets=[{json.dumps(m,sort_keys=True) for m in lazy_weighted(ref,cand,g,QueryBudget(15),settings())} for g in (False,True)]
    assert sets[0]==sets[1] and len(sets[0])==4608


def test_cost_intervals_never_manufacture_usage_and_consume_full_upper(tmp_path,monkeypatch):
    from src.experiment.fresh import collection
    from src.experiment.fresh.costs import close_bounds
    from src.experiment.fresh.workflow import write,read
    monkeypatch.setattr(collection,"protocol",settings)
    ledger={"requests":{"lost":{"phase":"pilot","status":"reserved","reserved_usd":".25","metadata":{}},
                        "ok":{"phase":"pilot","status":"settled","reserved_usd":".2","actual_usd":".1"}}}
    write(tmp_path/"budget.json",ledger)
    assert collection.budget_status(tmp_path)["reconciled"] is False
    close_bounds(tmp_path);status=collection.budget_status(tmp_path)
    assert status["reconciled"] and not status["usage_complete"] and Q(status["cost_upper_usd"])==Q(".35")
    assert read(tmp_path/"budget.json")==ledger
    bound=read(tmp_path/"cost_bounds.json");bound["requests"]["lost"]["upper_usd"]="0";write(tmp_path/"cost_bounds.json",bound)
    assert not collection.budget_status(tmp_path)["reconciled"]


def test_three_round_limit_cannot_be_reset_by_another_study_directory(tmp_path,monkeypatch):
    from src.experiment.fresh import campaign
    config=settings();config["evaluation"]["round_ledger"]=str(tmp_path/"rounds.json")
    monkeypatch.setattr(campaign,"protocol",lambda:config)
    for i in range(3):
        monkeypatch.setattr(campaign,"source_hash",lambda:str(i))
        assert campaign.register_round(tmp_path/f"study{i}")["round"]==i+1
        assert campaign.register_round(tmp_path/f"same_source{i}")["round"]==i+1
    monkeypatch.setattr(campaign,"source_hash",lambda:"fourth")
    with pytest.raises(ValueError,match="exhausted"):campaign.register_round(tmp_path/"new_directory")


def test_primary_family_requires_every_control_and_adjusts_confidence():
    from src.experiment.fresh.campaign import familywise_comparison
    config=settings();config["primary"]["bootstrap_repeats"]=100
    rs=[{"record_id":str(i),"ancestor_id":str(i),"family":"source","cohort":"natural","gold":{"discovery_positive":True}} for i in range(4)]
    decisions=[]
    for r in rs:
        for m in ["g1_p1_graph_feedback",*config["primary"]["controls"]]:
            decisions.append({"record_id":r["record_id"],"method":m,"task":"discovery","verdict":"certified" if m=="g1_p1_graph_feedback" else "unknown","replay_passed":True,"oracle_agreement":True})
    result=familywise_comparison(rs,decisions,config,cohorts=("natural",))
    assert result["clear_improvement"] and len(result["comparisons"])==6
    assert all(v["adjusted_confidence"]>0.99 for v in result["comparisons"].values())
    missing=[d for d in decisions if d["method"]!=config["primary"]["controls"][-1]]
    assert familywise_comparison(rs,missing,config,cohorts=("natural",))["status"]=="not_estimable"


def test_report_handles_not_estimable_without_fake_metric():
    from src.experiment.fresh.analysis import markdown_report
    assert "not estimable" in markdown_report({"split":"natural","task":"discovery","methods":{},"primary":{"status":"not_estimable"}})


def test_v5_freeze_does_not_bypass_real_reference_review(tmp_path,monkeypatch):
    from src.experiment.fresh import workflow
    from src.experiment.fresh.workflow import write
    monkeypatch.setattr(workflow,"protocol",settings)
    write(tmp_path/"natural_tasks.json",{"records":[{"ancestor_id":"a"}]})
    for i,name in [(1,"Sơn"),(2,"Hoàng")]:
        write(tmp_path/f"reference_reviewer{i}.json",[{"ancestor_id":"a","reviewer":name,"status":None}])
    write(tmp_path/"reference_adjudication.json",[])
    with pytest.raises(ValueError,match="pass/fail"):
        workflow.freeze(tmp_path,tmp_path/"absent_fixture.json")


def test_v5_expired_budget_and_invalid_infinity_are_not_certified():
    ref=model({"x":variable("continuous",0,1)},[],{"x":1})
    mapping=relation({"x":{"coeffs":{"x":"1"},"constant":"0"}})
    with pytest.raises(Incomplete,match="time_limit"):produce(ref,ref,mapping,QueryBudget(0))
    bad=deepcopy(ref);bad["variables"]["x"]["lower_bound"]="inf"
    with pytest.raises(Incomplete,match="infinite_bound"):produce(ref,bad,mapping,QueryBudget(1))


def test_test_task_cannot_be_reopened_by_output_path_or_method_subset(tmp_path):
    from src.experiment.fresh.campaign import register_confirmation
    register_confirmation(tmp_path,tmp_path/"first", "natural","discovery",["a","b"],120,1,0)
    register_confirmation(tmp_path,tmp_path/"first", "natural","discovery",["a","b"],120,1,0)
    with pytest.raises(ValueError,match="already dispatched"):
        register_confirmation(tmp_path,tmp_path/"again", "comparison","discovery",["a"],120,1,0)


def test_v5_bounded_runner_audits_and_resumes_identity(tmp_path,monkeypatch):
    from src.experiment.fresh import workflow,config,campaign
    cfg=settings();cfg["evaluation"]["round_ledger"]=str(tmp_path/"rounds.json")
    path=tmp_path/"protocol.json";workflow.write(path,cfg)
    monkeypatch.setattr(workflow,"PROTOCOL",path);monkeypatch.setattr(config,"PROTOCOL",path)
    monkeypatch.setattr(workflow,"verify_data",lambda *a:{})
    ref=model({"x":variable("integer",0,"inf")},[],{"x":1})
    record={"record_id":"external:identity","ancestor_id":"external","family":"external","cohort":"external",
            "reference_ir":ref,"candidate_ir":ref,"gold":{"discovery_positive":True}}
    study=tmp_path/"study";workflow.write(study/"development_identity.json",{"records":[record]})
    out=study/"run"
    first=workflow.run(study,out,split="development_identity",methods=["g1_p1_graph_feedback"],seconds=120)
    second=workflow.run(study,out,split="development_identity",methods=["g1_p1_graph_feedback"],seconds=120)
    assert first==second and first[0]["verdict"]=="certified" and first[0]["oracle_agreement"] is True
    assert len(workflow.read(tmp_path/"rounds.json")["rounds"])==1
    workflow.write(study/"natural_tasks.json",{"records":[]})
    workflow.write(study/"budget.json",{"requests":{}})
    workflow.analyze(study,out)
    original=(out/"summary.json").read_bytes()
    workflow.write(study/"freeze.json",{})
    workflow.write(study/"budget.json",{"requests":{"later":{"status":"settled","actual_usd":"1","reserved_usd":"1","phase":"main"}}})
    workflow.analyze(study,out)
    assert (out/"summary.json").read_bytes()==original
    assert (out/"reanalysis.json").exists()
    with pytest.raises(ValueError,match="immutable"):campaign.validate_development(study,[out])


def test_native_infinity_diagnostic_is_tagged_but_never_coerces_model_inputs(tmp_path):
    from src.experiment.fresh.workflow import serializable_decision,write,read
    native={"evidence_type":"native","verdict":"unknown","proof":None,"mapping":None,"native":{"objective":float("inf")}}
    safe=serializable_decision(native)
    write(tmp_path/"native.json",safe)
    assert read(tmp_path/"native.json")["native"]["objective"]=={"nonfinite_float":"inf"}
    assert safe["verdict"]=="unknown"
    with pytest.raises(ValueError):write(tmp_path/"input.json",{"bound":float("inf")})


def test_nonserializable_exact_evidence_abstains_instead_of_losing_journal():
    from src.experiment.fresh.workflow import serializable_decision
    from src.experiment.fresh.results import result
    decision=result({"record_id":"x"},"g0_p0");decision.update(verdict="certified",proof={"legacy":float("inf")})
    safe=serializable_decision(decision)
    assert safe["verdict"]=="unknown" and safe["proof"] is None and safe["rejected_evidence"]["legacy"]=={"nonfinite_float":"inf"}
