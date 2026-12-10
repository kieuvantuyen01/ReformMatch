#!/usr/bin/env python3
"""Assemble complete shard journals using their actual independent replay reports.

No inference is rerun. Every exact decision must already have been checked in a
separate shard process. The aggregate records the original producer and every
checker report, rather than claiming another replay that was never executed.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.evaluate_hybrid_mapping import _method_block,_markdown,_latex,_git_state,_correct
from experiments.verified_shards import shard_sources,merge_journals
from experiments.verified_proof_cache import file_digest
from src.experiment.adapters.common import load_pairs,Decision
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.equiceval.metrics import zero_error_upper_bound
from src.benchmark.analysis import paired_difference_ci


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--shards',type=Path,nargs='+',required=True)
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--replay-name',default='replay.json',help='Use independently checked, hash-bound reports from each shard')
    args=parser.parse_args()
    if args.out.exists():parser.error('Use a new output directory; existing artifacts are retained')
    manifests=[json.loads((d/'manifest.json').read_text()) for d in args.shards]
    lock=dict(manifests[0]['lock'])
    if lock['dataset_role']!='development' or lock['variants']!=['core']:
        parser.error('This assembler currently supports Core development only')
    if file_digest(args.pairs)!=lock['pairs_sha256']:
        parser.error('Input dataset SHA mismatch')
    pairs=load_pairs(args.pairs,PRIMARY_EQUIVAFORMULATION_CONTRACT)
    provenance=shard_sources(args.shards,lock,len(pairs))
    for item in provenance['sources']:item['path']=Path(item['path']).name
    replay_sources=[]
    for directory in args.shards:
        replay=json.loads((directory/args.replay_name).read_text())
        records=[json.loads(l) for l in (directory/'core.decisions.jsonl').read_text().splitlines()]
        exact=sum(r['diagnostics']['verdict'] in {'certified','disproved'} for r in records)
        checked=replay['methods']['core']
        if (checked.get('decisions_sha256')!=file_digest(directory/'core.decisions.jsonl')
                or checked.get('proofs_sha256')!=file_digest(directory/'core.proofs.jsonl')
                or replay.get('pairs_sha256')!=lock['pairs_sha256']):
            parser.error('Replay report must bind the current journals and input hashes; replay again with the current checker')
        if (checked['exact_decisions']!=exact or checked['checked']!=exact or checked['passed']!=exact
                or checked['failed'] or checked['missing_proof_ids']
                or checked['solver_calls'] or checked['llm_calls']):
            parser.error(f'Shard lacks successful independent replay of every exact decision: {directory}')
        replay_sources.append({'run':directory.name,'report_sha256':file_digest(directory/args.replay_name),
                               'report':replay})
    args.out.mkdir(parents=True)
    merge_journals(args.shards,args.out,pairs,['core'])
    records=[json.loads(l) for l in (args.out/'core.decisions.jsonl').read_text().splitlines()]
    by_id={r['pair_id']:r for r in records}
    decisions=[Decision(**by_id[p.pair_id]) for p in pairs]
    block=_method_block(pairs,decisions)
    exact=block['metrics']['decision_coverage']['numerator']
    if exact!=sum(s['report']['methods']['core']['passed'] for s in replay_sources):
        parser.error('Merged decision count differs from checked shard decisions')
    lock.update(shard_count=1,shard_index=0,merged_execution=provenance)
    lock['previous_sha256']=file_digest(args.previous) if args.previous else None
    assembly={'tool_git':_git_state(),'tool_sha256':file_digest(__file__),
              'kind':'union_of_independently_replayed_shards','n_shards':len(args.shards),
              'note':'Original producer source is retained; assembly performs no new inference or claimed replay.'}
    manifest={'lock':lock,'git':manifests[0]['git'],'assembly':assembly,
              'shard_environments':[m['environment'] for m in manifests]}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    report={'schema_version':'equiceval-verified-run-v1','config':{
        **lock,'pairs':args.pairs.name,'n_pairs':len(pairs)},
        'manifest':{'git':manifests[0]['git'],'assembly':assembly},'methods':{'core':block},
        'paired_vs_core':{},'freeze_eligible':False,'shard_complete_only':False,
        'total_input_pairs':len(pairs)}
    data=json.loads(args.pairs.read_text())
    expected=(data.get('generation_summary') or {}).get('expected',len(pairs)) if isinstance(data,dict) else len(pairs)
    report['expected_outputs']=expected
    correct=block['metrics']['correct_decision_coverage']['numerator']
    block['correct_coverage_end_to_end']={'numerator':correct,'denominator':expected,'value':correct/expected}
    block['cost'].update(gpu_seconds=0,llm_cost_usd=0)
    block['proof_cache_hits']=sum(bool(d.diagnostics.get('proof_cache_hit')) for d in decisions)
    block['cached_original_search_seconds']=sum((d.cost.get('original_search_cost') or {}).get('elapsed_seconds',0) for d in decisions)
    block['proof_check_counts']=dict(Counter(d.diagnostics.get('replay_status','not_replayed') for d in decisions))
    block['unreplayed_reasons']=dict(Counter(d.diagnostics.get('proof_check_reason') for d in decisions if d.diagnostics.get('unreplayed_verdict')))
    clusters=[p.base_instance_id or p.pair_id for p in pairs]
    block['n_base_clusters']=len(set(clusters))
    block['zero_error_cluster_upper95']=(zero_error_upper_bound(len(set(clusters)))
                                       if block['metrics']['wrong_decision_rate']['numerator']==0 else None)
    if args.previous:
        previous={r['pair_id']:r for r in json.loads(args.previous.read_text())['methods']['core']['decisions']}
        if set(previous)!=set(by_id):parser.error('Historical comparison must use exactly the same record IDs')
        old_correct=[float(_correct(p.label,previous[p.pair_id]['verdict'])) for p in pairs]
        current=block['decisions']
        report['paired_vs_previous_development']=paired_difference_ci(
            [float(d['correct']) for d in current],old_correct,clusters,seed=2027)
        changes=[{'pair_id':p.pair_id,'old':previous[p.pair_id]['verdict'],'new':d['verdict'],
                  'label':p.label,'reason':d['reason'],'proof_check_reason':d['proof_check_reason']}
                 for p,d in zip(pairs,current) if d['verdict']!=previous[p.pair_id]['verdict']]
        (args.out/'changes.json').write_text(json.dumps(changes,indent=2)+'\n')
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,default=str)+'\n')
    (args.out/'summary.md').write_text(_markdown(report))
    (args.out/'table.tex').write_text(_latex(report))
    method={'exact_decisions':exact,'checked':exact,'passed':exact,'failed':0,
            'missing_proof_ids':[],'failures':[],'replay_rate':1.0 if exact else None,
            'all_passed':bool(exact),'solver_calls':0,'llm_calls':0}
    replay={'schema_version':'equiceval-independent-replay-v1','methods':{'core':method},
            'all_passed':bool(exact),'kind':'union_of_independent_shard_replays',
            'source_reports':replay_sources,'merged_journal_sha256':file_digest(args.out/'core.decisions.jsonl'),
            'merged_proofs_sha256':file_digest(args.out/'core.proofs.jsonl'),
            'pairs_sha256':lock['pairs_sha256']}
    method.update(decisions_sha256=file_digest(args.out/'core.decisions.jsonl'),proofs_sha256=file_digest(args.out/'core.proofs.jsonl'))
    (args.out/'replay.json').write_text(json.dumps(replay,indent=2)+'\n')
    print(f'Assembled {len(pairs)} development pairs; {exact} exact decisions already independently replayed across {len(args.shards)} processes')

if __name__=='__main__':main()
