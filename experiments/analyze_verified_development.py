#!/usr/bin/env python3
"""Explain a completed, replayed development run; never promote it to holdout."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.equiceval.metrics import decision_metrics
from src.equiceval.contracts import PRIMARY_EQUIVAFORMULATION_CONTRACT
from src.experiment.adapters.common import load_pairs
from experiments.verified_proof_cache import file_digest


def breakdown(pairs, rows, key):
    groups=defaultdict(list)
    for pair in pairs:
        groups[str(getattr(pair,key) or 'unknown')].append(pair)
    return {name:decision_metrics([p.label for p in group],
                [rows[p.pair_id]['diagnostics']['verdict'] for p in group])
            for name,group in sorted(groups.items())}


def build_report(pairs, rows, summary, replay, outcomes=()):
    if len(rows)!=len(pairs) or set(rows)!={p.pair_id for p in pairs}:
        raise ValueError('Need exactly one decision for every input pair')
    if summary.get('shard_complete_only') or not replay['all_passed']:
        raise ValueError('Complete merged run and successful independent replay required')
    metrics=decision_metrics([p.label for p in pairs],
                [rows[p.pair_id]['diagnostics']['verdict'] for p in pairs])
    if metrics!=summary['methods']['core']['metrics']:
        raise ValueError('Summary does not match journal')
    scopes=Counter(r['diagnostics'].get('decision_scope','missing') for r in rows.values()
                   if r['diagnostics']['verdict'] in {'certified','disproved'})
    reasons=Counter(r['diagnostics'].get('reason','missing') for r in rows.values()
                    if r['diagnostics']['verdict'] not in {'certified','disproved'})
    costs=[r['cost'] for r in rows.values()]
    times=sorted(c.get('elapsed_seconds',0) for c in costs)
    warm=[c['original_search_cost'] for c in costs if c.get('proof_cache_hit')]
    expected=summary['expected_outputs']
    result = {'dataset_role':'development','metrics':metrics,
            'numerical_metrics':summary['methods']['core']['numerical_metrics'],
            'expected_outputs':expected,'parsed_pairs':len(pairs),
            'unparsed_or_missing':expected-len(pairs),
            'correct_coverage_end_to_end':summary['methods']['core']['correct_coverage_end_to_end'],
            'by_model':breakdown(pairs,rows,'model'),'by_family':breakdown(pairs,rows,'family'),
            'decision_scopes':dict(scopes),'abstention_reasons':dict(reasons),
            'exact_decision_replay':replay['methods']['core'],
            'paired_vs_previous_development':summary.get('paired_vs_previous_development'),
            'resources':{'summed_pair_seconds':sum(times),'median_pair_seconds':times[len(times)//2] if times else None,
                         'max_worker_rss_mb':max((c.get('peak_worker_rss_mb',0) for c in costs),default=0),
                         'solver_calls_this_run':sum(c.get('solver_calls',0) for c in costs),
                         'proof_warm_starts':len(warm),
                         'cached_original_search_seconds':sum(c.get('elapsed_seconds',0) for c in warm),
                         'cost_note':'Summed per-pair elapsed time is not parallel wall time or a fresh-run timing estimate'},
            'freeze_eligible':False}
    if outcomes:
        generation=defaultdict(Counter)
        for output in outcomes:
            generation[str(output['model'])][output['status']]+=1
        ready_by_model=Counter(str(p.model or 'unknown') for p in pairs)
        if any(generation[m].get('ready',0)!=n for m,n in ready_by_model.items()):
            raise ValueError('Ready generation counts differ from parsed pairs by model')
        model_metrics=result['by_model']
        result['generation_by_model']={model:{
            'statuses':dict(statuses),'expected':sum(statuses.values()),
            'correct_decisions':model_metrics.get(model,{}).get('correct_decision_coverage',{}).get('numerator',0),
            'correct_coverage_end_to_end':model_metrics.get(model,{}).get('correct_decision_coverage',{}).get('numerator',0)/sum(statuses.values())
        } for model,statuses in sorted(generation.items())}
        if sum(g['expected'] for g in result['generation_by_model'].values())!=expected:
            raise ValueError('Generation outcomes do not match expected output denominator')
    return result


def markdown(report):
    def rate(name):
        r=report['metrics'][name]
        return f"{r['numerator']}/{r['denominator']} = {100*r['value']:.2f}%" if r['value'] is not None else 'n/a'
    lines=['# Kết quả development sau kiểm tra bằng chứng','',
           'Bộ này đã được dùng để sửa phương pháp. Không xem đây là holdout hay bằng chứng vượt baseline.','',
           f"- FPR: {rate('false_alarm_rate')}",f"- Recall: {rate('error_recall')}",
           f"- FAR: {rate('false_acceptance_rate')}",f"- Quyết định đúng / toàn bộ cặp: {rate('correct_decision_coverage')}",
           f"- End-to-end: {report['correct_coverage_end_to_end']['numerator']}/{report['expected_outputs']}; giữ cả {report['unparsed_or_missing']} output chưa parse/thiếu trong mẫu số.",'',
           f"Replay: {report['exact_decision_replay']['passed']}/{report['exact_decision_replay']['exact_decisions']} quyết định exact; không gọi solver/LLM.",'']
    for key,title in [('by_model','Theo model sinh formulation'),('by_family','Theo họ bài toán')]:
        lines += [f'## {title}','','| Nhóm | n | FPR | Recall | FAR | Đúng / toàn bộ |','|---|---:|---:|---:|---:|---:|']
        for name,m in report[key].items():
            def f(k): return f"{m[k]['value']:.4f}" if m[k]['value'] is not None else 'n/a'
            lines.append(f"| {name} | {m['correct_decision_coverage']['denominator']} | {f('false_alarm_rate')} | {f('error_recall')} | {f('false_acceptance_rate')} | {f('correct_decision_coverage')} |")
        lines += ['']
    if report.get('generation_by_model'):
        lines += ['## End-to-end theo model','','| Model | Output dự kiến | Ready | Lỗi parse | Quyết định đúng / tất cả output |','|---|---:|---:|---:|---:|']
        for model,g in report['generation_by_model'].items():
            lines.append(f"| {model} | {g['expected']} | {g['statuses'].get('ready',0)} | {g['statuses'].get('parse_failure',0)} | {g['correct_decisions']}/{g['expected']} = {g['correct_coverage_end_to_end']:.4f} |")
        lines += ['']
    lines += ['## Vì sao còn unknown?','']+[f'- `{k}`: {v} cặp.' for k,v in sorted(report['abstention_reasons'].items())]
    difference=report.get('paired_vs_previous_development')
    if difference and difference.get("ci_lower") is not None:
        lines += ['',f"Chênh lệch độ phủ đúng so với bản development cũ: {difference['observed']:.4f}, CI 95% [{difference['ci_lower']:.4f}, {difference['ci_upper']:.4f}], bootstrap theo {difference['n_clusters']} bài gốc."]
    r=report['resources']
    lines += ['',f"RAM worker lớn nhất ghi nhận: {r['max_worker_rss_mb']:.1f} MB; solver calls mới: {r['solver_calls_this_run']}.",
              f"Có {r['proof_warm_starts']} warm start từ chứng chỉ đã kiểm lại. Báo riêng {r['cached_original_search_seconds']:.1f} giây tìm kiếm cũ; không gọi thời gian warm start là thời gian chạy từ đầu.",
              '', 'Holdout tiếp tục khóa. Chưa có kết quả so sánh chính GPT-OSS-120B nếu chưa nhận đủ raw output từ EC2.','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    summary=json.loads((args.run/'summary.json').read_text())
    replay=json.loads((args.run/'replay.json').read_text())
    if file_digest(args.pairs)!=summary['config']['pairs_sha256']:
        parser.error('Input dataset SHA mismatch')
    records=[json.loads(l) for l in (args.run/'core.decisions.jsonl').read_text().splitlines()]
    rows={r['pair_id']:r for r in records}
    if len(rows)!=len(records): parser.error('Duplicate decisions')
    report=build_report(load_pairs(args.pairs,PRIMARY_EQUIVAFORMULATION_CONTRACT),rows,summary,replay, json.loads(args.pairs.read_text()).get('outcomes',[]))
    (args.run/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.run/'analysis.md').write_text(markdown(report))
    print(args.run/'analysis.md')

if __name__=='__main__': main()
