"""Merge disjoint development journals, with source and resource locks intact."""
import json
from pathlib import Path
from experiments.verified_proof_cache import file_digest


def shard_sources(directories, lock, n_pairs):
    manifests = [json.loads((Path(d)/'manifest.json').read_text()) for d in directories]
    total = manifests[0]['lock'].get('shard_count',1) if manifests else 0
    if total != len(manifests) or total < 2:
        raise ValueError('Supply all shards exactly once')
    common_keys = ('pairs_sha256','source_sha256','config','variants','memory_mb',
                   'dataset_role','cache_only','hybrid_config_sha256','evaluation_mode',
                   'diagnostic_components','numerical_model_precheck','proof_cache')
    indices = []
    sources = []
    for directory, manifest in zip(directories, manifests):
        source = manifest['lock']
        if any(source.get(k) != lock.get(k) for k in common_keys) or source['shard_count'] != total:
            raise ValueError('Shard input, source, configuration or resources differ')
        indices.append(source['shard_index'])
        files=['manifest.json']+[f'{v}.{kind}.jsonl' for v in lock['variants'] for kind in ('decisions','proofs')]
        sources.append({'path':str(directory),'git':manifest['git'],
                        'sha256':{name:file_digest(Path(directory)/name) for name in files}})
    if sorted(indices) != list(range(total)):
        raise ValueError('Duplicate or missing shard index')
    return {'shard_count':total,'records_expected':n_pairs,'sources':sources,
            'execution':'One worker per shard; per-pair resource limits unchanged'}


def merge_journals(directories, out, pairs, variants):
    expected={p.pair_id for p in pairs}
    for variant in variants:
        rows={}
        proofs={}
        for directory in directories:
            directory=Path(directory)
            for line in (directory/f'{variant}.decisions.jsonl').open():
                row=json.loads(line); pair_id=row['pair_id']
                if pair_id in rows or pair_id not in expected:
                    raise ValueError('Duplicate or unknown record across shards')
                rows[pair_id]=row
            for line in (directory/f'{variant}.proofs.jsonl').open():
                proof=json.loads(line); pair_id=proof['pair_id']
                row=rows.get(pair_id)
                if row and row['diagnostics'].get('proof_sha256')==proof['proof_sha256']:
                    proofs[pair_id]=proof
        if set(rows)!=expected:
            raise ValueError('Shards do not cover every record; wait for all shards to finish')
        with (out/f'{variant}.decisions.jsonl').open('w') as journal, (out/f'{variant}.proofs.jsonl').open('w') as evidence:
            for pair in pairs:
                journal.write(json.dumps(rows[pair.pair_id],default=str,allow_nan=False)+'\n')
                if pair.pair_id in proofs:
                    evidence.write(json.dumps(proofs[pair.pair_id],default=str,allow_nan=False)+'\n')
