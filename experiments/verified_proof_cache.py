"""Label-free warm starts from independently replayable development proofs.

An older decision is never trusted. Only a proof accepted by the current checker
can seed an exact outcome; rejected/missing proofs fall through to fresh search.
"""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter


def file_digest(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def cache_manifest(directory, pairs_sha256):
    directory = Path(directory)
    original = json.loads((directory / 'manifest.json').read_text())
    if original['lock']['dataset_role'] != 'development' or original['lock']['pairs_sha256'] != pairs_sha256:
        raise ValueError('Proof cache must contain the same development IR dataset')
    files = ('manifest.json', 'core.decisions.jsonl', 'core.proofs.jsonl')
    return {'kind': 'checked_proof_warm_start', 'source_git': original['git'],
            'source_hashes': {name:file_digest(directory / name) for name in files},
            'rule': 'Replay with current checker; failed or absent proof triggers fresh search',
            'cost_policy': 'Warm replay cost and original search cost reported separately'}


class VerifiedProofCache:
    def __init__(self, directory, mapping_config=None):
        self.directory = Path(directory)
        self.mapping_config = mapping_config.to_dict() if mapping_config is not None else None
        self.decisions = {}
        for line in (self.directory / 'core.decisions.jsonl').open():
            row = json.loads(line)
            if row['pair_id'] in self.decisions:
                raise ValueError('Duplicate decision in proof cache')
            if row['diagnostics']['verdict'] in {'certified','disproved'}:
                self.decisions[row['pair_id']] = row
        self.offsets = {}
        with (self.directory / 'core.proofs.jsonl').open('rb') as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                proof = json.loads(line)
                decision = self.decisions.get(proof['pair_id'])
                if decision and decision['diagnostics'].get('proof_sha256') == proof['proof_sha256']:
                    self.offsets[proof['pair_id']] = offset

    def get(self, pair):
        from src.equiceval.replay import replay_decision
        from src.experiment.adapters.common import Decision
        offset = self.offsets.get(pair.pair_id)
        if offset is None:
            return None
        started = perf_counter()
        with (self.directory / 'core.proofs.jsonl').open('rb') as stream:
            stream.seek(offset)
            proof = json.loads(stream.readline())
        # A proof under a different supplied map or finite grammar is not a
        # result of the present Core search. Independently scoped structural /
        # infeasibility evidence remains mapping-independent.
        scope = proof.get('decision_scope')
        if pair.provided_substitutions or scope == 'provided_mapping':
            return None
        if scope not in {'declared_mapping_grammar', 'mapping_independent'}:
            return None
        if scope == 'declared_mapping_grammar' and (
                self.mapping_config is None or proof.get('mapping_config') != self.mapping_config):
            return None
        # A Core cache must not turn an earlier LLM proposal into LLM-free work.
        certificate = (proof.get('diagnostic') or {}).get('mapping_certificate') or {}
        if certificate.get('proposal_provenance'):
            return None
        passed, reason = replay_decision(pair, proof)
        if not passed:
            return None
        row = self.decisions[pair.pair_id]
        diagnostic = dict(row['diagnostics'])
        if diagnostic['verdict'] != proof['verdict']:
            return None
        diagnostic.update(proof=proof, replay_status='checked_in_process',
                          proof_check_reason=reason, proof_cache_hit=True)
        cost = {'elapsed_seconds':perf_counter()-started, 'solver_calls':0,
                'proof_cache_hit': True, 'original_search_cost':row['cost']}
        return Decision(pair.pair_id, 'equiceval', row['outcome'], diagnostic, cost)
