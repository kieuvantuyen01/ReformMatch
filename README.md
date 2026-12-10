# ReformMatch

ReformMatch searches for affine mappings between linear and mixed-integer optimization formulations and verifies the resulting equivalence certificates.

## Replay the recorded evaluations

From the repository root, use Python 3.12.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt 'pulp==3.3.0'
.venv/bin/python -m tools.replay_release
```

This checks the release files against their SHA-256 manifest and replays the two controlled runs and the corrected supplied-map comparisons. For ORSMT on supplied maps it checks the recorded region decisions and replays the affine objective certificates.

- `src/` and `tools/` contain mapping search, verification, and replay code.
- `data/` contains the normalized model inputs used by the released comparisons.
- `results/` contains decisions, certificates, summaries, and the values used in the manuscript displays.

Inputs retain the model IRs, mapping, and labels needed to interpret each decision. The release records the results of the GPT-OSS and DeepSeek experiments under their original model identifiers. Review notes, provider requests, and operational VM files are omitted. The checksums in `results/SHA256SUMS` cover the released representation.

## Regression tests

The certificate replay above runs from the committed data. Tests that exercise
the external baselines also require their pinned checkouts.

```sh
.venv/bin/python -m experiments.fetch_locked_baselines \
  --lock configs/baselines_supplement.lock.json --destination external/baselines \
  --baseline sover_official --baseline orsmt_official
.venv/bin/python scripts/setup_third_party.py
.venv/bin/python -m pytest -q
```
