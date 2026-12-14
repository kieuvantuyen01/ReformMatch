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

## Matched discovery study

The comparisons in `results/alignment` use the normalized inputs in `data/integrated`. The replay checks conclusive affine decisions and inspects recorded solver outcomes for objective order separately. The second command independently tests the original-name redundant-row cases with Z3.

~~~sh
.venv/bin/python -m tools.replay_alignment
.venv/bin/python -m tools.check_equiva_labels
~~~

For fresh CPU runs, fetch the pinned ORSMT checkout as described above and use Linux with eight workers. Each timed external comparison outside the sample uses a fresh process. The first rational stress run had low scheduling priority under load. The second ran after the other jobs finished.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m tools.run_alignment_study /tmp/reformmatch-results syntax lp eligibility sample auxiliary bench ablation --workers 8
.venv/bin/python -m tools.run_isolated_alignment /tmp/reformmatch-results --workers 8
.venv/bin/python -m tools.run_rational_lp /tmp/reformmatch-results/rational_isolated.jsonl
~~~

The affine comparison combines `sample.jsonl` and `affine.jsonl`, which have disjoint record IDs. The order comparison covers the equivalent-labeled pairs in both naming conditions. The auxiliary intervention replaces only the 40 tagged cases. The other 80 already have no tags. The syntax intervention changes numeric indices on both sides without consulting reviewed mappings. For the inferred-bound variant set the study configuration's `alignment.infer_bounds` to true. The search uses the LP relaxation on working copies. Every proof is checked against the original input models.

The two affine runs agree on all 684 negative-labeled pairs in each naming condition. The label check compares those decisions by ID and replays the original evidence. For the new study, the release includes 23,072 records across the 11 JSONL files, including 8,384 eligibility checks. The affine proof replay covers 3,974 conclusive records, counting repetitions across arms. The objective-order comparison checks recorded solver decisions separately.

The isolated rational LP run can be replayed alone with `python -m tools.replay_alignment rational_isolated`. The two rational files contain the same 36 pairs and two verifier versions. To generate an additional low-priority run under concurrent load, use `nice -n 15 .venv/bin/python -m tools.run_rational_lp /tmp/reformmatch-results/rational.jsonl` while the other CPU jobs run. Timing-dependent outcomes can vary. The recorded source digests predate the addition of three regression tests in `tools/tests/test_reformmatch_structure.py`. The experimental code and input files match their recorded digests.
