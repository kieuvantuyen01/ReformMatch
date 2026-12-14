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

## Bench4Opt discrepancies

Run the following command from the repository root with Python 3.12. It uses only the standard library.

~~~sh
python3 -m tools.bench4opt_discrepancies
~~~

The script joins the 27 refuted supplied mappings in `results/corrected_supplied/bench_supplied/decisions.json` to the normalized inputs and [case annotations](results/bench4opt_discrepancies.json) by record ID. The annotations describe the observed differences and include EquivaMap's native verdict from the repeat run. The region and objective-only columns use the original exact-arithmetic labels. A region discrepancy takes precedence when both checks fail.

Five cases have annotated structural differences in constraints. For the other 22 cases the script aligns coordinates using the supplied renaming, combines bounds and compares the recorded rational coefficients. It checks the observed separation between four cases with objective weight errors and 18 cases with relative differences below 4.7 × 10⁻¹⁶. Differences are measured relative to the absolute reference coefficient. Their size is consistent with rounding, but does not establish where the changes arose. The numerical comparison leaves the exact verification decisions unchanged.

| Observation | Feasible set | Objective only | Native accepted | Native rejected | Native unresolved |
|---|---:|---:|---:|---:|---:|
| Structural constraint error | 5 | 0 | 0 | 3 | 2 |
| Incorrect objective coefficients | 2 | 2 | 4 | 0 | 0 |
| Consistent with rounding | 16 | 2 | 12 | 0 | 6 |

The classifications are an internal analysis of the recorded outputs. Independent external review of the labels remains open.

## Model sizes and linear substitutions

Run `python3 -m tools.discovery_breakdown` from the repository root. This uses the standard library and the recorded data. It counts reference variables once per underlying problem. The controlled references have 3–24 variables. The 24 Bench4Opt references have 5–100 variables, with 21 at or below 16.

For the 198 equivalent-labeled linear substitutions in each EquivaFormulation naming condition, the script joins the eligibility study to the affine runs by condition and record ID. The two naming conditions cover the same problems. Bound inference increased eligibility for structural matching from 2 to 107 pairs. The direct pass certified three of those pairs. Of the other 104, 103 reached the time limit and one ended with an unsupported mapping. The time limit applies to the full search and verification process. Eligibility is a separate diagnostic, so a pair excluded from structural matching can still reach the time limit during fallback.
