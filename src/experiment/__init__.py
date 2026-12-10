"""Experiment layer for Tracks C and D (real LLM outputs and external data).

This package merges the former split experiment repos (``equiceval-llm-eval`` and
``equiceval-meta-eval``) back into the single EquiCEval monorepo. It provides:

- ``adapters``: reduce each method's native output (EquiCEval, RA, EquivaMap) to a
  common ``Decision`` so FPR / Recall can be computed on one frozen pair set;
- ``track_c``: the gated Track C pipeline (dataset, generation, audit, freeze,
  blinded two-reviewer gold labels, comparison/fairness metrics);
- ``relabel``: independent relabelling (never calls EquiCEval) for Track D;
- ``build_pairs``: EquivaFormulation benchmark -> pair schema (Track D);
- ``run_meta_comparison``: the Track D comparison runner.

The method code lives in the same repo (``src.equiceval``, ``src.baseline``,
``src.benchmark``); this package imports ``src.*`` directly and has no vendored copy.
"""
