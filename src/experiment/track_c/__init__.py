"""Gated Track C pipeline (natural LLM output evaluation).

Track C generates natural-language formulations with pinned
models/prompts/seeds. Raw generation can run while the input audit proceeds in
parallel. Evaluation remains gated: it freezes evaluator inputs without
dropping parse failures and requires two-reviewer blinded human gold labels
before comparison metrics are computed.

Modules:
- ``generation``: plan/execute/validate immutable per-run generation artifacts;
- ``assignment``: locked per-student profile and command builder;
- ``prepare``: freeze evaluator inputs (keeps parse failures in ``outcomes``);
- ``output_review`` / ``create_output_review``: blinded two-reviewer manifest;
- ``finalize``: attach approved human labels to frozen records;
- ``audit`` / ``create_audit`` / ``check_audit``: dataset input audit;
- ``design``: power/precision analysis for the 40-problem test pool;
- ``serve``: pinned vLLM server launcher.
"""
