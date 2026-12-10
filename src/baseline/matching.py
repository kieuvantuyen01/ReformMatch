"""Constraint-name matching shared by the Refai--Ahmed baselines.

The original paper matches ground-truth and candidate constraints by hand.  This
is the best automatic approximation: greedy keyword overlap on the constraint
name (split on ``_``/``-``), with a sequential fallback for ground-truth
constraints that share no keyword with any remaining candidate constraint.

Used by both ``experiments/run_natural_llm_eval.py`` and
``src.experiment.adapters.ra_adapter``.
"""

from __future__ import annotations

from typing import Sequence


def match_constraints(gt_names: Sequence[str], cand_names: Sequence[str]) -> list[tuple[int, int]]:
    """Return matched ``(gt_idx, cand_idx)`` pairs by nearest name.

    Keyword overlap avoids false mismatches from arbitrary constraint ordering;
    unmatched ground-truth constraints fall back to the next free candidate so
    recall is not penalized purely by naming.
    """
    matched: list[tuple[int, int]] = []
    used_cand: set[int] = set()

    for gt_i, gt_name in enumerate(gt_names):
        gt_keywords = set(gt_name.lower().replace("-", "_").split("_"))
        best_cand_i = None
        best_score = -1

        for cand_i, cand_name in enumerate(cand_names):
            if cand_i in used_cand:
                continue
            cand_keywords = set(cand_name.lower().replace("-", "_").split("_"))
            overlap = len(gt_keywords & cand_keywords)
            if overlap > best_score:
                best_score = overlap
                best_cand_i = cand_i

        if best_cand_i is not None and best_score > 0:
            matched.append((gt_i, best_cand_i))
            used_cand.add(best_cand_i)

    # Sequential fallback: for ground-truth constraints not matched by keyword.
    matched_gt = {m[0] for m in matched}
    free_cand = [i for i in range(len(cand_names)) if i not in used_cand]
    seq_i = 0
    for gt_i in range(len(gt_names)):
        if gt_i not in matched_gt and seq_i < len(free_cand):
            matched.append((gt_i, free_cand[seq_i]))
            seq_i += 1

    return matched
