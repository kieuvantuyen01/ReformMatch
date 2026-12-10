#!/usr/bin/env python3
"""Build the locked 10-family Track C pilot/test dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.benchmark.track_c_dataset import GENERATOR_SEED, build_track_c_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=GENERATOR_SEED)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path to preserve provenance")
    payload = build_track_c_dataset(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {args.output}: {payload['design']['pilot_problem_count']} pilot + "
        f"{payload['design']['test_problem_count']} test problems"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
