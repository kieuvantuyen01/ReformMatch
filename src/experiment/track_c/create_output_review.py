#!/usr/bin/env python3
"""Create blinded two-reviewer packets from frozen Track C evaluator inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiment.track_c.output_review import build_output_review_manifest
from src.experiment.track_c.assignment import DEFAULT_PROFILE, load_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    prepared = json.loads(args.prepared.read_text(encoding="utf-8"))
    profile, _, _ = load_profile(args.profile)
    manifest = build_output_review_manifest(prepared, profile.get("review_assignments"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(
        f"Wrote {len(manifest['records'])} blinded review records: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
