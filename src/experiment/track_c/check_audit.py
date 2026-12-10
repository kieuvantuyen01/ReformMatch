#!/usr/bin/env python3
"""Check whether the locked Track C input audit is complete and self-consistent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiment.track_c.assignment import DEFAULT_PROFILE, audit_issues, load_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    profile, profile_sha256, dataset = load_profile(args.profile)
    issues = audit_issues(profile, dataset)
    result = {
        "profile_sha256": profile_sha256,
        "dataset_sha256": dataset.file_sha256,
        "status": "APPROVED" if not issues else "PENDING_OR_INVALID",
        "issue_count": len(issues),
        "first_issues": issues[:20],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(issues))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)
