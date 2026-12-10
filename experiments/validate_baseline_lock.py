#!/usr/bin/env python3
"""Validate provenance and publication labels in the baseline lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


COMMIT = re.compile(r"^[0-9a-f]{40}$")
EXTERNAL_READY = {"ready", "external_validation_only"}


def validate(lock: dict, *, release: bool = False) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    baselines = lock.get("baselines")
    if lock.get("schema_version") != "equiceval-baseline-lock-v1":
        errors.append("unsupported baseline lock schema")
    if not isinstance(baselines, list) or not baselines:
        return {"valid": False, "errors": ["baselines must be a non-empty list"], "warnings": []}
    identifiers: set[str] = set()
    for item in baselines:
        identifier = item.get("id")
        if not identifier or identifier in identifiers:
            errors.append(f"duplicate or missing baseline id: {identifier!r}")
            continue
        identifiers.add(identifier)
        kind = item.get("kind")
        if kind == "external_official":
            if not item.get("repository") or not COMMIT.fullmatch(str(item.get("commit", ""))):
                errors.append(f"{identifier}: official external baseline needs repository and 40-char commit")
            if not item.get("license"):
                errors.append(f"{identifier}: license must be recorded")
            if item.get("adapter_status") not in EXTERNAL_READY:
                warnings.append(f"{identifier}: adapter is not yet validated")
                if release and identifier == "equivamap_official":
                    errors.append(f"{identifier}: required direct-comparison adapter is not ready")
        if kind == "internal_proxy":
            rule = str(item.get("reporting_rule", "")).lower()
            if item.get("official_implementation") is not False or "never label" not in rule:
                errors.append(f"{identifier}: proxy must have an explicit non-official reporting rule")
        if kind == "paper_only" and item.get("repository") is not None:
            errors.append(f"{identifier}: paper-only entry cannot claim a repository")
    return {"valid": not errors, "release_mode": release, "errors": errors, "warnings": warnings}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("configs/baselines.lock.json"))
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    report = validate(json.loads(args.lock.read_text(encoding="utf-8")), release=args.release)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
