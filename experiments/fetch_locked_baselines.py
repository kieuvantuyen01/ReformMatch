#!/usr/bin/env python3
"""Fetch external baselines at the exact commits recorded in the lock.

This utility downloads source code only.  A downloaded repository is not
considered a validated adapter until a frozen fixture reproduces successfully
and the baseline lock is updated deliberately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


def _run(command: list[str], *, cwd: Path | None = None) -> str:
    result = subprocess.run(
        command, cwd=cwd, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr}"
        )
    return result.stdout.strip()


def fetch(lock: dict, destination: Path, selected: set[str] | None = None) -> dict:
    if destination.exists():
        raise ValueError(f"destination already exists: {destination}")
    entries = [
        row for row in lock.get("baselines", [])
        if row.get("kind") == "external_official"
        and (selected is None or row.get("id") in selected)
    ]
    known = {row.get("id") for row in entries}
    if selected is not None and known != selected:
        raise ValueError(f"unknown or non-fetchable baseline IDs: {sorted(selected - known)}")
    destination.mkdir(parents=True)
    fetched = []
    for row in entries:
        identifier = row["id"]
        target = destination / identifier
        _run(["git", "clone", "--no-checkout", row["repository"], str(target)])
        _run(["git", "checkout", "--detach", row["commit"]], cwd=target)
        actual = _run(["git", "rev-parse", "HEAD"], cwd=target)
        if actual != row["commit"]:
            raise RuntimeError(f"{identifier}: expected {row['commit']}, got {actual}")
        license_files = sorted(
            path.name for path in target.iterdir()
            if path.is_file() and path.name.lower().startswith(("license", "copying"))
        )
        fetched.append({
            "id": identifier,
            "repository": row["repository"],
            "commit": actual,
            "declared_license": row["license"],
            "license_files": license_files,
            "adapter_status": row["adapter_status"],
        })
    manifest = {
        "schema_version": "equiceval-fetched-baselines-v1",
        "warning": "Fetched source is not evidence that an adapter is validated.",
        "baselines": fetched,
    }
    (destination / "fetch_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock", type=Path, default=Path("configs/baselines.lock.json")
    )
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--baseline", action="append", dest="baselines")
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    manifest = fetch(
        lock, args.destination,
        set(args.baselines) if args.baselines else None,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
