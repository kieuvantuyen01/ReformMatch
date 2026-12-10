#!/usr/bin/env python3
"""Print or launch the pinned vLLM server for one Track C assignment."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

from src.experiment.track_c.assignment import (
    DEFAULT_PROFILE,
    STUDENTS,
    audit_issues,
    load_profile,
)


def build_server_command(
    profile: dict,
    student: str,
    host: str,
    port: int,
) -> list[str]:
    """Build the pinned ``vllm serve`` command for one assigned student."""
    assignment = profile["assignments"][student]
    runtime = profile["runtime"]
    model_id = assignment["model"].split(":", 1)[1]
    command = [
        "vllm",
        "serve",
        model_id,
        "--revision",
        assignment["huggingface_revision"],
        "--served-model-name",
        model_id,
        "--dtype",
        runtime["dtype"],
        "--max-model-len",
        str(runtime["max_model_len"]),
        "--max-num-seqs",
        str(runtime["max_num_seqs"]),
        "--tensor-parallel-size",
        str(runtime["tensor_parallel_size"]),
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        str(
            profile["design"].get(
                "generation_seed", profile["design"].get("generation_seeds", [42])[0]
            )
        ),
        "--generation-config",
        "vllm",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if assignment.get("trust_remote_code") is True:
        command.append("--trust-remote-code")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True, choices=STUDENTS)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--allow-pending-input-audit",
        action="store_true",
        help=(
            "Allow serving for raw generation while the independent input audit "
            "is pending. Evaluation remains blocked until approval."
        ),
    )
    args = parser.parse_args()
    if args.host != "127.0.0.1":
        raise ValueError("Only loopback serving is allowed")
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    profile, profile_sha256, dataset = load_profile(args.profile)
    issues = audit_issues(profile, dataset)
    command = build_server_command(profile, args.student, args.host, args.port)
    assignment = profile["assignments"][args.student]
    print(
        json.dumps(
            {
                "student": assignment["student_name"],
                "model": assignment["model_label"],
                "profile_sha256": profile_sha256,
                "human_audit": (
                    "APPROVED"
                    if not issues
                    else "PENDING_RAW_GENERATION_ALLOWED"
                    if args.allow_pending_input_audit
                    else "PENDING"
                ),
                "command": shlex.join(command),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not args.execute:
        return 0
    if issues and not args.allow_pending_input_audit:
        raise ValueError(
            "Track C human audit is not approved; server launch blocked ("
            + ", ".join(issues[:5])
            + "). Use --allow-pending-input-audit only for raw generation; "
            "evaluation is still blocked until approval."
        )
    executable = shutil.which("vllm")
    if executable is None:
        raise RuntimeError("vllm executable is not installed")
    installed = importlib.metadata.version("vllm")
    expected = profile["runtime"]["vllm_version"]
    if installed != expected:
        raise RuntimeError(f"Expected vllm {expected}, found {installed}")
    command[0] = executable
    os.execv(executable, command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
