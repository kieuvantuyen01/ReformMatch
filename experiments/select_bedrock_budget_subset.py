#!/usr/bin/env python3
"""Lock a 480-record Bedrock subset before labels or evaluator results are opened.

For each of 40 base problems, select three records from each of four source
models by SHA-256 rank of the blind record id.  The rule uses no response text,
label, parse status, or evaluator output.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def select(records: list[dict], per_base_model: int = 3) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in records:
        base = row.get("base_instance_id") or row.get("base_problem_id")
        metadata = row.get("track_c_metadata") or row.get("provenance") or {}
        model = metadata.get("model") or metadata.get("model_id")
        if not base or not model or not row.get("record_id"):
            raise ValueError("every record needs blind id, base id, and model id")
        groups[(str(base), str(model))].append(row)
    bases = {base for base, _ in groups}
    models = {model for _, model in groups}
    if len(bases) != 40 or len(models) != 4:
        raise ValueError("locked subset requires exactly 40 bases and four models")

    selected = []
    for key, members in sorted(groups.items()):
        if len(members) != 12:
            raise ValueError(f"{key}: expected six prompts times two repeats")
        ranked = sorted(
            members,
            key=lambda row: sha256(
                ("bedrock-subset-v1|" + row["record_id"]).encode("utf-8")
            ).hexdigest(),
        )
        selected.extend(ranked[:per_base_model])
    ids = sorted(row["record_id"] for row in selected)
    factors = Counter()
    for row in selected:
        metadata = row.get("track_c_metadata") or row.get("provenance") or {}
        factors[(str(metadata.get("prompt") or metadata.get("prompt_id")),
                 str(metadata.get("generation_seed") or metadata.get("repeat_id")))] += 1
    return {
        "schema_version": "equiceval-bedrock-subset-v1",
        "selection_algorithm": "sha256_rank_within_base_and_source_model_v1",
        "selection_uses_labels_or_outputs": False,
        "record_count": len(ids),
        "base_problem_count": len(bases),
        "source_model_count": len(models),
        "record_ids": ids,
        "record_id_set_sha256": sha256("\n".join(ids).encode("utf-8")).hexdigest(),
        "prompt_repeat_counts": {
            f"{prompt}:{repeat}": count
            for (prompt, repeat), count in sorted(factors.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.prepared.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        parser.error("prepared input must contain records")
    manifest = select(records)
    if manifest["record_count"] != 480:
        parser.error(f"selection produced {manifest['record_count']} records, expected 480")
    if args.output.exists():
        parser.error("output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items()
                      if key != "record_ids"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
