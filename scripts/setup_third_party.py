#!/usr/bin/env python3
"""Cài EquivaMap ở đúng commit + áp patch tối thiểu của kit.

    python scripts/setup_third_party.py
    python scripts/setup_third_party.py --force          # cài lại từ đầu
    python scripts/setup_third_party.py --check-only     # chỉ kiểm, không sửa

Việc script làm:

1. clone `https://github.com/HumainLab/EquivaMap.git` (nếu chưa có) và checkout
   đúng commit đã khoá;
2. kiểm sha256 của 5 file `Evaluation/*.py` **trước** patch (không khớp thì dừng);
3. áp `patches/0001-equivamap-importable.patch`;
4. kiểm sha256 **sau** patch;
5. ghi `third_party/EquivaMap/.applied.json` để preflight/run.json đối chiếu.

Không sửa gì khác. Nếu bạn đã trót sửa file trong `third_party/EquivaMap/`, dùng
`--force` để cài lại sạch (thay đổi của bạn sẽ mất).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET = REPO_ROOT / "third_party" / "EquivaMap"
PATCH = REPO_ROOT / "patches" / "0001-equivamap-importable.patch"

UPSTREAM_REPO = "https://github.com/HumainLab/EquivaMap.git"
UPSTREAM_COMMIT = "69d9c90edacb862824141b903b832fd2a1353d9e"

# sha256 của 5 file ở upstream, đo trên đúng commit trên.
UPSTREAM_SHA = {
    "Evaluation/mapping_finder_.py": "592a1b6e44354eb89b19cc9cb0843a0c34a82a9ec0ccfb00b8843c041ab5b8f2",
    "Evaluation/step1_subp.py": "b1fa3580c464f1f971866137b9f116c2a434b2ab3470d271df56a9c19965ad67",
    "Evaluation/step2_map.py": "6e6cf1e40e7d741bf80c712a69dfa9b52b8794389228e99ba06cfff0ebc80675",
    "Evaluation/step3_ucode.py": "41fd318a63ece1eb20b784680a1d27c22e0276e91b711447670a78bd0d3b6ed5",
    "Evaluation/step4_compare.py": "7dbc28e7a2fac0bf08e356b282dc4f8027ea8c80ae5c4f3ee8df95588e9a7328",
}

# sha256 sau patch: chỉ mapping_finder_.py đổi.
PATCHED_SHA = {
    "Evaluation/mapping_finder_.py": "1781180fccafb817136a0732d40cc85480b5e34a629097e4daea9480afc6dc9c",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(cmd, cwd=None, check=True):
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if check and proc.returncode != 0:
        raise SystemExit(
            f"lệnh thất bại: {' '.join(str(c) for c in cmd)}\n"
            f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
        )
    return proc


def verify_hashes(root: Path, expected: dict, label: str) -> None:
    problems = []
    for rel, want in expected.items():
        path = root / rel
        if not path.is_file():
            problems.append(f"thiếu file {rel}")
            continue
        got = sha256_file(path)
        if got != want:
            problems.append(f"{rel}: sha256 {got[:12]}… != {want[:12]}…")
    if problems:
        raise SystemExit(f"[{label}] không khớp:\n  - " + "\n  - ".join(problems))


def applied_manifest(root: Path) -> dict:
    files = {}
    for rel in UPSTREAM_SHA:
        files[rel] = sha256_file(root / rel)
    return {
        "schema_version": "equivamap-patch-v1",
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "patch": "patches/0001-equivamap-importable.patch",
        "patch_sha256": sha256_file(PATCH),
        "files": files,
        "note": "Chỉ mapping_finder_.py bị patch; 4 file còn lại = upstream.",
    }


def check_only() -> int:
    manifest_path = TARGET / ".applied.json"
    if not manifest_path.is_file():
        print("CHƯA CÀI: thiếu third_party/EquivaMap/.applied.json")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems = []
    if manifest.get("patch_sha256") != sha256_file(PATCH):
        problems.append("patch_sha256 lệch (patch đã đổi sau khi cài)")
    for rel, want in manifest.get("files", {}).items():
        path = TARGET / rel
        if not path.is_file() or sha256_file(path) != want:
            problems.append(f"{rel} bị sửa sau khi cài")
    if problems:
        print("LỆCH:\n  - " + "\n  - ".join(problems))
        return 1
    print(f"OK: EquivaMap @ {manifest['upstream_commit'][:7]} + patch kit, "
          f"{len(manifest['files'])} file khớp sha256")
    return 0


def install(force: bool) -> int:
    if TARGET.exists() and (TARGET / "Evaluation").is_dir() and not force:
        print(f"{TARGET} đã có mã nguồn — kiểm tra lại (dùng --force để cài lại sạch).")
        return check_only()

    with tempfile.TemporaryDirectory(prefix="equivamap-clone-") as tmp:
        tmp_repo = Path(tmp) / "EquivaMap"
        print(f"clone {UPSTREAM_REPO}")
        run(["git", "clone", "--quiet", UPSTREAM_REPO, str(tmp_repo)])
        run(["git", "checkout", "--quiet", UPSTREAM_COMMIT], cwd=tmp_repo)
        verify_hashes(tmp_repo, UPSTREAM_SHA, "upstream")

        if TARGET.exists():
            shutil.rmtree(TARGET)
        TARGET.mkdir(parents=True)
        # `.gitkeep` là file tracked của kit: giữ lại để cây repo không bị "deleted".
        (TARGET / ".gitkeep").touch()
        for item in tmp_repo.iterdir():
            if item.name == ".git":
                continue
            dest = TARGET / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)

    # `git init` để `git apply`/`git diff` làm việc trong đúng thư mục này
    # (nếu không, git sẽ đi lên repo cha và bỏ qua patch).
    run(["git", "init", "--quiet"], cwd=TARGET)
    run(["git", "add", "-A"], cwd=TARGET)
    run(
        [
            "git", "-c", "user.name=track-c-kit", "-c", "user.email=kit@local",
            "commit", "--quiet", "-m", f"upstream EquivaMap @ {UPSTREAM_COMMIT}",
        ],
        cwd=TARGET,
    )

    print("áp patch")
    result = run(["git", "apply", "-p1", "--verbose", str(PATCH)], cwd=TARGET, check=False)
    if result.returncode != 0:
        raise SystemExit(
            "không áp được patch:\n" + result.stdout[-2000:] + result.stderr[-2000:]
        )

    expected = dict(UPSTREAM_SHA)
    expected.update(PATCHED_SHA)
    verify_hashes(TARGET, expected, "sau patch")

    manifest = applied_manifest(TARGET)
    (TARGET / ".applied.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"OK: EquivaMap @ {UPSTREAM_COMMIT[:7]} + patch kit")
    print(f"    patch sha256 {manifest['patch_sha256'][:16]}…")
    print(f"    mapping_finder_.py {manifest['files']['Evaluation/mapping_finder_.py'][:16]}…")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="xoá và cài lại từ đầu")
    parser.add_argument("--check-only", action="store_true", help="chỉ kiểm tra")
    args = parser.parse_args(argv)
    if not PATCH.is_file():
        raise SystemExit(f"thiếu patch: {PATCH}")
    return check_only() if args.check_only else install(args.force)


if __name__ == "__main__":
    sys.exit(main())
