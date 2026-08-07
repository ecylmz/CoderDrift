#!/usr/bin/env python3
"""Build a deterministic SHA-256 manifest for Phase 0C inputs and outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from coderdrift.phase0.benchmark import sha256_path, write_json
from coderdrift.phase0c.integrity import verify_phase0c_lock

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/phase0c/locked_confirmation.json"
OUTPUT = ROOT / "artifacts/phase0c/phase0c_artifact_manifest.json"


def main() -> None:
    settings = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_phase0c_lock(settings, ROOT)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    roots = (
        ROOT / "configs/phase0c",
        ROOT / "scripts/phase0c",
        ROOT / "src/coderdrift/phase0c",
        ROOT / "tests/phase0c",
        ROOT / "artifacts/phase0c",
    )
    files = sorted(
        path
        for directory in roots
        for path in directory.rglob("*")
        if path.is_file()
        and path != OUTPUT
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".log"}
    )
    write_json(
        OUTPUT,
        {
            "schema_version": "phase0c-artifact-manifest-1",
            "git_revision_before_manifest": revision,
            "phase0c_lock_sha256": sha256_path(LOCK),
            "phase0b_lock_sha256": sha256_path(ROOT / "configs/phase0b/locked_primary.json"),
            "files": [
                {
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_path(path),
                }
                for path in files
            ],
        },
    )


if __name__ == "__main__":
    main()
