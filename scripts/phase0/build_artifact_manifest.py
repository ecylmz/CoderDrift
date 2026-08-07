#!/usr/bin/env python3
"""Hash every retained Phase 0 machine artifact and executable input."""

from __future__ import annotations

import subprocess
from pathlib import Path

from coderdrift.phase0.benchmark import sha256_path, write_json

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/phase0/artifact_manifest.json"


def run() -> None:
    """Create a sorted manifest without attempting a self-referential output hash."""
    roots = [
        ROOT / "artifacts/phase0",
        ROOT / "configs/phase0",
        ROOT / "scripts/phase0",
        ROOT / "src/coderdrift/phase0",
        ROOT / "tests/phase0",
    ]
    files = sorted(
        path
        for directory in roots
        for path in directory.rglob("*")
        if path.is_file()
        and path != OUTPUT
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".log"}
    )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    write_json(
        OUTPUT,
        {
            "git_revision_before_manifest": revision,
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
    run()
