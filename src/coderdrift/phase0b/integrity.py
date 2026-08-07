"""Fail-closed verification of frozen Phase 0B executable inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from coderdrift.phase0.benchmark import sha256_path


def verify_locked_inputs(settings: dict[str, Any], root: Path) -> None:
    expected = settings.get("locked_script_hashes")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("locked_script_hashes are missing from the primary lock")
    mismatches: list[str] = []
    for relative, digest in expected.items():
        path = root / str(relative)
        if not path.is_file() or sha256_path(path) != digest:
            mismatches.append(str(relative))
    if mismatches:
        raise RuntimeError(f"locked executable input hash mismatch: {sorted(mismatches)}")
