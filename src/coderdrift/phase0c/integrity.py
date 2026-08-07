"""Fail-closed checks for the prospective Phase 0C confirmation lock."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from coderdrift.phase0.benchmark import sha256_path


def verify_phase0c_lock(settings: dict[str, Any], root: Path) -> None:
    expected = settings.get("locked_input_hashes")
    if not isinstance(expected, dict) or not expected:
        raise RuntimeError("Phase 0C locked input hashes are missing")
    mismatches = [
        str(relative)
        for relative, digest in expected.items()
        if not (root / str(relative)).is_file() or sha256_path(root / str(relative)) != str(digest)
    ]
    if mismatches:
        raise RuntimeError(f"Phase 0C locked input hash mismatch: {sorted(mismatches)}")
    historical = settings.get("historical_evidence_hashes")
    if not isinstance(historical, dict) or not historical:
        raise RuntimeError("historical evidence hashes are missing")
    changed = [
        str(relative)
        for relative, digest in historical.items()
        if not (root / str(relative)).is_file() or sha256_path(root / str(relative)) != str(digest)
    ]
    if changed:
        raise RuntimeError(f"historical Phase 0/0B evidence changed: {sorted(changed)}")
