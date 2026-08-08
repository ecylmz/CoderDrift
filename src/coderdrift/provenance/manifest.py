"""Run provenance without telemetry or hidden local dependencies."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def build_manifest(
    *,
    config: dict[str, Any],
    input_paths: list[Path],
    profile_id: str | None,
    profile_hash: str | None,
    dataset_revision: str | None,
    seeds: list[int],
    warnings: list[str],
) -> dict[str, Any]:
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema_version": "coderdrift-run-1",
        "software_version": "1.0.1",
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "input_hashes": {str(path): sha256_file(path) for path in input_paths},
        "configuration_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "profile_id": profile_id,
        "profile_sha256": profile_hash,
        "dataset_revision": dataset_revision,
        "seeds": seeds,
        "warnings": warnings,
        "exclusions": [],
    }
