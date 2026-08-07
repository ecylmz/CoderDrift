#!/usr/bin/env python3
"""Hash the locked Phase 0B policy, executable inputs, and required outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from coderdrift.phase0.benchmark import sha256_path, write_json

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/phase0b/phase0b_artifact_manifest.json"
LOCK = ROOT / "configs/phase0b/locked_primary.json"
REQUIRED_OUTPUTS = (
    "prior_art_matrix.csv",
    "development_policy_candidates.csv",
    "development_selection.json",
    "locked_primary.json",
    "sequence_calibration.csv",
    "familywise_calibration.csv",
    "dataset_union_calibration.csv",
    "transport_performance.csv",
    "assignment_graph_stress.csv",
    "label_distribution_stress.csv",
    "binary_reference_stress.csv",
    "change_location_stress.csv",
    "gradual_change_stress.csv",
    "timestamp_tie_stress.csv",
    "stability_region_validation.csv",
    "case_mix_sensitivity.csv",
    "identification_checks.csv",
)


def main() -> None:
    if not LOCK.exists():
        raise RuntimeError("locked Phase 0B policy is missing")
    missing = [name for name in REQUIRED_OUTPUTS if not (OUTPUT.parent / name).is_file()]
    if missing:
        raise RuntimeError(f"required Phase 0B outputs are missing: {missing}")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    lock_payload = json.loads(LOCK.read_text(encoding="utf-8"))
    policy_lock_commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", str(LOCK.relative_to(ROOT))],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    roots = (
        ROOT / "artifacts/phase0b",
        ROOT / "configs/phase0b",
        ROOT / "scripts/phase0b",
        ROOT / "src/coderdrift/phase0b",
        ROOT / "tests/phase0b",
    )
    files = sorted(
        path
        for directory in roots
        for path in directory.rglob("*")
        if path.is_file()
        and path != OUTPUT
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".log"}
        and "tmp" not in path.parts
    )
    write_json(
        OUTPUT,
        {
            "git_revision_before_manifest": revision,
            "lock_basis_commit": lock_payload["lock_basis_commit"],
            "policy_lock_commit": policy_lock_commit,
            "lock_sha256": sha256_path(LOCK),
            "required_outputs": list(REQUIRED_OUTPUTS),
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
