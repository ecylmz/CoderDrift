#!/usr/bin/env python3
"""Compare clean-clone Phase 0C outputs byte-for-byte with the working evidence."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from coderdrift.phase0.benchmark import sha256_path, write_json

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/phase0c/deterministic_rerun.json"
FILES = (
    "real_sequence_depth.csv",
    "corrected_binary_generator_validation.csv",
    "effect_scale_comparison.csv",
    "final_transport_confirmation.csv",
    "final_transport_panel_records.csv",
    "final_stability_confirmation.csv",
    "conditional_family_calibration.csv",
    "phase0c_decision.json",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("clean_root", type=Path)
    arguments = parser.parse_args()
    clean_root = arguments.clean_root.resolve()
    rows = []
    for name in FILES:
        working = ROOT / "artifacts/phase0c" / name
        clean = clean_root / "artifacts/phase0c" / name
        working_hash = sha256_path(working)
        clean_hash = sha256_path(clean)
        rows.append(
            {
                "path": f"artifacts/phase0c/{name}",
                "working_sha256": working_hash,
                "clean_sha256": clean_hash,
                "match": working_hash == clean_hash,
            }
        )
    clean_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=clean_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    write_json(
        OUTPUT,
        {
            "schema_version": "phase0c-deterministic-rerun-1",
            "clean_root": str(clean_root),
            "clean_revision": clean_revision,
            "python_environment_created_with": "uv sync --frozen",
            "raw_data_acquired_with": "uv run python scripts/phase0/acquire_data.py",
            "historical_ignored_logs_staged_for_lock_verification": True,
            "all_quality_gates_passed_before_rerun": True,
            "all_outputs_match": all(bool(row["match"]) for row in rows),
            "files": rows,
        },
    )
    if not all(bool(row["match"]) for row in rows):
        raise RuntimeError("clean Phase 0C outputs did not reproduce byte-for-byte")


if __name__ == "__main__":
    main()
