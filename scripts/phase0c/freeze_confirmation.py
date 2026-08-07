#!/usr/bin/env python3
"""Prospectively freeze the final Phase 0C cells before any confirmation outcome."""

from __future__ import annotations

import subprocess
from pathlib import Path

from coderdrift.phase0.benchmark import sha256_path, write_json

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "configs/phase0c/locked_confirmation.json"


def hashes(paths: list[Path]) -> dict[str, str]:
    return {
        str(path.relative_to(ROOT)): sha256_path(path)
        for path in sorted(paths)
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    }


def main() -> None:
    if OUTPUT.exists():
        raise RuntimeError("Phase 0C confirmation is already locked; refusing to overwrite")
    scientific_inputs = [
        ROOT / "configs/phase0b/locked_primary.json",
        ROOT / "artifacts/phase0b/transport_templates.json",
        ROOT / "src/coderdrift/phase0c/simulation.py",
        ROOT / "src/coderdrift/phase0c/depth.py",
        ROOT / "src/coderdrift/phase0c/decision.py",
        ROOT / "src/coderdrift/phase0c/integrity.py",
        ROOT / "scripts/phase0c/audit_real_sequence_depth.py",
        ROOT / "scripts/phase0c/run_final_confirmation.py",
        ROOT / "scripts/phase0c/run_conditional_family_calibration.py",
        ROOT / "scripts/phase0c/build_decision.py",
        ROOT / "scripts/phase0c/validate_phase0c_artifacts.py",
        *sorted((ROOT / "tests/phase0c").glob("*.py")),
    ]
    historical = [
        path
        for relative in (
            "configs/phase0",
            "configs/phase0b",
            "artifacts/phase0",
            "artifacts/phase0b",
        )
        for path in (ROOT / relative).rglob("*")
        if path.is_file()
    ]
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
            "schema_version": "phase0c-lock-1",
            "lock_date_utc": "2026-08-02",
            "lock_basis_commit": revision,
            "phase0b_policy_sha256": sha256_path(ROOT / "configs/phase0b/locked_primary.json"),
            "detector_policy_changed": False,
            "post_lock_parameter_tuning_permitted": False,
            "observational_temporal_outcomes_inspected": False,
            "channels": ["webcrowd25k_peer", "webcrowd25k_binary_reference"],
            "sequence_lengths": [250, 500],
            "latent_delta_errors": [0.30, 0.45],
            "principal_cell_count": 8,
            "change_fraction": 0.5,
            "target_pre_error_probability": 0.10,
            "stable_peer_error_probability": 0.10,
            "reference_pre_error_probability": 0.05,
            "outer_simulated_panels": 1000,
            "stability_inner_replicates": 250,
            "stability_support_threshold": 0.60,
            "stability_raw_screen_recall_lower_bound": 0.80,
            "maximum_median_normalized_location_error": 0.10,
            "maximum_unchanged_coder_false_alert_probability": 0.05,
            "conditional_stable_joint_studies": 5000,
            "generator_validation_n": 200000,
            "worker_processes": 48,
            "validation_seed_base": 7_000_001_410_000_000_000,
            "outer_seed_base": 8_000_001_610_000_000_000,
            "inner_seed_base": 9_000_001_810_000_000_000,
            "family_seed_base": 10_000_002_010_000_000_000,
            "family_inner_seed_base": 11_000_002_210_000_000_000,
            "conditional_stability_rule": (
                "run 250 inner replications only when raw recall, as an upper bound on final "
                "recall, is at least 0.80; raw median normalized location error is at most "
                "0.10; and unchanged-coder raw alert probability is at most 0.05"
            ),
            "conditional_family_rule": (
                "run 5,000 stable joint studies only if a WebCrowd25K channel becomes primary "
                "at a new n>=500 minimum"
            ),
            "locked_input_hashes": hashes(scientific_inputs),
            "historical_evidence_hashes": hashes(historical),
        },
    )


if __name__ == "__main__":
    main()
