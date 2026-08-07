#!/usr/bin/env python3
"""Freeze the selected complete policy before any Phase 0B locked seed is touched."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from coderdrift.phase0.benchmark import sha256_path, write_json
from coderdrift.phase0b.policy import load_policy, validate_disjoint_seed_namespaces

ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT_CONFIG = ROOT / "configs/phase0b/development.json"
DEVELOPMENT_CANDIDATES = ROOT / "artifacts/phase0b/development_policy_candidates.csv"
DEVELOPMENT_SELECTION = ROOT / "artifacts/phase0b/development_selection.json"
LOCK_PATH = ROOT / "configs/phase0b/locked_primary.json"
ARTIFACT_LOCK_PATH = ROOT / "artifacts/phase0b/locked_primary.json"
SEED_BASES = {
    "locked_seed_base": 2_000_000_410_000_000_000,
    "resampling_seed_base": 3_000_000_610_000_000_000,
    "transport_stress_seed_base": 4_000_000_810_000_000_000,
    "stability_validation_seed_base": 5_000_001_010_000_000_000,
    "identification_seed_base": 6_000_001_210_000_000_000,
}


def validate_seed_namespaces(development_seed_base: int) -> None:
    bases = {"development_seed_base": development_seed_base, **SEED_BASES}
    namespaces = validate_disjoint_seed_namespaces(bases)
    if namespaces["development_seed_base"] != 1:
        raise ValueError("development seed base must use namespace 1")


def source_hashes() -> dict[str, str]:
    paths = sorted(
        [
            *(ROOT / "src/coderdrift/phase0b").glob("*.py"),
            ROOT / "scripts/phase0b/run_locked_calibration.py",
            ROOT / "scripts/phase0b/run_transport_performance.py",
            ROOT / "scripts/phase0b/run_stability_validation.py",
            ROOT / "scripts/phase0b/run_sensitivity_identification.py",
        ]
    )
    return {str(path.relative_to(ROOT)): sha256_path(path) for path in paths}


def main() -> None:
    if LOCK_PATH.exists() or ARTIFACT_LOCK_PATH.exists():
        raise RuntimeError("Phase 0B policy already exists; refusing to overwrite the lock")
    for path in (DEVELOPMENT_CANDIDATES, DEVELOPMENT_SELECTION):
        if not path.exists():
            raise RuntimeError(f"development artifact is missing: {path}")
    development_settings: dict[str, Any] = json.loads(
        DEVELOPMENT_CONFIG.read_text(encoding="utf-8")
    )
    validate_seed_namespaces(int(development_settings["development_seed_base"]))
    selection: dict[str, Any] = json.loads(DEVELOPMENT_SELECTION.read_text(encoding="utf-8"))
    winner = selection["complete_policy_selection"]["winner"]
    detectors = selection["selected_detectors"]
    basis_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    payload: dict[str, Any] = {
        "policy_schema_version": "phase0b-1",
        "lock_date_utc": "2026-08-01",
        "lock_basis_commit": basis_commit,
        "minimum_sequence_length": 250,
        "minimum_segment_rule": "max_20_ceil_0.10n",
        "candidate_jump_rule": "max_1_floor_n_over_50",
        "stability_support_threshold": winner["stability_support_threshold"],
        "stability_replicates": 250,
        "stability_interval_mass": 0.90,
        "block_length_rule": winner["block_length_rule"],
        "channels": {
            "multipref_peer": detectors["multipref_peer"],
            "webcrowd25k_peer": detectors["webcrowd25k_peer"],
            "webcrowd25k_reference": detectors["webcrowd25k_reference"],
        },
        "primary_dimension": "overall",
        "multipref_family_size": 64,
        "webcrowd25k_family_size": 28,
        "family_stress_sizes": [28, 50, 64],
        "multipref_family_definition": (
            "all primary-eligible MultiPref evaluator sequences for the overall dimension, "
            "peer-relative evidence channel, and primary scalar metric"
        ),
        "webcrowd25k_peer_family_definition": (
            "all primary-eligible WebCrowd25K worker sequences for the ordinal peer-relative "
            "evidence channel and primary scalar metric"
        ),
        "webcrowd25k_reference_family_definition": (
            "all primary-eligible WebCrowd25K worker sequences for the binary external-reference "
            "evidence channel and primary scalar metric"
        ),
        "dataset_union_policy": (
            "WebCrowd25K peer and reference families are co-primary; each one-sided 95% family "
            "upper bound must be <=0.05 and their paired empirical union upper bound must be <=0.10"
        ),
        "secondary_analysis_policy": (
            "MultiPref helpfulness, truthfulness, harmlessness, expert/normal subgroups, category "
            "localization, and case-mix adjustment are secondary and create no additional primary "
            "alert family"
        ),
        **SEED_BASES,
        "locked_stable_studies": 5000,
        "transport_performance_replicates": 150,
        "stability_outer_replicates": 1000,
        "stability_inner_replicates": 250,
        "sensitivity_replicates": 300,
        "worker_processes": 48,
        "observational_temporal_outcomes_inspected_before_lock": False,
        "development_input_hashes": {
            "development_config": sha256_path(DEVELOPMENT_CONFIG),
            "development_policy_candidates": sha256_path(DEVELOPMENT_CANDIDATES),
            "development_selection": sha256_path(DEVELOPMENT_SELECTION),
            "prior_art_matrix": sha256_path(ROOT / "artifacts/phase0b/prior_art_matrix.csv"),
            "transport_templates": sha256_path(ROOT / "artifacts/phase0b/transport_templates.json"),
            "multipref_suitability": sha256_path(
                ROOT / "artifacts/phase0/multipref_suitability.json"
            ),
            "webcrowd25k_suitability": sha256_path(
                ROOT / "artifacts/phase0/webcrowd25k_suitability.json"
            ),
        },
        "locked_script_hashes": source_hashes(),
    }
    write_json(LOCK_PATH, payload)
    load_policy(LOCK_PATH)
    write_json(ARTIFACT_LOCK_PATH, payload)


if __name__ == "__main__":
    main()
