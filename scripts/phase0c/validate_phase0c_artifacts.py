#!/usr/bin/env python3
"""Validate required Phase 0C artifacts and terminal execution invariants."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from coderdrift.phase0c.integrity import verify_phase0c_lock

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/phase0c/locked_confirmation.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0c"
REQUIRED = (
    "real_sequence_depth.csv",
    "corrected_binary_generator_validation.csv",
    "effect_scale_comparison.csv",
    "final_transport_confirmation.csv",
    "final_stability_confirmation.csv",
    "conditional_family_calibration.csv",
    "phase0c_decision.json",
)


def main() -> None:
    settings = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_phase0c_lock(settings, ROOT)
    missing = [name for name in REQUIRED if not (ARTIFACT_DIR / name).is_file()]
    if missing:
        raise RuntimeError(f"required Phase 0C artifacts missing: {missing}")
    transport = pd.read_csv(ARTIFACT_DIR / "final_transport_confirmation.csv")
    if len(transport) != 8 or not (transport["outer_simulated_panels"] == 1000).all():
        raise RuntimeError("confirmation must contain exactly eight 1,000-panel cells")
    if set(transport["n"].astype(int)) != {250, 500}:
        raise RuntimeError("confirmation lengths must be exactly 250 and 500")
    if set(transport["latent_delta_error"].astype(float)) != {0.30, 0.45}:
        raise RuntimeError("confirmation effects must be exactly 0.30 and 0.45")
    stability = pd.read_csv(ARTIFACT_DIR / "final_stability_confirmation.csv")
    if len(stability) != 8:
        raise RuntimeError("stability output must contain one record per principal cell")
    run = stability[stability["execution_status"].str.startswith("RUN_")]
    if not (run["inner_replications_per_raw_alerted_panel"] == 250).all():
        raise RuntimeError("viable cells must use exactly 250 inner replications")
    skipped = stability[~stability["execution_status"].str.startswith("RUN_")]
    if not (skipped["inner_replications_per_raw_alerted_panel"] == 0).all():
        raise RuntimeError("nonviable cells must not run inner stability validation")
    historical_diff = subprocess.run(
        [
            "git",
            "diff",
            "phase0b/transport-calibration",
            "--",
            "configs/phase0",
            "configs/phase0b",
            "artifacts/phase0",
            "artifacts/phase0b",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if historical_diff:
        raise RuntimeError("historical Phase 0 or Phase 0B evidence was modified")


if __name__ == "__main__":
    main()
