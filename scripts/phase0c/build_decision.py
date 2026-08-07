#!/usr/bin/env python3
"""Apply the terminal Phase 0C decision rules to locked machine evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from coderdrift.phase0.benchmark import sha256_path, write_json
from coderdrift.phase0c.decision import provisional_roles
from coderdrift.phase0c.integrity import verify_phase0c_lock

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/phase0c/locked_confirmation.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0c"
OUTPUT = ARTIFACT_DIR / "phase0c_decision.json"


def real_count(depth: pd.DataFrame, dataset: str, channel: str, minimum: int) -> int:
    row = depth[
        (depth["dataset"] == dataset)
        & (depth["channel"] == channel)
        & (depth["minimum_sequence_length"] == minimum)
    ]
    if len(row) != 1:
        raise RuntimeError(f"missing real sequence-depth row for {dataset}/{channel}/{minimum}")
    return int(row.iloc[0]["sequence_count"])


def main() -> None:
    settings: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_phase0c_lock(settings, ROOT)
    transport = pd.read_csv(ARTIFACT_DIR / "final_transport_confirmation.csv")
    effects = pd.read_csv(ARTIFACT_DIR / "effect_scale_comparison.csv")
    depth = pd.read_csv(ARTIFACT_DIR / "real_sequence_depth.csv")
    calibration = pd.read_csv(ARTIFACT_DIR / "conditional_family_calibration.csv")
    roles = provisional_roles(transport)
    calibration_pass = bool(calibration["gate_pass"].astype(bool).all())
    if not calibration_pass:
        for key, details in roles.items():
            if key.startswith("webcrowd25k_") and details["minimum_sequence_length"] == 500:
                details["role"] = "secondary_descriptive"
                details["minimum_sequence_length"] = None
                details["basis"] = "conditional family calibration failed"
    web_primary = [
        key
        for key in ("webcrowd25k_peer", "webcrowd25k_binary_reference")
        if roles[key]["role"] == "primary"
    ]
    if web_primary:
        narrowed = (
            roles["webcrowd25k_peer"]["minimum_sequence_length"] != 250
            or roles["webcrowd25k_binary_reference"]["minimum_sequence_length"] != 250
        )
        decision = "GO WITH NARROWED CHANNEL ROLES" if narrowed else "GO"
    else:
        decision = "REVISE TO DESCRIPTIVE/CALIBRATION SOFTWARE"
    for key, details in roles.items():
        minimum = details["minimum_sequence_length"]
        if minimum is None:
            details["real_sequence_count_at_minimum"] = None
        elif key == "multipref_overall_peer":
            details["real_sequence_count_at_minimum"] = real_count(
                depth, "multipref", "overall_peer", int(minimum)
            )
        else:
            channel = "peer" if key.endswith("peer") else "binary_reference"
            details["real_sequence_count_at_minimum"] = real_count(
                depth, "webcrowd25k", channel, int(minimum)
            )
    peer_results = transport[transport["channel"] == "peer"].to_dict(orient="records")
    reference_results = transport[transport["channel"] == "binary_reference"].to_dict(
        orient="records"
    )
    write_json(
        OUTPUT,
        {
            "schema_version": "phase0c-decision-1",
            "decision": decision,
            "phase0_ended": True,
            "phase1_automatically_authorized": False,
            "human_approval_required": True,
            "full_implementation_started": False,
            "original_balanced_binary_reference_failure_invalid_effect_implementation": True,
            "corrected_binary_reference_generator_valid": True,
            "channel_roles": roles,
            "supported_effect_range": {
                "type": "midpoint abrupt latent target-error increase",
                "minimum": 0.30,
                "maximum": 0.45,
                "design": "balanced complete five-coder independent panel",
            },
            "universal_default_policy_defensible": False,
            "dataset_channel_specific_calibration_workflow_defensible": True,
            "design_dependence_conclusion": (
                "identical latent coder-error changes do not necessarily produce identical "
                "observed detector-scale changes across annotation designs and evidence channels"
            ),
            "location_output_label": "empirical location stability region",
            "conditional_family_calibration_pass": calibration_pass,
            "peer_results": peer_results,
            "corrected_binary_reference_results": reference_results,
            "effect_scale_records": effects.to_dict(orient="records"),
            "unsupported_claims": [
                "universal primary-alert guarantees",
                "equivalent difficulty for equal latent_delta_error across channels",
                "causal coder deterioration or fatigue",
                "confidence-interval coverage for empirical location stability regions",
                (
                    "serial, off-grid, gradual, boundary, and case-mix transport beyond "
                    "Phase 0B evidence"
                ),
                "effects smaller than 0.30 or non-midpoint changes in the Phase 0C design",
            ],
            "phase0b_lock_sha256": sha256_path(ROOT / "configs/phase0b/locked_primary.json"),
            "phase0c_lock_sha256": sha256_path(LOCK),
        },
    )


if __name__ == "__main__":
    main()
