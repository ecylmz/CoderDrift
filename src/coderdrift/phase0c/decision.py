"""Prespecified Phase 0C channel-role and conditional-execution decisions."""

from __future__ import annotations

from typing import Any

import pandas as pd


def raw_stability_screen(cell_frame: pd.DataFrame) -> tuple[bool, str]:
    """Skip inner work only when a raw upper bound makes the final gate impossible."""
    recall = float(cell_frame["raw_pelt_alert"].mean())
    alerted = cell_frame[cell_frame["raw_pelt_alert"]]
    location = (
        float(alerted["raw_normalized_location_error"].median())
        if not alerted.empty
        else float("inf")
    )
    unchanged_rate = float(cell_frame["unchanged_coder_raw_alert_count"].sum()) / (
        4 * len(cell_frame)
    )
    if recall < 0.80:
        return False, "NOT_RUN_RAW_RECALL_UPPER_BOUND_BELOW_0.80"
    if location > 0.10:
        return False, "NOT_RUN_RAW_LOCATION_ABOVE_0.10"
    if unchanged_rate > 0.05:
        return False, "NOT_RUN_UNCHANGED_CODER_RAW_RATE_ABOVE_0.05"
    return True, "RUN_RAW_SCREEN_CAN_STILL_MEET_FINAL_GATE"


def minimum_passing_length(frame: pd.DataFrame, channel: str) -> int | None:
    """Return the first length where both locked effects pass the complete cell gate."""
    channel_rows = frame[frame["channel"] == channel]
    for n in (250, 500):
        rows = channel_rows[channel_rows["n"] == n]
        if set(rows["latent_delta_error"].astype(float)) == {0.30, 0.45} and bool(
            rows["stability_viable"].astype(bool).all()
        ):
            return n
    return None


def provisional_roles(frame: pd.DataFrame) -> dict[str, Any]:
    peer_minimum = minimum_passing_length(frame, "peer")
    reference_minimum = minimum_passing_length(frame, "binary_reference")
    return {
        "multipref_overall_peer": {
            "role": "primary",
            "minimum_sequence_length": 250,
            "basis": "authoritative Phase 0B actual-structure evidence",
        },
        "webcrowd25k_peer": {
            "role": "primary" if peer_minimum is not None else "secondary_descriptive",
            "minimum_sequence_length": peer_minimum,
            "basis": "Phase 0C balanced complete-panel confirmation",
        },
        "webcrowd25k_binary_reference": {
            "role": "primary" if reference_minimum is not None else "secondary_experimental",
            "minimum_sequence_length": reference_minimum,
            "basis": "Phase 0C corrected binary-reference confirmation",
        },
    }


def family_calibration_required(roles: dict[str, Any]) -> bool:
    """Calibration is conditional only on a newly raised primary minimum length."""
    return any(
        details["role"] == "primary" and details["minimum_sequence_length"] == 500
        for key, details in roles.items()
        if key.startswith("webcrowd25k_")
    )
