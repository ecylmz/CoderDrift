#!/usr/bin/env python3
"""Run 5,000 stable joint studies only when a Web primary minimum rises to 500."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.phase0b.family_simulation import simulate_stable_family
from coderdrift.phase0b.policy import apply_primary_policy, load_policy
from coderdrift.phase0b.statistics import binomial_bounds
from coderdrift.phase0c.decision import family_calibration_required, provisional_roles
from coderdrift.phase0c.integrity import verify_phase0c_lock

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/phase0c/locked_confirmation.json"
POLICY_LOCK = ROOT / "configs/phase0b/locked_primary.json"
TEMPLATE = ROOT / "artifacts/phase0b/transport_templates.json"
TRANSPORT = ROOT / "artifacts/phase0c/final_transport_confirmation.csv"
OUTPUT = ROOT / "artifacts/phase0c/conditional_family_calibration.csv"


def chunk(payload: tuple[dict[str, Any], int, int]) -> dict[str, Any]:
    settings, start, stop = payload
    policy = load_policy(POLICY_LOCK)
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))["webcrowd25k"]
    workloads = [int(value) for value in template["eligible_workloads_sorted"]]
    peer_indices = [index for index, workload in enumerate(workloads) if workload >= 500]
    peer_sequence_alerts = 0
    reference_sequence_alerts = 0
    peer_trials = 0
    reference_trials = 0
    peer_family_events = 0
    reference_family_events = 0
    union_events = 0
    peer_false_counts: list[int] = []
    reference_false_counts: list[int] = []
    for study in range(start, stop):
        family = simulate_stable_family(
            dataset="webcrowd25k",
            workloads=workloads,
            entry_exit_windows=template["entry_exit_windows_normalized_sorted"],
            seed=int(settings["family_seed_base"] + study * 100_000),
            label_distribution="webcrowd25k",
            missing_rate=0.1,
        )
        peer_alerts = []
        for sequence_index in peer_indices:
            result = apply_primary_policy(
                family.peer_sequences[sequence_index],
                policy,
                dataset="webcrowd25k",
                channel="peer",
                support_seed=int(
                    settings["family_inner_seed_base"] + study * 100_000 + sequence_index * 2
                ),
            )
            peer_alerts.append(result.final_alert)
        reference_alerts = []
        for sequence_index, values in enumerate(family.reference_sequences):
            result = apply_primary_policy(
                values,
                policy,
                dataset="webcrowd25k",
                channel="reference",
                support_seed=int(
                    settings["family_inner_seed_base"] + study * 100_000 + sequence_index * 2 + 1
                ),
            )
            reference_alerts.append(result.final_alert)
        peer_count = sum(peer_alerts)
        reference_count = sum(reference_alerts)
        peer_false_counts.append(peer_count)
        reference_false_counts.append(reference_count)
        peer_sequence_alerts += peer_count
        reference_sequence_alerts += reference_count
        peer_trials += len(peer_alerts)
        reference_trials += len(reference_alerts)
        peer_event = peer_count > 0
        reference_event = reference_count > 0
        peer_family_events += peer_event
        reference_family_events += reference_event
        union_events += peer_event or reference_event
    return {
        "studies": stop - start,
        "peer_sequence_alerts": peer_sequence_alerts,
        "reference_sequence_alerts": reference_sequence_alerts,
        "peer_trials": peer_trials,
        "reference_trials": reference_trials,
        "peer_family_events": peer_family_events,
        "reference_family_events": reference_family_events,
        "union_events": union_events,
        "peer_false_counts": peer_false_counts,
        "reference_false_counts": reference_false_counts,
        "peer_family_size": len(peer_indices),
        "reference_family_size": len(workloads),
    }


def fields(successes: int, trials: int) -> dict[str, Any]:
    bounds = binomial_bounds(successes, trials)
    return {
        "successes": successes,
        "trials": trials,
        "estimate": bounds.estimate,
        "two_sided_lower_95": bounds.two_sided_lower_95,
        "two_sided_upper_95": bounds.two_sided_upper_95,
        "one_sided_upper_95": bounds.one_sided_upper_95,
    }


def main() -> None:
    settings: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_phase0c_lock(settings, ROOT)
    roles = provisional_roles(pd.read_csv(TRANSPORT))
    if not family_calibration_required(roles):
        pd.DataFrame(
            [
                {
                    "status": "NOT_RUN_POLICY_UNCHANGED",
                    "unit": "not_applicable",
                    "channel": "not_applicable",
                    "minimum_sequence_length": 250,
                    "family_size": np.nan,
                    "successes": 0,
                    "trials": 0,
                    "estimate": np.nan,
                    "two_sided_lower_95": np.nan,
                    "two_sided_upper_95": np.nan,
                    "one_sided_upper_95": np.nan,
                    "gate_target": np.nan,
                    "gate_pass": True,
                }
            ]
        ).to_csv(OUTPUT, index=False, lineterminator="\n")
        return
    studies = int(settings["conditional_stable_joint_studies"])
    if studies != 5000:
        raise RuntimeError("conditional family calibration requires exactly 5,000 studies")
    payloads = [(settings, start, min(studies, start + 10)) for start in range(0, studies, 10)]
    with ProcessPoolExecutor(max_workers=int(settings["worker_processes"])) as executor:
        parts = list(executor.map(chunk, payloads))
    peer_sequence = sum(int(part["peer_sequence_alerts"]) for part in parts)
    reference_sequence = sum(int(part["reference_sequence_alerts"]) for part in parts)
    peer_trials = sum(int(part["peer_trials"]) for part in parts)
    reference_trials = sum(int(part["reference_trials"]) for part in parts)
    peer_events = sum(int(part["peer_family_events"]) for part in parts)
    reference_events = sum(int(part["reference_family_events"]) for part in parts)
    union_events = sum(int(part["union_events"]) for part in parts)
    peer_size = int(parts[0]["peer_family_size"])
    reference_size = int(parts[0]["reference_family_size"])
    specifications = (
        ("sequence", "peer", 500, peer_size, peer_sequence, peer_trials, 0.05),
        (
            "sequence",
            "binary_reference",
            250,
            reference_size,
            reference_sequence,
            reference_trials,
            0.05,
        ),
        ("analysis_family", "peer", 500, peer_size, peer_events, studies, 0.05),
        (
            "analysis_family",
            "binary_reference",
            250,
            reference_size,
            reference_events,
            studies,
            0.05,
        ),
        (
            "dataset_union",
            "peer_and_binary_reference",
            500,
            peer_size + reference_size,
            union_events,
            studies,
            0.10,
        ),
    )
    rows = []
    for unit, channel, minimum, family_size, successes, trials, target in specifications:
        values = fields(successes, trials)
        rows.append(
            {
                "status": "RUN_NEW_PRIMARY_MINIMUM_LENGTH",
                "unit": unit,
                "channel": channel,
                "minimum_sequence_length": minimum,
                "family_size": family_size,
                **values,
                "gate_target": target,
                "gate_pass": values["one_sided_upper_95"] <= target,
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
