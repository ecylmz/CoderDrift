#!/usr/bin/env python3
"""Run high-precision locked sequence, family, and dataset-union calibration."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.phase0b.family_simulation import simulate_stable_family
from coderdrift.phase0b.integrity import verify_locked_inputs
from coderdrift.phase0b.policy import Channel, PrimaryPolicy, apply_primary_policy, load_policy
from coderdrift.phase0b.statistics import binomial_bounds, count_summary, dataset_union

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "configs/phase0b/locked_primary.json"
TEMPLATE_PATH = ROOT / "artifacts/phase0b/transport_templates.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0b"


def policy_payload(policy: PrimaryPolicy) -> dict[str, Any]:
    return {
        "minimum_sequence_length": policy.minimum_sequence_length,
        "minimum_segment_rule": policy.minimum_segment_rule,
        "candidate_jump_rule": policy.candidate_jump_rule,
        "stability_support_threshold": policy.stability_support_threshold,
        "stability_replicates": policy.stability_replicates,
        "stability_interval_mass": policy.stability_interval_mass,
        "block_length_rule": policy.block_length_rule,
        "channels": {
            "multipref_peer": {
                "penalty_multiplier": policy.multipref_peer.penalty_multiplier,
                "practical_effect_threshold": policy.multipref_peer.practical_effect_threshold,
            },
            "webcrowd25k_peer": {
                "penalty_multiplier": policy.webcrowd25k_peer.penalty_multiplier,
                "practical_effect_threshold": policy.webcrowd25k_peer.practical_effect_threshold,
            },
            "webcrowd25k_reference": {
                "penalty_multiplier": policy.webcrowd25k_reference.penalty_multiplier,
                "practical_effect_threshold": (
                    policy.webcrowd25k_reference.practical_effect_threshold
                ),
            },
        },
        "primary_dimension": policy.primary_dimension,
        "multipref_family_size": policy.multipref_family_size,
        "webcrowd25k_family_size": policy.webcrowd25k_family_size,
        "family_stress_sizes": list(policy.family_stress_sizes),
        "multipref_family_definition": policy.multipref_family_definition,
        "webcrowd25k_peer_family_definition": policy.webcrowd25k_peer_family_definition,
        "webcrowd25k_reference_family_definition": (policy.webcrowd25k_reference_family_definition),
        "dataset_union_policy": policy.dataset_union_policy,
        "secondary_analysis_policy": policy.secondary_analysis_policy,
    }


def calibration_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    (
        lock_settings,
        policy_values,
        template,
        dataset,
        start,
        stop,
    ) = payload
    policy_file = Path(lock_settings["temporary_policy_path"])
    policy_file.write_text(json.dumps(policy_values), encoding="utf-8")
    policy = load_policy(policy_file)
    policy_file.unlink()
    family_sizes = policy.family_stress_sizes
    max_family = max(family_sizes)
    channels: tuple[Channel, ...] = ("peer",) if dataset == "multipref" else ("peer", "reference")
    empirical_workloads = template[dataset]["eligible_workloads_sorted"]
    workloads = [
        int(empirical_workloads[index % len(empirical_workloads)]) for index in range(max_family)
    ]
    windows = template[dataset]["entry_exit_windows_normalized_sorted"]
    counts: dict[Channel, dict[int, list[int]]] = {
        channel: {size: [] for size in family_sizes} for channel in channels
    }
    sequence_alerts = {channel: 0 for channel in channels}
    sequence_trials = {channel: 0 for channel in channels}
    shared_item_proportion_sum = 0.0
    for study in range(start, stop):
        study_alerts: dict[Channel, list[bool]] = {channel: [] for channel in channels}
        family = simulate_stable_family(
            dataset=dataset,
            workloads=workloads,
            entry_exit_windows=windows,
            seed=int(
                lock_settings["locked_seed_base"]
                + (0 if dataset == "multipref" else 100_000_000)
                + study * 100_000
            ),
            label_distribution=("multipref_overall" if dataset == "multipref" else "webcrowd25k"),
            missing_rate=0.1,
        )
        shared_item_proportion_sum += family.shared_item_proportion
        for sequence_index in range(max_family):
            for channel_index, channel in enumerate(channels):
                values = (
                    family.peer_sequences[sequence_index]
                    if channel == "peer"
                    else family.reference_sequences[sequence_index]
                )
                result = apply_primary_policy(
                    values,
                    policy,
                    dataset=dataset,
                    channel=channel,
                    support_seed=int(
                        lock_settings["resampling_seed_base"]
                        + (0 if dataset == "multipref" else 100_000_000)
                        + study * 100_000
                        + sequence_index * 10
                        + channel_index
                    ),
                )
                study_alerts[channel].append(result.final_alert)
                sequence_alerts[channel] += result.final_alert
                sequence_trials[channel] += 1
        for channel in channels:
            for size in family_sizes:
                counts[channel][size].append(sum(study_alerts[channel][:size]))
    return {
        "dataset": dataset,
        "studies": stop - start,
        "counts": counts,
        "sequence_alerts": sequence_alerts,
        "sequence_trials": sequence_trials,
        "shared_item_proportion_sum": shared_item_proportion_sum,
    }


def bound_fields(successes: int, trials: int) -> dict[str, int | float]:
    bounds = binomial_bounds(successes, trials)
    return {
        "successes": bounds.successes,
        "trials": bounds.trials,
        "estimate": bounds.estimate,
        "two_sided_lower_95": bounds.two_sided_lower_95,
        "two_sided_upper_95": bounds.two_sided_upper_95,
        "one_sided_upper_95": bounds.one_sided_upper_95,
    }


def chunks(total: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + size)) for start in range(0, total, size)]


def main() -> None:
    if not LOCK_PATH.exists():
        raise RuntimeError("locked Phase 0B policy must exist before evaluation")
    settings: dict[str, Any] = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify_locked_inputs(settings, ROOT)
    if settings["locked_stable_studies"] < 5000:
        raise RuntimeError("locked calibration requires at least 5,000 stable studies")
    policy = load_policy(LOCK_PATH)
    templates = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    temporary_root = ROOT / "artifacts/phase0b/tmp"
    temporary_root.mkdir(parents=True, exist_ok=True)
    payloads: list[tuple[Any, ...]] = []
    for dataset_index, dataset in enumerate(("multipref", "webcrowd25k")):
        for chunk_index, (start, stop) in enumerate(chunks(settings["locked_stable_studies"], 25)):
            local_settings = dict(settings)
            local_settings["temporary_policy_path"] = str(
                temporary_root / f"policy-{dataset_index}-{chunk_index}.json"
            )
            payloads.append(
                (
                    local_settings,
                    policy_payload(policy),
                    templates,
                    dataset,
                    start,
                    stop,
                )
            )
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        parts = list(executor.map(calibration_chunk, payloads))

    sequence_rows: list[dict[str, Any]] = []
    family_rows: list[dict[str, Any]] = []
    combined_counts: dict[tuple[str, str, int], list[int]] = {}
    for dataset in ("multipref", "webcrowd25k"):
        dataset_parts = [part for part in parts if part["dataset"] == dataset]
        channels = ("peer",) if dataset == "multipref" else ("peer", "reference")
        actual_size = 64 if dataset == "multipref" else 28
        workloads = templates[dataset]["eligible_workloads_sorted"]
        shared_item_proportion = sum(
            float(part["shared_item_proportion_sum"]) for part in dataset_parts
        ) / sum(int(part["studies"]) for part in dataset_parts)
        for channel in channels:
            for size in policy.family_stress_sizes:
                counts = [
                    count for part in dataset_parts for count in part["counts"][channel][size]
                ]
                combined_counts[(dataset, channel, size)] = counts
                sequence_successes = int(sum(counts))
                sequence_trials = len(counts) * size
                sequence_bounds = binomial_bounds(sequence_successes, sequence_trials)
                sequence_rows.append(
                    {
                        "dataset": dataset,
                        "channel": channel,
                        "family_size_used_for_sequence_pool": size,
                        "actual_primary_family": size == actual_size,
                        "minimum_n": min(workloads),
                        "maximum_n": max(workloads),
                        "joint_assignment_graph_simulation": True,
                        "mean_shared_item_annotation_proportion": shared_item_proportion,
                        **bound_fields(sequence_successes, sequence_trials),
                        "gate_target": 0.05,
                        "gate_applies": size == actual_size,
                        "gate_pass": sequence_bounds.one_sided_upper_95 <= 0.05,
                    }
                )
                events = sum(value > 0 for value in counts)
                target = 0.10 if dataset == "multipref" else 0.05
                bounds = binomial_bounds(events, len(counts))
                family_rows.append(
                    {
                        "dataset": dataset,
                        "channel": channel,
                        "family_size": size,
                        "actual_primary_family": size == actual_size,
                        "joint_assignment_graph_simulation": True,
                        "mean_shared_item_annotation_proportion": shared_item_proportion,
                        **bound_fields(events, len(counts)),
                        **count_summary(np.asarray(counts, dtype=int)),
                        "gate_target": target,
                        "gate_applies": size == actual_size,
                        "gate_pass": bounds.one_sided_upper_95 <= target,
                    }
                )
    union_rows: list[dict[str, Any]] = []
    for size in policy.family_stress_sizes:
        peer = np.asarray(combined_counts[("webcrowd25k", "peer", size)]) > 0
        reference = np.asarray(combined_counts[("webcrowd25k", "reference", size)]) > 0
        union = dataset_union(peer, reference)
        union_counts = np.asarray(
            combined_counts[("webcrowd25k", "peer", size)], dtype=int
        ) + np.asarray(combined_counts[("webcrowd25k", "reference", size)], dtype=int)
        successes = int(union.sum())
        bounds = binomial_bounds(successes, len(union))
        union_rows.append(
            {
                "dataset": "webcrowd25k",
                "family_size": size,
                "actual_primary_family": size == 28,
                "joint_assignment_graph_simulation": True,
                **bound_fields(successes, len(union)),
                "peer_family_events": int(peer.sum()),
                "reference_family_events": int(reference.sum()),
                **{
                    f"dataset_union_{key}": value
                    for key, value in count_summary(union_counts).items()
                },
                "gate_target": 0.10,
                "gate_applies": size == 28,
                "gate_pass": bounds.one_sided_upper_95 <= 0.10,
            }
        )
    pd.DataFrame(sequence_rows).to_csv(
        ARTIFACT_DIR / "sequence_calibration.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(family_rows).to_csv(
        ARTIFACT_DIR / "familywise_calibration.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(union_rows).to_csv(
        ARTIFACT_DIR / "dataset_union_calibration.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    main()
