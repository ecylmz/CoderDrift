#!/usr/bin/env python3
"""Evaluate locked power and prespecified transport stresses after the complete policy."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from coderdrift.phase0.detection import detect_pelt
from coderdrift.phase0b.integrity import verify_locked_inputs
from coderdrift.phase0b.policy import apply_primary_policy, load_policy
from coderdrift.phase0b.simulation import TransportSpec, simulate_sequence

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "configs/phase0b/locked_primary.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0b"


def condition(
    group: str,
    dataset: str,
    channel: str,
    design: str,
    label_distribution: str,
    *,
    n: int,
    effect: float,
    shape: str = "abrupt",
    location: float = 0.5,
    missing: float = 0.0,
    serial_rho: float = 0.0,
    tie_rate: float = 0.0,
    tie_rule: str = "none",
    primary_family: bool = True,
    assignment_mode: str | None = None,
) -> dict[str, Any]:
    return {
        "artifact_group": group,
        "dataset": dataset,
        "channel": channel,
        "dataset_design": design,
        "label_distribution": label_distribution,
        "n": n,
        "delta_error": effect,
        "change_shape": shape,
        "change_fraction": location,
        "missing_rate": missing,
        "serial_rho": serial_rho,
        "tie_rate": tie_rate,
        "tie_rule": tie_rule,
        "primary_family_included": primary_family,
        "assignment_mode": assignment_mode or design,
    }


def principal_conditions() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    channels = (
        ("multipref", "peer", "balanced", "balanced"),
        ("multipref", "peer", "multipref", "multipref_overall"),
        ("webcrowd25k", "peer", "balanced", "balanced"),
        ("webcrowd25k", "peer", "webcrowd25k", "webcrowd25k"),
        ("webcrowd25k", "reference", "balanced", "balanced"),
        ("webcrowd25k", "reference", "webcrowd25k", "webcrowd25k"),
    )
    for dataset, channel, design, labels in channels:
        for n in (100, 250, 500):
            for effect in (0.20, 0.30, 0.45):
                rows.append(
                    condition(
                        "transport_performance",
                        dataset,
                        channel,
                        design,
                        labels,
                        n=n,
                        effect=effect,
                        missing=0.1 if design != "balanced" else 0.0,
                    )
                )
    return rows


def stress_conditions() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, channel, labels in (
        ("multipref", "peer", "balanced"),
        ("webcrowd25k", "peer", "balanced"),
        ("webcrowd25k", "reference", "balanced"),
    ):
        rows.append(
            condition(
                "assignment_graph_stress",
                dataset,
                channel,
                "balanced",
                labels,
                n=250,
                effect=0.30,
                assignment_mode="complete_balanced_panel",
            )
        )
    for missing in (0.0, 0.1, 0.3):
        for dataset, channel, design, labels in (
            ("multipref", "peer", "multipref", "multipref_overall"),
            ("webcrowd25k", "peer", "webcrowd25k", "webcrowd25k"),
            ("webcrowd25k", "reference", "webcrowd25k", "webcrowd25k"),
        ):
            rows.append(
                condition(
                    "assignment_graph_stress",
                    dataset,
                    channel,
                    design,
                    labels,
                    n=250,
                    effect=0.30,
                    missing=missing,
                    assignment_mode="empirical_overlap_with_rotating_peer_pool",
                )
            )
    for dataset, channel, design, labels, workloads in (
        ("multipref", "peer", "multipref", "multipref_overall", (254, 399, 822)),
        ("webcrowd25k", "peer", "webcrowd25k", "webcrowd25k", (250, 705, 1795)),
        ("webcrowd25k", "reference", "webcrowd25k", "webcrowd25k", (250, 705, 1795)),
    ):
        for n in workloads:
            rows.append(
                condition(
                    "assignment_graph_stress",
                    dataset,
                    channel,
                    design,
                    labels,
                    n=n,
                    effect=0.30,
                    missing=0.1,
                    assignment_mode="empirical_unequal_workload_entry_exit",
                )
            )
    for dimension in ("overall", "helpful", "truthful", "harmless"):
        for effect in (0.30, 0.45):
            rows.append(
                condition(
                    "label_distribution_stress",
                    "multipref",
                    "peer",
                    "multipref",
                    f"multipref_{dimension}",
                    n=250,
                    effect=effect,
                    missing=0.1,
                    primary_family=dimension == "overall",
                )
            )
    for shape in ("abrupt", "reference_noise_only"):
        for effect in (0.30, 0.45):
            rows.append(
                condition(
                    "binary_reference_stress",
                    "webcrowd25k",
                    "reference",
                    "webcrowd25k",
                    "webcrowd25k",
                    n=250,
                    effect=effect,
                    shape=shape,
                    missing=0.1,
                )
            )
    for location in (0.25, 0.40, 0.50, 0.60, 0.75):
        for effect in (0.30, 0.45):
            for dataset, channel, design, labels in (
                ("multipref", "peer", "multipref", "multipref_overall"),
                ("webcrowd25k", "peer", "webcrowd25k", "webcrowd25k"),
                ("webcrowd25k", "reference", "webcrowd25k", "webcrowd25k"),
            ):
                rows.append(
                    condition(
                        "change_location_stress",
                        dataset,
                        channel,
                        design,
                        labels,
                        n=250,
                        effect=effect,
                        location=location,
                        missing=0.1,
                    )
                )
    for shape in (
        "gradual",
        "temporary",
        "two_change",
        "shared_change",
        "prevalence_only",
        "difficulty_only",
        "reference_noise_only",
    ):
        for dataset, channel, design, labels in (
            ("multipref", "peer", "multipref", "multipref_overall"),
            ("webcrowd25k", "peer", "webcrowd25k", "webcrowd25k"),
            ("webcrowd25k", "reference", "webcrowd25k", "webcrowd25k"),
        ):
            rows.append(
                condition(
                    "gradual_change_stress",
                    dataset,
                    channel,
                    design,
                    labels,
                    n=250,
                    effect=0.30,
                    shape=shape,
                    missing=0.1,
                )
            )
    for tie_rule in ("row_id", "random_within_second"):
        for resolution in range(5 if tie_rule == "random_within_second" else 1):
            for channel in ("peer", "reference"):
                row = condition(
                    "timestamp_tie_stress",
                    "webcrowd25k",
                    channel,
                    "webcrowd25k",
                    "webcrowd25k",
                    n=250,
                    effect=0.30,
                    location=0.41,
                    missing=0.1,
                    tie_rate=0.012,
                    tie_rule=tie_rule,
                )
                row["tie_resolution"] = resolution
                row["tie_panel_key"] = 0
                rows.append(row)
    return rows


def evaluate_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    settings, cell_index, cell, start, stop = payload
    policy = load_policy(LOCK_PATH)
    dataset = cell["dataset"]
    channel = cell["channel"]
    detector = policy.channel_policy(dataset, channel).detector()
    raw_alerts = 0
    final_alerts = 0
    control_raw_alerts = 0
    control_final_alerts = 0
    supports: list[float] = []
    location_errors: list[float] = []
    delays: list[int] = []
    widths: list[float] = []
    effects: list[float] = []
    true_inclusions = 0
    final_by_batch: list[int] = []
    mean_peer_counts: list[float] = []
    unique_peer_identities: list[int] = []
    peer_identity_switches: list[int] = []
    for replicate in range(start, stop):
        if cell["artifact_group"] == "timestamp_tie_stress":
            seed = int(
                settings["transport_stress_seed_base"]
                + 400_000_000
                + (0 if channel == "peer" else 1_000_000)
                + replicate
            )
            tie_resolution_seed = int(
                settings["transport_stress_seed_base"]
                + 450_000_000
                + int(cell.get("tie_resolution", 0)) * 1_000_000
                + replicate
            )
        else:
            seed = int(settings["transport_stress_seed_base"] + cell_index * 1_000_000 + replicate)
            tie_resolution_seed = None
        panel = simulate_sequence(
            TransportSpec(
                dataset_design=cell["dataset_design"],
                n=cell["n"],
                seed=seed,
                change_shape=cell["change_shape"],
                change_fraction=cell["change_fraction"],
                delta_error=cell["delta_error"],
                label_distribution=cell["label_distribution"],
                missing_rate=cell["missing_rate"],
                serial_rho=cell["serial_rho"],
                tie_rate=cell["tie_rate"],
                tie_rule=cell["tie_rule"],
                tie_resolution_seed=tie_resolution_seed,
            )
        )
        mean_peer_counts.append(float(np.mean(panel.peer_counts)))
        unique_peer_identities.append(panel.unique_peer_identities)
        peer_identity_switches.append(panel.peer_identity_switches)
        values = panel.peer if channel == "peer" else panel.reference
        raw = detect_pelt(values, detector)
        raw_alerts += raw.alert
        support_seed = (
            int(
                settings["resampling_seed_base"]
                + 400_000_000
                + (0 if channel == "peer" else 1_000_000)
                + replicate
            )
            if cell["artifact_group"] == "timestamp_tie_stress"
            else int(settings["resampling_seed_base"] + cell_index * 1_000_000 + replicate)
        )
        result = apply_primary_policy(
            values,
            policy,
            dataset=dataset,
            channel=channel,
            support_seed=support_seed,
        )
        final_alerts += result.final_alert
        final_by_batch.append(int(result.final_alert))
        if result.raw is not None and result.raw.alert:
            supports.append(result.support_probability)
        if result.final_alert and result.raw is not None and result.raw.location is not None:
            location_errors.append(abs(result.raw.location - panel.change_index) / cell["n"])
            delays.append(result.raw.location - panel.change_index)
            if result.raw.effect is not None:
                effects.append(result.raw.effect)
            if result.stability_lower is not None and result.stability_upper is not None:
                widths.append((result.stability_upper - result.stability_lower) / cell["n"])
                true_inclusions += (
                    result.stability_lower <= panel.change_index <= result.stability_upper
                )
        for control_index in range(4):
            control_seed = int(
                settings["transport_stress_seed_base"]
                + 500_000_000
                + cell_index * 10_000_000
                + replicate * 10
                + control_index
            )
            control_panel = simulate_sequence(
                TransportSpec(
                    dataset_design=cell["dataset_design"],
                    n=cell["n"],
                    seed=control_seed,
                    change_shape="stable",
                    label_distribution=cell["label_distribution"],
                    missing_rate=cell["missing_rate"],
                    serial_rho=cell["serial_rho"],
                    tie_rate=cell["tie_rate"],
                    tie_rule=cell["tie_rule"],
                )
            )
            control_values = control_panel.peer if channel == "peer" else control_panel.reference
            control_raw = detect_pelt(control_values, detector)
            control_raw_alerts += control_raw.alert
            control = apply_primary_policy(
                control_values,
                policy,
                dataset=dataset,
                channel=channel,
                support_seed=int(
                    settings["resampling_seed_base"]
                    + 500_000_000
                    + cell_index * 10_000_000
                    + replicate * 10
                    + control_index
                ),
            )
            control_final_alerts += control.final_alert
    return {
        "cell_index": cell_index,
        "start": start,
        "stop": stop,
        "raw_alerts": raw_alerts,
        "final_alerts": final_alerts,
        "control_raw_alerts": control_raw_alerts,
        "control_final_alerts": control_final_alerts,
        "supports": supports,
        "location_errors": location_errors,
        "delays": delays,
        "widths": widths,
        "effects": effects,
        "true_inclusions": true_inclusions,
        "final_by_batch": final_by_batch,
        "mean_peer_counts": mean_peer_counts,
        "unique_peer_identities": unique_peer_identities,
        "peer_identity_switches": peer_identity_switches,
    }


def chunks(total: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + size)) for start in range(0, total, size)]


def lookup_familywise() -> dict[tuple[str, str], float]:
    frame = pd.read_csv(ARTIFACT_DIR / "familywise_calibration.csv")
    actual = frame[frame["actual_primary_family"]]
    return {
        (str(row.dataset), str(row.channel)): float(cast(Any, row.estimate))
        for row in actual.itertuples(index=False)
    }


def summarize(
    cells: list[dict[str, Any]], parts: list[dict[str, Any]], replicates: int
) -> pd.DataFrame:
    familywise = lookup_familywise()
    rows: list[dict[str, Any]] = []
    for cell_index, cell in enumerate(cells):
        cell_parts = sorted(
            (part for part in parts if part["cell_index"] == cell_index),
            key=lambda part: part["start"],
        )
        raw = sum(int(part["raw_alerts"]) for part in cell_parts)
        final = sum(int(part["final_alerts"]) for part in cell_parts)
        control_raw = sum(int(part["control_raw_alerts"]) for part in cell_parts)
        control_final = sum(int(part["control_final_alerts"]) for part in cell_parts)
        supports = [value for part in cell_parts for value in part["supports"]]
        errors = [value for part in cell_parts for value in part["location_errors"]]
        delays = [value for part in cell_parts for value in part["delays"]]
        widths = [value for part in cell_parts for value in part["widths"]]
        effects = [value for part in cell_parts for value in part["effects"]]
        batch_flags = [value for part in cell_parts for value in part["final_by_batch"]]
        mean_peer_counts = [value for part in cell_parts for value in part["mean_peer_counts"]]
        unique_peer_identities = [
            value for part in cell_parts for value in part["unique_peer_identities"]
        ]
        peer_identity_switches = [
            value for part in cell_parts for value in part["peer_identity_switches"]
        ]
        batch_recalls = [
            float(np.mean(batch_flags[start : start + 20]))
            for start in range(0, len(batch_flags), 20)
        ]
        total_alerts = final + control_final
        rows.append(
            {
                **cell,
                "replicates": replicates,
                "raw_pelt_recall": raw / replicates,
                "final_policy_recall": final / replicates,
                "recall_batch_p10": float(np.quantile(batch_recalls, 0.1)),
                "precision": final / total_alerts if total_alerts else np.nan,
                "sequence_false_alert_probability": control_final / (replicates * 4),
                "raw_sequence_false_alert_probability": control_raw / (replicates * 4),
                "familywise_false_alert_probability": familywise[
                    (cell["dataset"], cell["channel"])
                ],
                "median_detection_delay": float(np.median(delays)) if delays else np.nan,
                "median_normalized_location_error": (
                    float(np.median(errors)) if errors else np.nan
                ),
                "p90_normalized_location_error": (
                    float(np.quantile(errors, 0.9)) if errors else np.nan
                ),
                "median_estimated_metric_effect": (
                    float(np.median(effects)) if effects else np.nan
                ),
                "mean_stability_support": float(np.mean(supports)) if supports else 0.0,
                "stability_qualification_probability": final / replicates,
                "conditional_true_location_inclusion": (
                    sum(int(part["true_inclusions"]) for part in cell_parts) / final
                    if final
                    else np.nan
                ),
                "median_normalized_location_region_width": (
                    float(np.median(widths)) if widths else np.nan
                ),
                "coder_attribution_precision": final / total_alerts if total_alerts else np.nan,
                "peer_alert_probability": final / replicates
                if cell["channel"] == "peer"
                else np.nan,
                "reference_alert_probability": (
                    final / replicates if cell["channel"] == "reference" else np.nan
                ),
                "mean_simulated_peer_count": float(np.mean(mean_peer_counts)),
                "median_unique_peer_identities": float(np.median(unique_peer_identities)),
                "median_peer_identity_switches": float(np.median(peer_identity_switches)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    settings: dict[str, Any] = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify_locked_inputs(settings, ROOT)
    load_policy(LOCK_PATH)
    cells = principal_conditions() + stress_conditions()
    replicates = int(settings["transport_performance_replicates"])
    payloads = [
        (settings, cell_index, cell, start, stop)
        for cell_index, cell in enumerate(cells)
        for start, stop in chunks(replicates, 10)
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        parts = list(executor.map(evaluate_chunk, payloads))
    summary = summarize(cells, parts, replicates)
    for group, filename in (
        ("transport_performance", "transport_performance.csv"),
        ("assignment_graph_stress", "assignment_graph_stress.csv"),
        ("label_distribution_stress", "label_distribution_stress.csv"),
        ("binary_reference_stress", "binary_reference_stress.csv"),
        ("change_location_stress", "change_location_stress.csv"),
        ("gradual_change_stress", "gradual_change_stress.csv"),
        ("timestamp_tie_stress", "timestamp_tie_stress.csv"),
    ):
        summary[summary["artifact_group"] == group].to_csv(
            ARTIFACT_DIR / filename, index=False, lineterminator="\n"
        )


if __name__ == "__main__":
    main()
