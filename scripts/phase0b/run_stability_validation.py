#!/usr/bin/env python3
"""Validate empirical location stability regions under locked transport conditions."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.phase0.detection import detect_pelt
from coderdrift.phase0b.integrity import verify_locked_inputs
from coderdrift.phase0b.policy import apply_primary_policy, load_policy
from coderdrift.phase0b.simulation import TransportSpec, simulate_sequence

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "configs/phase0b/locked_primary.json"
OUTPUT = ROOT / "artifacts/phase0b/stability_region_validation.csv"


def make_conditions() -> list[dict[str, Any]]:
    channels = (
        ("multipref", "peer", "multipref_overall"),
        ("webcrowd25k", "peer", "webcrowd25k"),
        ("webcrowd25k", "reference", "webcrowd25k"),
    )
    rows: list[dict[str, Any]] = []
    for dataset, channel, labels in channels:
        for effect in (0.30, 0.45):
            rows.append(
                {
                    "condition": f"principal_delta_error_{effect:.2f}",
                    "dataset": dataset,
                    "channel": channel,
                    "labels": labels,
                    "shape": "abrupt",
                    "effect": effect,
                    "location": 0.5,
                    "missing": 0.1,
                    "serial_rho": 0.0,
                }
            )
        for name, shape, effect, location, missing, serial in (
            ("stable_S0", "stable", 0.0, 0.5, 0.1, 0.0),
            ("serial_dependence_rho_0.6", "abrupt", 0.30, 0.5, 0.1, 0.6),
            ("off_grid_location_0.41", "abrupt", 0.30, 0.41, 0.1, 0.0),
            ("sparse_overlap_missing_0.30", "abrupt", 0.30, 0.5, 0.3, 0.0),
            ("gradual_delta_error_0.30", "gradual", 0.30, 0.5, 0.1, 0.0),
        ):
            rows.append(
                {
                    "condition": name,
                    "dataset": dataset,
                    "channel": channel,
                    "labels": labels,
                    "shape": shape,
                    "effect": effect,
                    "location": location,
                    "missing": missing,
                    "serial_rho": serial,
                }
            )
    return rows


def evaluate_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    settings, condition_index, cell, start, stop = payload
    policy = load_policy(LOCK_PATH)
    detector = policy.channel_policy(cell["dataset"], cell["channel"]).detector()
    raw_alerts = 0
    primary_alerts = 0
    supports: list[float] = []
    widths: list[float] = []
    conditional_inclusions = 0
    joint_inclusions = 0
    for replicate in range(start, stop):
        seed = int(
            settings["stability_validation_seed_base"] + condition_index * 10_000_000 + replicate
        )
        panel = simulate_sequence(
            TransportSpec(
                dataset_design=cell["dataset"],
                n=250,
                seed=seed,
                change_shape=cell["shape"],
                change_fraction=cell["location"],
                delta_error=cell["effect"],
                label_distribution=cell["labels"],
                missing_rate=cell["missing"],
                serial_rho=cell["serial_rho"],
            )
        )
        values = panel.peer if cell["channel"] == "peer" else panel.reference
        raw = detect_pelt(values, detector)
        raw_alerts += raw.alert
        result = apply_primary_policy(
            values,
            policy,
            dataset=cell["dataset"],
            channel=cell["channel"],
            support_seed=int(
                settings["stability_validation_seed_base"]
                + 500_000_000
                + condition_index * 10_000_000
                + replicate
            ),
            stability_replicates=settings["stability_inner_replicates"],
        )
        if result.raw is not None and result.raw.alert:
            supports.append(result.support_probability)
        primary_alerts += result.final_alert
        if (
            result.final_alert
            and result.stability_lower is not None
            and result.stability_upper is not None
        ):
            widths.append((result.stability_upper - result.stability_lower) / 250)
            included = result.stability_lower <= panel.change_index <= result.stability_upper
            conditional_inclusions += included
            joint_inclusions += included
    return {
        "condition_index": condition_index,
        "trials": stop - start,
        "raw_alerts": raw_alerts,
        "primary_alerts": primary_alerts,
        "supports": supports,
        "widths": widths,
        "conditional_inclusions": conditional_inclusions,
        "joint_inclusions": joint_inclusions,
    }


def chunks(total: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + size)) for start in range(0, total, size)]


def main() -> None:
    settings: dict[str, Any] = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify_locked_inputs(settings, ROOT)
    policy = load_policy(LOCK_PATH)
    if settings["stability_outer_replicates"] < 1000:
        raise RuntimeError("stability validation requires at least 1,000 outer panels")
    if settings["stability_inner_replicates"] < 250:
        raise RuntimeError("stability validation requires at least 250 inner replications")
    cells = make_conditions()
    payloads = [
        (settings, index, cell, start, stop)
        for index, cell in enumerate(cells)
        for start, stop in chunks(settings["stability_outer_replicates"], 10)
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        parts = list(executor.map(evaluate_chunk, payloads))
    rows: list[dict[str, Any]] = []
    outer = settings["stability_outer_replicates"]
    for index, cell in enumerate(cells):
        selected = [part for part in parts if part["condition_index"] == index]
        raw = sum(int(part["raw_alerts"]) for part in selected)
        primary = sum(int(part["primary_alerts"]) for part in selected)
        supports = [value for part in selected for value in part["supports"]]
        widths = [value for part in selected for value in part["widths"]]
        inclusions = sum(int(part["conditional_inclusions"]) for part in selected)
        stable = cell["shape"] == "stable"
        rows.append(
            {
                **cell,
                "n": 250,
                "outer_simulated_panels": outer,
                "inner_resampling_replications": settings["stability_inner_replicates"],
                "original_raw_alert_probability": raw / outer,
                "original_primary_alert_probability": primary / outer,
                "mean_resampling_support_among_raw_alerts": (
                    float(np.mean(supports)) if supports else 0.0
                ),
                "stability_qualification_given_raw_alert": primary / raw if raw else 0.0,
                "support_near_threshold_probability_among_raw_alerts": (
                    float(
                        np.mean(
                            np.abs(np.asarray(supports) - policy.stability_support_threshold)
                            <= 0.04
                        )
                    )
                    if supports
                    else 0.0
                ),
                "probability_resamples_support_primary_alert": primary / outer,
                "conditional_true_location_inclusion": (
                    inclusions / primary if primary and not stable else np.nan
                ),
                "unconditional_joint_inclusion_probability": (
                    inclusions / outer if not stable else np.nan
                ),
                "median_normalized_region_width": (float(np.median(widths)) if widths else np.nan),
                "p90_normalized_region_width": (
                    float(np.quantile(widths, 0.9)) if widths else np.nan
                ),
                "support_threshold": policy.stability_support_threshold,
                "block_length_rule": policy.block_length_rule,
                "bootstrap_non_detections_counted_in_support": True,
                "location_quantiles_conditioned_on_bootstrap_detection": True,
                "permitted_label": "empirical location stability region",
            }
        )
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
