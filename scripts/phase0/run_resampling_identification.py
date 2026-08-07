#!/usr/bin/env python3
"""Validate ordered uncertainty prototypes and temporal falsification checks."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from coderdrift.phase0.benchmark import scalar_sequence, sha256_path, write_json
from coderdrift.phase0.detection import DetectionConfig, detect_pelt
from coderdrift.phase0.falsification import (
    block_permutation,
    circular_shift,
    pseudo_time,
    restricted_within_stratum_permutation,
    reverse_sequence,
)
from coderdrift.phase0.metrics import peer_discordance_array
from coderdrift.phase0.resampling import (
    breakpoint_stability_region,
    item_cluster_bootstrap,
    moving_block_sample,
    naive_unordered_bootstrap,
)
from coderdrift.phase0.simulation import SimulationSpec, simulate_panel

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "configs/phase0/locked_primary.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0"


def scalar_step(*, n: int, seed: int, rho: float, effect: float) -> np.ndarray:
    """Generate a bounded step with optional AR(1) residual dependence."""
    rng = np.random.default_rng(seed)
    residual = np.empty(n)
    residual[0] = rng.normal(0, 0.04)
    innovation_scale = 0.04 * np.sqrt(1 - rho**2)
    for index in range(1, n):
        residual[index] = rho * residual[index - 1] + rng.normal(0, innovation_scale)
    return np.clip(0.12 + residual + effect * (np.arange(n) >= n // 2), 0, 1)


def location_cell(
    payload: tuple[DetectionConfig, int, int, int, int, str, str],
) -> dict[str, object]:
    """Evaluate one condition/method location-stability cell."""
    config, outer_replicates, inner_replicates, seed_base, condition_index, condition, method = (
        payload
    )
    n = 250
    detected = 0
    covered = 0
    widths: list[float] = []
    supports: list[float] = []
    for replicate in range(outer_replicates):
        seed = seed_base + condition_index * 100_000 + replicate
        if condition == "ordinal_independent":
            values = scalar_sequence(
                simulate_panel(SimulationSpec("S1", n=n, seed=seed, effect=0.20)),
                0,
                "peer",
            )
        elif condition == "bounded_ar1_rho_0.6":
            values = scalar_step(n=n, seed=seed, rho=0.6, effect=0.14)
        else:
            raise ValueError(f"Unsupported validation condition: {condition}")
        original = detect_pelt(values, config)
        if not original.alert:
            continue
        detected += 1
        region = breakpoint_stability_region(
            values,
            config,
            replicates=inner_replicates,
            seed=seed_base + 500_000 + condition_index * 100_000 + replicate,
            block_length=round(n ** (1 / 3)),
            method=method,
            interval_mass=0.90,
        )
        supports.append(region.support_probability)
        if region.lower is not None and region.upper is not None:
            widths.append((region.upper - region.lower) / n)
            covered += region.lower <= n // 2 <= region.upper
    return {
        "inferential_object": "breakpoint_location",
        "condition": condition,
        "method": method,
        "outer_replicates": outer_replicates,
        "inner_replicates": inner_replicates,
        "original_detection_probability": detected / outer_replicates,
        "conditional_empirical_90_region_coverage": (covered / detected if detected else np.nan),
        "median_normalized_region_width": (float(np.median(widths)) if widths else np.nan),
        "median_bootstrap_detection_support": (float(np.median(supports)) if supports else 0.0),
        "permitted_label": "empirical location stability region",
    }


def location_validation(
    config: DetectionConfig,
    *,
    outer_replicates: int,
    inner_replicates: int,
    seed_base: int,
) -> list[dict[str, object]]:
    """Contrast empirical location stability under ordered and unordered reconstruction."""
    n = 250
    conditions = ("ordinal_independent", "bounded_ar1_rho_0.6")
    payloads = [
        (config, outer_replicates, inner_replicates, seed_base, index, condition, method)
        for index, condition in enumerate(conditions)
        for method in ("segmentwise_block", "naive_unordered")
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(location_cell, payloads))
    stable_alerts = 0
    stable_regions = 0
    for replicate in range(outer_replicates):
        panel = simulate_panel(
            SimulationSpec("S0", n=n, seed=seed_base + 900_000 + replicate, effect=0.20)
        )
        values = scalar_sequence(panel, 0, "peer")
        original = detect_pelt(values, config)
        stable_alerts += original.alert
        region = breakpoint_stability_region(
            values,
            config,
            replicates=inner_replicates,
            seed=seed_base + 950_000 + replicate,
            block_length=round(n ** (1 / 3)),
        )
        stable_regions += region.lower is not None
    rows.append(
        {
            "inferential_object": "breakpoint_location",
            "condition": "S0_stable",
            "method": "segmentwise_block",
            "outer_replicates": outer_replicates,
            "inner_replicates": inner_replicates,
            "original_detection_probability": stable_alerts / outer_replicates,
            "conditional_empirical_90_region_coverage": np.nan,
            "median_normalized_region_width": np.nan,
            "median_bootstrap_detection_support": stable_regions / outer_replicates,
            "permitted_label": "empirical location stability region",
        }
    )
    return rows


def static_cluster_validation(
    *, outer_replicates: int, inner_replicates: int, seed_base: int
) -> list[dict[str, object]]:
    """Check item-cluster coverage and contrast an invalid isolated-row procedure."""
    truth_panels = [
        simulate_panel(SimulationSpec("S0", n=1000, seed=seed_base + index, effect=0.20))
        for index in range(40)
    ]
    truth = float(
        np.mean(
            [
                peer_discordance_array(panel.labels, coder, categories=4).mean()
                for panel in truth_panels
                for coder in range(panel.labels.shape[1])
            ]
        )
    )
    coverage = {"item_cluster": 0, "isolated_row_naive": 0}
    widths: dict[str, list[float]] = {"item_cluster": [], "isolated_row_naive": []}
    for replicate in range(outer_replicates):
        panel = simulate_panel(
            SimulationSpec("S0", n=250, seed=seed_base + 100_000 + replicate, effect=0.20)
        )
        frame = panel.to_long_form()
        values = np.column_stack(
            [
                peer_discordance_array(panel.labels, coder, categories=4)
                for coder in range(panel.labels.shape[1])
            ]
        )
        frame["peer_discordance"] = values.reshape(-1)
        clustered = item_cluster_bootstrap(
            frame,
            lambda sample: float(sample["peer_discordance"].mean()),
            replicates=inner_replicates,
            seed=seed_base + 200_000 + replicate,
        )
        rng = np.random.default_rng(seed_base + 300_000 + replicate)
        row_values = frame["peer_discordance"].to_numpy()
        naive = np.asarray(
            [
                rng.choice(row_values, size=len(row_values), replace=True).mean()
                for _ in range(inner_replicates)
            ]
        )
        for method, estimates in (("item_cluster", clustered), ("isolated_row_naive", naive)):
            lower, upper = np.quantile(estimates, [0.05, 0.95])
            coverage[method] += lower <= truth <= upper
            widths[method].append(float(upper - lower))
    return [
        {
            "inferential_object": "static_global_mean_discordance",
            "condition": "S0_item_clustered_panel",
            "method": method,
            "outer_replicates": outer_replicates,
            "inner_replicates": inner_replicates,
            "empirical_90_interval_coverage": coverage[method] / outer_replicates,
            "median_interval_width": float(np.median(widths[method])),
            "truth_approximation": truth,
            "permitted_label": (
                "percentile interval" if method == "item_cluster" else "invalid contrast only"
            ),
        }
        for method in ("item_cluster", "isolated_row_naive")
    ]


def dependence_preservation(*, replicates: int, seed_base: int) -> list[dict[str, object]]:
    """Measure whether temporal resampling retains local dependence better than i.i.d. draws."""
    original = scalar_step(n=250, seed=seed_base, rho=0.7, effect=0.0)
    rng_block = np.random.default_rng(seed_base + 1)
    rng_naive = np.random.default_rng(seed_base + 2)
    lag_one: dict[str, list[float]] = {"moving_circular_block": [], "naive_unordered": []}
    for _ in range(replicates):
        block = moving_block_sample(
            original, block_length=round(len(original) ** (1 / 3)), rng=rng_block
        )
        naive = naive_unordered_bootstrap(original, rng_naive)
        lag_one["moving_circular_block"].append(float(np.corrcoef(block[:-1], block[1:])[0, 1]))
        lag_one["naive_unordered"].append(float(np.corrcoef(naive[:-1], naive[1:])[0, 1]))
    original_lag = float(np.corrcoef(original[:-1], original[1:])[0, 1])
    return [
        {
            "inferential_object": "temporal_profile_dependence",
            "condition": "bounded_ar1_rho_0.7",
            "method": method,
            "replicates": replicates,
            "original_lag1": original_lag,
            "mean_resampled_lag1": float(np.mean(estimates)),
            "absolute_lag1_error": abs(float(np.mean(estimates)) - original_lag),
        }
        for method, estimates in lag_one.items()
    ]


def identification_checks(
    config: DetectionConfig, *, replicates: int, seed_base: int
) -> list[dict[str, object]]:
    """Quantify required order disruptions and reversal symmetry on moderate S1."""
    transformations = (
        "original",
        "restricted_within_difficulty",
        "block_permutation",
        "circular_shift",
        "pseudo_time",
        "reversal_symmetry",
    )
    alerts = {name: 0 for name in transformations}
    symmetry_matches = 0
    location_errors: dict[str, list[float]] = {name: [] for name in transformations}
    n = 250
    for replicate in range(replicates):
        panel = simulate_panel(SimulationSpec("S1", n=n, seed=seed_base + replicate, effect=0.20))
        values = scalar_sequence(panel, 0, "peer")
        offset = 25 + (replicate * 37) % 200
        transformed = {
            "original": values,
            "restricted_within_difficulty": restricted_within_stratum_permutation(
                values, panel.difficulty_predefined, seed=seed_base + 10_000 + replicate
            ),
            "block_permutation": block_permutation(
                values, block_length=10, seed=seed_base + 20_000 + replicate
            ),
            "circular_shift": circular_shift(values, offset=offset),
            "pseudo_time": pseudo_time(values, seed=seed_base + 30_000 + replicate),
            "reversal_symmetry": reverse_sequence(values),
        }
        results = {name: detect_pelt(sequence, config) for name, sequence in transformed.items()}
        for name, result in results.items():
            alerts[name] += result.alert
            if result.location is not None:
                location_errors[name].append(abs(result.location - panel.change_index) / n)
        original = results["original"]
        reversed_result = results["reversal_symmetry"]
        if original.alert == reversed_result.alert:
            if not original.alert:
                symmetry_matches += 1
            elif original.location is not None and reversed_result.location is not None:
                symmetry_matches += abs((original.location + reversed_result.location) - n) <= max(
                    original.jump, reversed_result.jump
                )
    return [
        {
            "diagnostic": name,
            "replicates": replicates,
            "alert_probability": alerts[name] / replicates,
            "median_normalized_distance_from_original_break": (
                float(np.median(location_errors[name])) if location_errors[name] else np.nan
            ),
            "symmetry_match_probability": (
                symmetry_matches / replicates if name == "reversal_symmetry" else np.nan
            ),
            "interpretation_role": (
                "algorithmic symmetry only"
                if name == "reversal_symmetry"
                else "temporal falsification"
            ),
        }
        for name in transformations
    ]


def run() -> None:
    settings = json.loads(LOCK_PATH.read_text())
    config = DetectionConfig(**settings["detector"])
    outer = settings["resampling_outer_replicates"]
    inner = settings["resampling_inner_replicates"]
    base = settings["resampling_seed_base"]
    resampling_rows = location_validation(
        config,
        outer_replicates=outer,
        inner_replicates=inner,
        seed_base=base,
    )
    resampling_rows.extend(
        static_cluster_validation(
            outer_replicates=outer,
            inner_replicates=inner,
            seed_base=base + 2_000_000,
        )
    )
    resampling_rows.extend(dependence_preservation(replicates=inner, seed_base=base + 4_000_000))
    pd.DataFrame(resampling_rows).to_csv(ARTIFACT_DIR / "resampling_validation.csv", index=False)
    pd.DataFrame(
        identification_checks(
            config,
            replicates=settings["locked_replicates"],
            seed_base=settings["identification_seed_base"],
        )
    ).to_csv(ARTIFACT_DIR / "identification_checks.csv", index=False)
    outputs = ["resampling_validation.csv", "identification_checks.csv"]
    write_json(
        ARTIFACT_DIR / "resampling_identification_manifest.json",
        {
            "lock_sha256": sha256_path(LOCK_PATH),
            "outputs": {name: sha256_path(ARTIFACT_DIR / name) for name in outputs},
            "breakpoint_output_label": "empirical location stability region",
            "naive_unordered_retained_for_inference": False,
        },
    )


if __name__ == "__main__":
    run()
