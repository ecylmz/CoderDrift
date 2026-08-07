#!/usr/bin/env python3
"""Run the immutable Phase 0 evaluation without modifying its locked policy."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.phase0.benchmark import (
    EvidenceChannel,
    binomial_estimate,
    config_as_dict,
    detect_panel,
    scalar_sequence,
    sha256_path,
    write_json,
)
from coderdrift.phase0.detection import DetectionConfig
from coderdrift.phase0.simulation import ScenarioId, SimulationSpec, simulate_panel

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "configs/phase0/locked_primary.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0"


def seed_for(
    base: int,
    *,
    purpose: int,
    length_index: int,
    scenario_index: int,
    replicate: int,
    panel: int = 0,
) -> int:
    """Allocate disjoint locked seeds by purpose, length, scenario, and replicate."""
    return (
        base
        + purpose * 10_000_000
        + length_index * 1_000_000
        + scenario_index * 100_000
        + replicate * 100
        + panel
    )


def exact_fields(successes: int, trials: int) -> dict[str, int | float]:
    estimate = binomial_estimate(successes, trials)
    return {
        "successes": estimate.successes,
        "trials": estimate.trials,
        "estimate": estimate.estimate,
        "lower_95": estimate.lower_95,
        "upper_95": estimate.upper_95,
    }


def calibration_cell(
    payload: tuple[dict[str, Any], DetectionConfig, int, int, EvidenceChannel],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate one stable length/channel calibration cell."""
    settings, config, length_index, n, channel = payload
    max_family = max(settings["family_sizes"])
    panels_per_study = max_family // settings["coders_per_panel"]
    sequence_alerts = 0
    total_sequences = 0
    family_alerts = {size: 0 for size in settings["family_sizes"]}
    false_alert_counts: dict[int, list[int]] = {size: [] for size in settings["family_sizes"]}
    for replicate in range(settings["locked_replicates"]):
        alerts: list[bool] = []
        for panel_index in range(panels_per_study):
            seed = seed_for(
                settings["locked_seed_base"],
                purpose=1,
                length_index=length_index,
                scenario_index=0,
                replicate=replicate,
                panel=panel_index,
            )
            panel = simulate_panel(
                SimulationSpec("S0", n=n, seed=seed, effect=settings["moderate_effect"])
            )
            alerts.extend(result.alert for result in detect_panel(panel, config, channel))
        sequence_alerts += sum(alerts)
        total_sequences += len(alerts)
        for family_size in settings["family_sizes"]:
            count = sum(alerts[:family_size])
            family_alerts[family_size] += count > 0
            false_alert_counts[family_size].append(count)
    sequence_row: dict[str, object] = {
        "scenario": "S0",
        "n": n,
        "channel": channel,
        "primary_policy_enabled": n >= settings["primary_minimum_n"],
        **exact_fields(sequence_alerts, total_sequences),
        "policy_false_alert_estimate": (
            sequence_alerts / total_sequences if n >= settings["primary_minimum_n"] else 0.0
        ),
    }
    family_rows: list[dict[str, object]] = []
    for family_size in settings["family_sizes"]:
        counts = np.asarray(false_alert_counts[family_size])
        family_rows.append(
            {
                "scenario": "S0",
                "n": n,
                "channel": channel,
                "family_size": family_size,
                "primary_policy_enabled": n >= settings["primary_minimum_n"],
                **exact_fields(family_alerts[family_size], settings["locked_replicates"]),
                "policy_familywise_estimate": (
                    family_alerts[family_size] / settings["locked_replicates"]
                    if n >= settings["primary_minimum_n"]
                    else 0.0
                ),
                "mean_false_alert_count": float(counts.mean()),
                "p95_false_alert_count": float(np.quantile(counts, 0.95)),
                "maximum_false_alert_count": int(counts.max()),
            }
        )
    return sequence_row, family_rows


def run_calibration(settings: dict[str, Any], config: DetectionConfig) -> None:
    """Estimate both sequence and family units from stable multi-rater panels."""
    payloads = [
        (settings, config, length_index, n, channel)
        for length_index, n in enumerate(settings["lengths"])
        for channel in ("peer", "reference")
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        results = list(executor.map(calibration_cell, payloads))
    rows_sequence = [row for row, _ in results]
    rows_family = [row for _, family_rows in results for row in family_rows]
    pd.DataFrame(rows_sequence).to_csv(ARTIFACT_DIR / "sequence_calibration.csv", index=False)
    pd.DataFrame(rows_family).to_csv(ARTIFACT_DIR / "familywise_calibration.csv", index=False)


def summarize_performance(records: list[dict[str, object]]) -> pd.DataFrame:
    """Collapse coder-level records without combining sequence-length strata."""
    frame = pd.DataFrame(records)
    grouping = ["scenario", "effect_level", "n", "channel", "case_mix_adjusted"]
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(grouping, sort=True, dropna=False):
        scenario, effect_level, n, channel, adjusted = keys
        changed = group[group["truly_changed"]]
        alerted = group[group["alert"]]
        true_alerted = changed[changed["alert"]]
        location_errors = true_alerted["normalized_location_error"].dropna().astype(float)
        delays = true_alerted["detection_delay"].dropna().astype(float)
        recovery = true_alerted["effect_recovery_error"].dropna().astype(float)
        alert_interval = binomial_estimate(int(group["alert"].sum()), len(group))
        recall_interval = (
            binomial_estimate(int(changed["alert"].sum()), len(changed))
            if not changed.empty
            else None
        )
        precision_interval = (
            binomial_estimate(int(alerted["truly_changed"].sum()), len(alerted))
            if not alerted.empty
            else None
        )
        rows.append(
            {
                "scenario": scenario,
                "effect_level": effect_level,
                "n": n,
                "channel": channel,
                "case_mix_adjusted": adjusted,
                "coder_sequences": len(group),
                "changed_sequences": len(changed),
                "alerts": int(group["alert"].sum()),
                "alert_rate": alert_interval.estimate,
                "alert_rate_lower_95": alert_interval.lower_95,
                "alert_rate_upper_95": alert_interval.upper_95,
                "sensitivity_recall": (
                    recall_interval.estimate if recall_interval is not None else np.nan
                ),
                "recall_lower_95": (
                    recall_interval.lower_95 if recall_interval is not None else np.nan
                ),
                "recall_upper_95": (
                    recall_interval.upper_95 if recall_interval is not None else np.nan
                ),
                "precision": (
                    precision_interval.estimate if precision_interval is not None else np.nan
                ),
                "precision_lower_95": (
                    precision_interval.lower_95 if precision_interval is not None else np.nan
                ),
                "precision_upper_95": (
                    precision_interval.upper_95 if precision_interval is not None else np.nan
                ),
                "coder_attribution": (
                    precision_interval.estimate if precision_interval is not None else np.nan
                ),
                "median_detection_delay": float(delays.median()) if not delays.empty else np.nan,
                "median_normalized_location_error": (
                    float(location_errors.median()) if not location_errors.empty else np.nan
                ),
                "median_effect_recovery_error": (
                    float(recovery.median()) if not recovery.empty else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def scenario_length(
    payload: tuple[dict[str, Any], DetectionConfig, int, int],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Evaluate every required scenario at one sequence length."""
    settings, config, length_index, n = payload
    scenario_effects: list[tuple[ScenarioId, str, float]] = [
        ("S0", "moderate", settings["moderate_effect"]),
        ("S1", "small", settings["small_effect"]),
        ("S1", "moderate", settings["moderate_effect"]),
        ("S1", "large", settings["large_effect"]),
        ("S5", "moderate", settings["moderate_effect"]),
        ("S6", "moderate", settings["moderate_effect"]),
        ("S14", "moderate", settings["moderate_effect"]),
        ("S15", "moderate", settings["moderate_effect"]),
    ]
    allowed_indices = set(settings.get("scenario_indices", range(len(scenario_effects))))
    records: list[dict[str, object]] = []
    study_patterns: defaultdict[tuple[str, str, int, str, bool], list[int]] = defaultdict(list)
    for scenario_index, (scenario, effect_level, effect) in enumerate(scenario_effects):
        if scenario_index not in allowed_indices:
            continue
        for replicate in range(settings["locked_replicates"]):
            seed = seed_for(
                settings["locked_seed_base"],
                purpose=2,
                length_index=length_index,
                scenario_index=scenario_index,
                replicate=replicate,
            )
            panel = simulate_panel(SimulationSpec(scenario, n=n, seed=seed, effect=effect))
            for channel in ("peer", "reference"):
                adjustment_options = (False, True) if scenario in {"S1", "S6"} else (False,)
                for adjusted in adjustment_options:
                    results = detect_panel(panel, config, channel, case_mix_adjusted=adjusted)
                    study_patterns[(scenario, effect_level, n, channel, adjusted)].append(
                        sum(result.alert for result in results)
                    )
                    for coder, result in enumerate(results):
                        truly_changed = coder in panel.changed_coders
                        sequence = scalar_sequence(
                            panel,
                            coder,
                            channel,
                            case_mix_adjusted=adjusted,
                        )
                        oracle_effect = float(
                            sequence[panel.change_index :].mean()
                            - sequence[: panel.change_index].mean()
                        )
                        records.append(
                            {
                                "scenario": scenario,
                                "effect_level": effect_level,
                                "n": n,
                                "channel": channel,
                                "case_mix_adjusted": adjusted,
                                "replicate": replicate,
                                "coder": coder,
                                "truly_changed": truly_changed,
                                "alert": result.alert,
                                "location": result.location,
                                "detection_delay": (
                                    result.location - panel.change_index
                                    if result.location is not None
                                    else None
                                ),
                                "normalized_location_error": (
                                    abs(result.location - panel.change_index) / n
                                    if result.location is not None
                                    else None
                                ),
                                "estimated_effect": result.effect,
                                "oracle_metric_effect": oracle_effect,
                                "effect_recovery_error": (
                                    result.effect - oracle_effect
                                    if result.effect is not None
                                    else None
                                ),
                            }
                        )
    pattern_rows: list[dict[str, object]] = []
    for keys, counts_list in study_patterns.items():
        pattern_scenario, pattern_effect, pattern_n, pattern_channel, pattern_adjusted = keys
        counts = np.asarray(counts_list)
        pattern_rows.append(
            {
                "scenario": pattern_scenario,
                "effect_level": pattern_effect,
                "n": pattern_n,
                "channel": pattern_channel,
                "case_mix_adjusted": pattern_adjusted,
                "study_replicates": len(counts),
                "studies_with_any_alert": int((counts > 0).sum()),
                "probability_any_alert": float((counts > 0).mean()),
                "mean_alerted_coders": float(counts.mean()),
                "p95_alerted_coders": float(np.quantile(counts, 0.95)),
            }
        )
    return records, pattern_rows


def run_scenarios(settings: dict[str, Any], config: DetectionConfig) -> None:
    """Run required positive, negative, case-mix, and adversarial scenarios."""
    payloads = [
        (settings | {"scenario_indices": [scenario_index]}, config, length_index, n)
        for length_index, n in enumerate(settings["lengths"])
        for scenario_index in range(settings["scenario_count"])
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        results = list(executor.map(scenario_length, payloads))
    records = [record for cell_records, _ in results for record in cell_records]
    pattern_rows = [row for _, cell_patterns in results for row in cell_patterns]
    performance = summarize_performance(records)
    performance.to_csv(ARTIFACT_DIR / "sequence_performance.csv", index=False)
    pd.DataFrame(pattern_rows).sort_values(
        ["scenario", "effect_level", "n", "channel", "case_mix_adjusted"]
    ).to_csv(ARTIFACT_DIR / "scenario_alert_patterns.csv", index=False)


def write_manifest(config: DetectionConfig) -> None:
    """Bind locked outputs to the immutable input configuration."""
    outputs = [
        "sequence_calibration.csv",
        "familywise_calibration.csv",
        "sequence_performance.csv",
        "scenario_alert_patterns.csv",
    ]
    missing = [output for output in outputs if not (ARTIFACT_DIR / output).exists()]
    if missing:
        raise RuntimeError(f"Cannot write locked manifest; missing outputs: {missing}")
    write_json(
        ARTIFACT_DIR / "locked_run_manifest.json",
        {
            "lock_path": str(LOCK_PATH.relative_to(ROOT)),
            "lock_sha256": sha256_path(LOCK_PATH),
            "detector": config_as_dict(config),
            "outputs": {output: sha256_path(ARTIFACT_DIR / output) for output in outputs},
            "locked_seeds_touched_only_by_this_script": True,
        },
    )


def run(part: str) -> None:
    if not LOCK_PATH.exists():
        raise RuntimeError(
            "Locked configuration is absent; development selection must finish first"
        )
    settings = json.loads(LOCK_PATH.read_text())
    config = DetectionConfig(**settings["detector"])
    if part in {"all", "calibration"}:
        run_calibration(settings, config)
    if part in {"all", "scenarios"}:
        run_scenarios(settings, config)
    if part in {"all", "manifest"}:
        write_manifest(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=("all", "calibration", "scenarios", "manifest"),
        default="all",
    )
    run(parser.parse_args().part)
