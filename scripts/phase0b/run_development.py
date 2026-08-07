#!/usr/bin/env python3
"""Select the complete Phase 0B primary policy using development seeds only."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.phase0.benchmark import sha256_path, write_json
from coderdrift.phase0.detection import DetectionConfig, detect_pelt
from coderdrift.phase0.resampling import breakpoint_stability_region
from coderdrift.phase0b.policy import block_length_for
from coderdrift.phase0b.simulation import TransportSpec, simulate_sequence

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/phase0b/development.json"
OUTPUT_CSV = ROOT / "artifacts/phase0b/development_policy_candidates.csv"
OUTPUT_SELECTION = ROOT / "artifacts/phase0b/development_selection.json"
OUTPUT_COMPLETE_FAILURE = ROOT / "artifacts/phase0b/development_complete_policy_failure.json"

CHANNELS = (
    ("multipref", "peer", "multipref_overall"),
    ("webcrowd25k", "peer", "webcrowd25k"),
    ("webcrowd25k", "reference", "webcrowd25k"),
)


def sequence_values(dataset: str, channel: str, seed: int, *, n: int, effect: float) -> np.ndarray:
    panel = simulate_sequence(
        TransportSpec(
            dataset_design=dataset,  # type: ignore[arg-type]
            n=n,
            seed=seed,
            change_shape="stable" if effect == 0 else "abrupt",
            change_fraction=0.4,
            delta_error=effect,
            label_distribution="multipref_overall" if dataset == "multipref" else "webcrowd25k",
            missing_rate=0.1 if dataset != "balanced" else 0.0,
        )
    )
    return panel.peer if channel == "peer" else panel.reference


def raw_stable_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    (
        base,
        start,
        stop,
        dataset,
        channel,
        penalty,
        threshold,
        family_sizes,
    ) = payload
    config = DetectionConfig(float(penalty), float(threshold))
    max_family = max(family_sizes)
    family_events = {int(size): 0 for size in family_sizes}
    sequence_alerts = 0
    total_sequences = 0
    for study in range(start, stop):
        alerts: list[bool] = []
        for sequence_index in range(max_family):
            seed = int(base + study * 10_000 + sequence_index)
            alert = detect_pelt(
                sequence_values(dataset, channel, seed, n=250, effect=0), config
            ).alert
            alerts.append(alert)
        sequence_alerts += sum(alerts)
        total_sequences += max_family
        for size in family_sizes:
            family_events[int(size)] += any(alerts[: int(size)])
    return {
        "dataset": dataset,
        "channel": channel,
        "penalty_multiplier": penalty,
        "practical_effect_threshold": threshold,
        "studies": stop - start,
        "sequence_alerts": sequence_alerts,
        "total_sequences": total_sequences,
        "family_events": family_events,
    }


def raw_power_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    base, start, stop, dataset, channel, penalty, threshold, n, effect = payload
    config = DetectionConfig(float(penalty), float(threshold))
    alerts = 0
    location_errors: list[float] = []
    for replicate in range(start, stop):
        seed = int(base + n * 100_000 + round(effect * 100) * 10_000 + replicate)
        result = detect_pelt(sequence_values(dataset, channel, seed, n=n, effect=effect), config)
        alerts += result.alert
        if result.location is not None:
            location_errors.append(abs(result.location - round(0.4 * n)) / n)
    return {
        "dataset": dataset,
        "channel": channel,
        "penalty_multiplier": penalty,
        "practical_effect_threshold": threshold,
        "n": n,
        "effect": effect,
        "trials": stop - start,
        "alerts": alerts,
        "location_errors": location_errors,
    }


def stability_stable_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    (
        base,
        support_base,
        start,
        stop,
        dataset,
        selected,
        block_rules,
        support_thresholds,
        family_sizes,
        inner,
        interval_mass,
    ) = payload
    channels = ("peer",) if dataset == "multipref" else ("peer", "reference")
    max_family = max(family_sizes)
    events: dict[str, dict[str, dict[str, list[int]]]] = {
        rule: {
            str(support): {channel: [] for channel in channels} for support in support_thresholds
        }
        for rule in block_rules
    }
    sequence_counts: dict[str, dict[str, dict[str, int]]] = {
        rule: {str(support): {channel: 0 for channel in channels} for support in support_thresholds}
        for rule in block_rules
    }
    for study in range(start, stop):
        study_counts = {
            rule: {
                str(support): {channel: 0 for channel in channels} for support in support_thresholds
            }
            for rule in block_rules
        }
        for sequence_index in range(max_family):
            seed = int(base + study * 10_000 + sequence_index)
            panel = simulate_sequence(
                TransportSpec(
                    dataset_design=dataset,
                    n=250,
                    seed=seed,
                    label_distribution=(
                        "multipref_overall" if dataset == "multipref" else "webcrowd25k"
                    ),
                    missing_rate=0.1,
                )
            )
            for channel in channels:
                values = panel.peer if channel == "peer" else panel.reference
                config_values = selected[f"{dataset}_{channel}"]
                detector = DetectionConfig(
                    config_values["penalty_multiplier"],
                    config_values["practical_effect_threshold"],
                )
                raw = detect_pelt(values, detector)
                if not raw.alert or raw.location is None:
                    continue
                for rule in block_rules:
                    block = block_length_for(250, raw.minimum_segment, rule)
                    support_seed = int(
                        support_base
                        + study * 1_000_000
                        + sequence_index * 10_000
                        + block_rules.index(rule) * 100
                        + (0 if channel == "peer" else 1)
                    )
                    region = breakpoint_stability_region(
                        values,
                        detector,
                        replicates=inner,
                        seed=support_seed,
                        block_length=block,
                        interval_mass=interval_mass,
                    )
                    for support in support_thresholds:
                        if region.support_probability >= support:
                            study_counts[rule][str(support)][channel] += 1
                            sequence_counts[rule][str(support)][channel] += 1
        for rule in block_rules:
            for support in support_thresholds:
                for channel in channels:
                    events[rule][str(support)][channel].append(
                        study_counts[rule][str(support)][channel]
                    )
    return {
        "dataset": dataset,
        "studies": stop - start,
        "events": events,
        "sequence_counts": sequence_counts,
    }


def stability_power_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    (
        base,
        support_base,
        start,
        stop,
        dataset,
        channel,
        selected,
        block_rules,
        n,
        effect,
        inner,
        interval_mass,
    ) = payload
    config_values = selected[f"{dataset}_{channel}"]
    detector = DetectionConfig(
        config_values["penalty_multiplier"], config_values["practical_effect_threshold"]
    )
    rows: dict[str, dict[str, Any]] = {
        rule: {"raw": 0, "supports": [], "errors": [], "widths": []} for rule in block_rules
    }
    for replicate in range(start, stop):
        seed = int(base + n * 100_000 + round(effect * 100) * 10_000 + replicate)
        values = sequence_values(dataset, channel, seed, n=n, effect=effect)
        raw = detect_pelt(values, detector)
        if not raw.alert or raw.location is None:
            continue
        for rule_index, rule in enumerate(block_rules):
            rows[rule]["raw"] += 1
            block = block_length_for(n, raw.minimum_segment, rule)
            region = breakpoint_stability_region(
                values,
                detector,
                replicates=inner,
                seed=int(support_base + n * 1_000_000 + replicate * 100 + rule_index),
                block_length=block,
                interval_mass=interval_mass,
            )
            rows[rule]["supports"].append(region.support_probability)
            rows[rule]["errors"].append(abs(raw.location - round(0.4 * n)) / n)
            if region.lower is not None and region.upper is not None:
                rows[rule]["widths"].append((region.upper - region.lower) / n)
    return {
        "dataset": dataset,
        "channel": channel,
        "n": n,
        "effect": effect,
        "trials": stop - start,
        "rows": rows,
    }


def chunks(total: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + size)) for start in range(0, total, size)]


def detectors_for(
    settings: dict[str, Any], dataset: str, channel: str
) -> list[tuple[float, float]]:
    channel_key = f"{dataset}_{channel}"
    penalties = settings.get("candidate_penalty_multipliers_by_channel", {}).get(
        channel_key, settings["candidate_penalty_multipliers"]
    )
    return [
        (float(penalty), float(threshold))
        for penalty in penalties
        for threshold in settings["candidate_effect_thresholds"]
    ]


def prior_raw_candidates(
    settings: dict[str, Any],
) -> dict[tuple[str, str, float, float], dict[str, Any]]:
    relative = settings.get("prior_raw_candidate_artifact")
    if not relative:
        return {}
    path = ROOT / str(relative)
    expected = str(settings["prior_raw_candidate_sha256"])
    if sha256_path(path) != expected:
        raise RuntimeError("prior raw candidate artifact hash mismatch")
    frame = pd.read_csv(path)
    if set(frame["stage"]) != {"raw_detector"}:
        raise RuntimeError("prior candidate artifact must contain raw detectors only")
    result: dict[tuple[str, str, float, float], dict[str, Any]] = {}
    for raw_row in frame.to_dict(orient="records"):
        row: dict[str, Any] = {str(name): value for name, value in raw_row.items()}
        key = (
            str(row["dataset"]),
            str(row["channel"]),
            float(row["penalty_multiplier"]),
            float(row["practical_effect_threshold"]),
        )
        row["passes_development_margin"] = bool(row["passes_development_margin"])
        result[key] = row
    return result


def run_raw(settings: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    prior = prior_raw_candidates(settings)
    stable_payloads = [
        (
            settings["development_seed_base"],
            start,
            stop,
            dataset,
            channel,
            penalty,
            threshold,
            settings["family_sizes"],
        )
        for dataset, channel, _ in CHANNELS
        for penalty, threshold in detectors_for(settings, dataset, channel)
        if (dataset, channel, penalty, threshold) not in prior
        for start, stop in chunks(settings["development_stable_studies"], 50)
    ]
    power_payloads = [
        (
            settings["development_seed_base"] + 50_000_000,
            start,
            stop,
            dataset,
            channel,
            penalty,
            threshold,
            n,
            effect,
        )
        for dataset, channel, _ in CHANNELS
        for penalty, threshold in detectors_for(settings, dataset, channel)
        if (dataset, channel, penalty, threshold) not in prior
        for n in (250, 500)
        for effect in (0.30, 0.45)
        for start, stop in chunks(settings["development_positive_replicates"], 30)
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        stable_parts = list(executor.map(raw_stable_chunk, stable_payloads))
        power_parts = list(executor.map(raw_power_chunk, power_payloads))
    raw_rows: list[dict[str, Any]] = []
    selected: dict[str, dict[str, float]] = {}
    for dataset, channel, _ in CHANNELS:
        candidates: list[dict[str, Any]] = []
        for penalty, threshold in detectors_for(settings, dataset, channel):
            prior_key = (dataset, channel, penalty, threshold)
            if prior_key in prior:
                candidate = prior[prior_key]
                candidates.append(candidate)
                raw_rows.append(candidate)
                continue
            stable = [
                row
                for row in stable_parts
                if row["dataset"] == dataset
                and row["channel"] == channel
                and row["penalty_multiplier"] == penalty
                and row["practical_effect_threshold"] == threshold
            ]
            studies = sum(int(row["studies"]) for row in stable)
            sequence_alerts = sum(int(row["sequence_alerts"]) for row in stable)
            total_sequences = sum(int(row["total_sequences"]) for row in stable)
            family_events = {
                size: sum(int(row["family_events"][size]) for row in stable)
                for size in settings["family_sizes"]
            }
            power: dict[tuple[int, float], float] = {}
            for n in (250, 500):
                for effect in (0.30, 0.45):
                    parts = [
                        row
                        for row in power_parts
                        if row["dataset"] == dataset
                        and row["channel"] == channel
                        and row["penalty_multiplier"] == penalty
                        and row["practical_effect_threshold"] == threshold
                        and row["n"] == n
                        and row["effect"] == effect
                    ]
                    power[(n, effect)] = sum(int(row["alerts"]) for row in parts) / sum(
                        int(row["trials"]) for row in parts
                    )
            actual_size = 64 if dataset == "multipref" else 28
            family_rate = family_events[actual_size] / studies
            margin = (
                settings["selection_requirements"]["maximum_development_multipref_family_rate"]
                if dataset == "multipref"
                else settings["selection_requirements"][
                    "maximum_development_web_channel_family_rate"
                ]
            )
            candidate = {
                "stage": "raw_detector",
                "dataset": dataset,
                "channel": channel,
                "penalty_multiplier": penalty,
                "practical_effect_threshold": threshold,
                "block_length_rule": "",
                "support_threshold": np.nan,
                "sequence_false_alert_rate": sequence_alerts / total_sequences,
                "family_28_rate": family_events[28] / studies,
                "family_50_rate": family_events[50] / studies,
                "family_64_rate": family_events[64] / studies,
                "n250_delta_error_0.30_recall": power[(250, 0.30)],
                "n250_delta_error_0.45_recall": power[(250, 0.45)],
                "n500_delta_error_0.30_recall": power[(500, 0.30)],
                "n500_delta_error_0.45_recall": power[(500, 0.45)],
                "passes_development_margin": family_rate <= margin,
            }
            candidates.append(candidate)
            raw_rows.append(candidate)
        eligible = [row for row in candidates if row["passes_development_margin"]]
        if not eligible:
            OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(raw_rows).to_csv(OUTPUT_CSV, index=False, lineterminator="\n")
            raise RuntimeError(f"no raw detector passed for {dataset}/{channel}")
        winner = max(
            eligible,
            key=lambda row: (
                min(
                    row["n250_delta_error_0.30_recall"],
                    row["n250_delta_error_0.45_recall"],
                ),
                -row[f"family_{64 if dataset == 'multipref' else 28}_rate"],
                -row["penalty_multiplier"],
                -row["practical_effect_threshold"],
            ),
        )
        selected[f"{dataset}_{channel}"] = {
            "penalty_multiplier": float(winner["penalty_multiplier"]),
            "practical_effect_threshold": float(winner["practical_effect_threshold"]),
        }
    return raw_rows, selected


def run_stability(
    settings: dict[str, Any], selected: dict[str, dict[str, float]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    block_rules = settings["block_length_rules"]
    support_thresholds = settings["candidate_support_thresholds"]
    stable_payloads = [
        (
            settings["development_seed_base"] + 100_000_000,
            settings["development_seed_base"] + 120_000_000,
            start,
            stop,
            dataset,
            selected,
            block_rules,
            support_thresholds,
            settings["family_sizes"],
            settings["stability_replicates"],
            settings["stability_interval_mass"],
        )
        for dataset in ("multipref", "webcrowd25k")
        for start, stop in chunks(settings["development_stable_studies"], 50)
    ]
    power_payloads = [
        (
            settings["development_seed_base"] + 150_000_000,
            settings["development_seed_base"] + 170_000_000,
            start,
            stop,
            dataset,
            channel,
            selected,
            block_rules,
            n,
            effect,
            settings["stability_replicates"],
            settings["stability_interval_mass"],
        )
        for dataset, channel, _ in CHANNELS
        for n in (250, 500)
        for effect in (0.30, 0.45)
        for start, stop in chunks(settings["development_positive_replicates"], 15)
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        stable_parts = list(executor.map(stability_stable_chunk, stable_payloads))
        power_parts = list(executor.map(stability_power_chunk, power_payloads))
    rows: list[dict[str, Any]] = []
    global_candidates: list[dict[str, Any]] = []
    for rule in block_rules:
        for support in support_thresholds:
            channel_metrics: dict[str, dict[str, float]] = {}
            for dataset, channel, _ in CHANNELS:
                parts = [row for row in stable_parts if row["dataset"] == dataset]
                studies = sum(int(row["studies"]) for row in parts)
                counts_by_study: list[int] = []
                for part in parts:
                    counts_by_study.extend(part["events"][rule][str(support)][channel])
                sequence_count = sum(
                    int(part["sequence_counts"][rule][str(support)][channel]) for part in parts
                )
                recalls: dict[tuple[int, float], float] = {}
                for n in (250, 500):
                    for effect in (0.30, 0.45):
                        selected_parts = [
                            part
                            for part in power_parts
                            if part["dataset"] == dataset
                            and part["channel"] == channel
                            and part["n"] == n
                            and part["effect"] == effect
                        ]
                        supports = [
                            value
                            for part in selected_parts
                            for value in part["rows"][rule]["supports"]
                        ]
                        trials = sum(int(part["trials"]) for part in selected_parts)
                        recalls[(n, effect)] = sum(value >= support for value in supports) / trials
                actual_size = 64 if dataset == "multipref" else 28
                family_rate = sum(value > 0 for value in counts_by_study) / studies
                metrics = {
                    "sequence_rate": sequence_count / (studies * 64),
                    "family_rate": family_rate,
                    "recall_250_030": recalls[(250, 0.30)],
                    "recall_250_045": recalls[(250, 0.45)],
                    "recall_500_030": recalls[(500, 0.30)],
                    "recall_500_045": recalls[(500, 0.45)],
                }
                channel_metrics[f"{dataset}_{channel}"] = metrics
                rows.append(
                    {
                        "stage": "complete_policy",
                        "dataset": dataset,
                        "channel": channel,
                        **selected[f"{dataset}_{channel}"],
                        "block_length_rule": rule,
                        "support_threshold": support,
                        "sequence_false_alert_rate": metrics["sequence_rate"],
                        "family_28_rate": family_rate if actual_size == 28 else np.nan,
                        "family_50_rate": np.nan,
                        "family_64_rate": family_rate if actual_size == 64 else np.nan,
                        "n250_delta_error_0.30_recall": metrics["recall_250_030"],
                        "n250_delta_error_0.45_recall": metrics["recall_250_045"],
                        "n500_delta_error_0.30_recall": metrics["recall_500_030"],
                        "n500_delta_error_0.45_recall": metrics["recall_500_045"],
                        "passes_development_margin": True,
                    }
                )
            web_parts = [part for part in stable_parts if part["dataset"] == "webcrowd25k"]
            peer_counts = [
                count for part in web_parts for count in part["events"][rule][str(support)]["peer"]
            ]
            reference_counts = [
                count
                for part in web_parts
                for count in part["events"][rule][str(support)]["reference"]
            ]
            union_rate = np.mean(
                (np.asarray(peer_counts, dtype=int) > 0)
                | (np.asarray(reference_counts, dtype=int) > 0)
            )
            global_recall_values = [
                metrics[key]
                for metrics in channel_metrics.values()
                for key in ("recall_250_030", "recall_250_045")
            ]
            passes = (
                channel_metrics["multipref_peer"]["family_rate"]
                <= settings["selection_requirements"]["maximum_development_multipref_family_rate"]
                and channel_metrics["webcrowd25k_peer"]["family_rate"]
                <= settings["selection_requirements"]["maximum_development_web_channel_family_rate"]
                and channel_metrics["webcrowd25k_reference"]["family_rate"]
                <= settings["selection_requirements"]["maximum_development_web_channel_family_rate"]
                and min(global_recall_values)
                >= settings["selection_requirements"]["minimum_delta_error_0.30_recall"]
            )
            global_candidates.append(
                {
                    "block_length_rule": rule,
                    "stability_support_threshold": support,
                    "web_dataset_union_rate": float(union_rate),
                    "minimum_n250_recall": min(global_recall_values),
                    "passes_development_requirements": passes,
                    "channel_metrics": channel_metrics,
                }
            )
    eligible = [row for row in global_candidates if row["passes_development_requirements"]]
    if not eligible:
        raise RuntimeError("no complete policy passed the development requirements")
    winner = max(
        eligible,
        key=lambda row: (
            row["minimum_n250_recall"],
            -row["web_dataset_union_rate"],
            row["stability_support_threshold"],
            row["block_length_rule"] == "cube_root_bounded",
        ),
    )
    return rows, {"winner": winner, "global_candidates": global_candidates}


def main() -> None:
    settings: dict[str, Any] = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw_rows, selected_detectors = run_raw(settings)
    try:
        stability_rows, selection = run_stability(settings, selected_detectors)
    except RuntimeError as error:
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(raw_rows).to_csv(OUTPUT_CSV, index=False, lineterminator="\n")
        write_json(
            OUTPUT_COMPLETE_FAILURE,
            {
                "development_only": True,
                "development_seed_base": settings["development_seed_base"],
                "locked_seeds_touched": False,
                "observational_temporal_outcomes_inspected": False,
                "selected_raw_detectors": selected_detectors,
                "failure": str(error),
            },
        )
        raise
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_rows + stability_rows).to_csv(OUTPUT_CSV, index=False, lineterminator="\n")
    write_json(
        OUTPUT_SELECTION,
        {
            "development_only": True,
            "development_seed_base": settings["development_seed_base"],
            "locked_seeds_touched": False,
            "observational_temporal_outcomes_inspected": False,
            "selected_detectors": selected_detectors,
            "complete_policy_selection": selection,
            "source_config": str(CONFIG_PATH.relative_to(ROOT)),
        },
    )


if __name__ == "__main__":
    main()
