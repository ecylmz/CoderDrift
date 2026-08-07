#!/usr/bin/env python3
"""Run development-only threshold calibration and emit a reproducible selection."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import pandas as pd

from coderdrift.phase0.benchmark import detect_panel, write_json
from coderdrift.phase0.detection import DetectionConfig
from coderdrift.phase0.simulation import SimulationSpec, simulate_panel

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs/phase0/development.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0"


def seed_for(base: int, *, length_index: int, replicate: int, panel: int, positive: bool) -> int:
    """Allocate non-overlapping, reviewable development seeds."""
    return base + length_index * 100_000 + int(positive) * 50_000 + replicate * 100 + panel


def evaluate_candidate(
    payload: tuple[dict[str, Any], DetectionConfig],
) -> list[dict[str, object]]:
    """Evaluate one declared candidate in an isolated deterministic worker process."""
    settings, candidate = payload
    max_family = max(settings["family_sizes"])
    panels_per_study = max_family // settings["coders_per_panel"]
    rows: list[dict[str, object]] = []
    for length_index, n in enumerate(settings["lengths"]):
        for channel in ("peer", "reference"):
            study_alerts = {size: 0 for size in settings["family_sizes"]}
            false_alerts = 0
            total_sequences = 0
            for replicate in range(settings["development_replicates"]):
                alerts: list[bool] = []
                for panel_index in range(panels_per_study):
                    seed = seed_for(
                        settings["development_seed_base"],
                        length_index=length_index,
                        replicate=replicate,
                        panel=panel_index,
                        positive=False,
                    )
                    panel = simulate_panel(
                        SimulationSpec("S0", n=n, seed=seed, effect=settings["effect"])
                    )
                    alerts.extend(
                        result.alert for result in detect_panel(panel, candidate, channel)
                    )
                false_alerts += sum(alerts)
                total_sequences += len(alerts)
                for family_size in settings["family_sizes"]:
                    study_alerts[family_size] += any(alerts[:family_size])
            rows.append(
                {
                    "record_type": "sequence_false_alert",
                    "n": n,
                    "channel": channel,
                    "family_size": 1,
                    "penalty_multiplier": candidate.penalty_multiplier,
                    "effect_threshold": candidate.effect_threshold,
                    "successes": false_alerts,
                    "trials": total_sequences,
                    "estimate": false_alerts / total_sequences,
                }
            )
            for family_size, alert_count in study_alerts.items():
                rows.append(
                    {
                        "record_type": "study_familywise",
                        "n": n,
                        "channel": channel,
                        "family_size": family_size,
                        "penalty_multiplier": candidate.penalty_multiplier,
                        "effect_threshold": candidate.effect_threshold,
                        "successes": alert_count,
                        "trials": settings["development_replicates"],
                        "estimate": alert_count / settings["development_replicates"],
                    }
                )
            positive_alerts = 0
            location_errors: list[float] = []
            for replicate in range(settings["development_replicates"]):
                seed = seed_for(
                    settings["development_seed_base"],
                    length_index=length_index,
                    replicate=replicate,
                    panel=0,
                    positive=True,
                )
                panel = simulate_panel(
                    SimulationSpec("S1", n=n, seed=seed, effect=settings["effect"])
                )
                result = detect_panel(panel, candidate, channel)[0]
                positive_alerts += result.alert
                if result.alert and result.location is not None:
                    location_errors.append(abs(result.location - panel.change_index) / n)
            rows.append(
                {
                    "record_type": "moderate_recall",
                    "n": n,
                    "channel": channel,
                    "family_size": 1,
                    "penalty_multiplier": candidate.penalty_multiplier,
                    "effect_threshold": candidate.effect_threshold,
                    "successes": positive_alerts,
                    "trials": settings["development_replicates"],
                    "estimate": positive_alerts / settings["development_replicates"],
                    "median_normalized_location_error": (
                        pd.Series(location_errors).median() if location_errors else None
                    ),
                }
            )
    return rows


def run() -> None:
    """Evaluate every declared candidate without consulting locked seeds or real outcomes."""
    settings = json.loads(CONFIG_PATH.read_text())
    candidates = [
        DetectionConfig(penalty_multiplier=penalty, effect_threshold=threshold)
        for penalty in settings["candidate_penalty_multipliers"]
        for threshold in settings["candidate_effect_thresholds"]
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        candidate_rows = executor.map(
            evaluate_candidate, ((settings, candidate) for candidate in candidates)
        )
    rows = [row for group in candidate_rows for row in group]

    results = pd.DataFrame(rows).sort_values(
        ["penalty_multiplier", "effect_threshold", "n", "channel", "record_type"]
    )
    output_path = ARTIFACT_DIR / "development_calibration.csv"
    results.to_csv(output_path, index=False)

    margin = settings["selection_margin"]
    summaries: list[dict[str, object]] = []
    for candidate in candidates:
        selected_rows = results[
            (results["penalty_multiplier"] == candidate.penalty_multiplier)
            & (results["effect_threshold"] == candidate.effect_threshold)
            & (results["n"] == settings["primary_eligible_length"])
        ]
        sequence_max = float(
            selected_rows.loc[
                selected_rows["record_type"] == "sequence_false_alert", "estimate"
            ].max()
        )
        familywise_max = float(
            selected_rows.loc[selected_rows["record_type"] == "study_familywise", "estimate"].max()
        )
        primary_recall_min = float(
            selected_rows.loc[
                (selected_rows["record_type"] == "moderate_recall") & (selected_rows["n"] == 250),
                "estimate",
            ].min()
        )
        summaries.append(
            {
                "penalty_multiplier": candidate.penalty_multiplier,
                "effect_threshold": candidate.effect_threshold,
                "maximum_sequence_false_alert": sequence_max,
                "maximum_familywise_alert": familywise_max,
                "minimum_n250_moderate_recall": primary_recall_min,
                "passes_development_margin": sequence_max <= margin["sequence_false_alert_max"]
                and familywise_max <= margin["study_familywise_max"],
            }
        )
    eligible = [row for row in summaries if row["passes_development_margin"]]
    if not eligible:
        raise RuntimeError("No candidate passed the prespecified development safety margin")
    selected = max(
        eligible,
        key=lambda row: (
            cast(float, row["minimum_n250_moderate_recall"]),
            -cast(float, row["maximum_familywise_alert"]),
            -cast(float, row["penalty_multiplier"]),
            -cast(float, row["effect_threshold"]),
        ),
    )
    write_json(
        ARTIFACT_DIR / "development_selection.json",
        {
            "development_only": True,
            "selection_rule": (
                "Maximize the worse-channel n=250 moderate S1 recall among candidates "
                "meeting every prespecified development safety margin; break ties by lower "
                "maximum familywise rate, then lower penalty and threshold."
            ),
            "selected": selected,
            "candidate_summaries": summaries,
            "source_config": str(CONFIG_PATH.relative_to(ROOT)),
        },
    )


if __name__ == "__main__":
    run()
