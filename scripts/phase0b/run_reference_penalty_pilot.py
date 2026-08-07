#!/usr/bin/env python3
"""Development-only pilot for a scale-appropriate binary-reference penalty range."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from coderdrift.phase0.detection import DetectionConfig, detect_pelt
from coderdrift.phase0b.simulation import TransportSpec, simulate_sequence

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/phase0b/development_reference_penalty_pilot.csv"
DEVELOPMENT_BASE = 1_000_000_210_900_000_000
PENALTIES = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00)
STABLE_STUDIES = 200
POSITIVE_REPLICATES = 120
FAMILY_SIZE = 28
STRESS_SIZE = 64


def values(seed: int, *, effect: float) -> Any:
    panel = simulate_sequence(
        TransportSpec(
            dataset_design="webcrowd25k",
            n=250,
            seed=seed,
            change_shape="stable" if effect == 0 else "abrupt",
            change_fraction=0.4,
            delta_error=effect,
            label_distribution="webcrowd25k",
            missing_rate=0.1,
        )
    )
    return panel.reference


def stable_chunk(payload: tuple[float, int, int]) -> dict[str, Any]:
    penalty, start, stop = payload
    detector = DetectionConfig(penalty, 0.04)
    sequence_alerts = 0
    family_events = 0
    stress_events = 0
    for study in range(start, stop):
        alerts = [
            detect_pelt(
                values(DEVELOPMENT_BASE + study * 100_000 + sequence, effect=0), detector
            ).alert
            for sequence in range(STRESS_SIZE)
        ]
        sequence_alerts += sum(alerts)
        family_events += any(alerts[:FAMILY_SIZE])
        stress_events += any(alerts)
    return {
        "penalty": penalty,
        "studies": stop - start,
        "sequence_alerts": sequence_alerts,
        "family_events": family_events,
        "stress_events": stress_events,
    }


def power_chunk(payload: tuple[float, float, int, int]) -> dict[str, Any]:
    penalty, effect, start, stop = payload
    detector = DetectionConfig(penalty, 0.04)
    alerts = 0
    for replicate in range(start, stop):
        seed = DEVELOPMENT_BASE + 500_000_000 + round(effect * 100) * 10_000 + replicate
        alerts += detect_pelt(values(seed, effect=effect), detector).alert
    return {"penalty": penalty, "effect": effect, "trials": stop - start, "alerts": alerts}


def chunks(total: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + size)) for start in range(0, total, size)]


def main() -> None:
    stable_payloads = [
        (penalty, start, stop)
        for penalty in PENALTIES
        for start, stop in chunks(STABLE_STUDIES, 25)
    ]
    power_payloads = [
        (penalty, effect, start, stop)
        for penalty in PENALTIES
        for effect in (0.30, 0.45)
        for start, stop in chunks(POSITIVE_REPLICATES, 30)
    ]
    with ProcessPoolExecutor(max_workers=32) as executor:
        stable_parts = list(executor.map(stable_chunk, stable_payloads))
        power_parts = list(executor.map(power_chunk, power_payloads))
    rows: list[dict[str, Any]] = []
    for penalty in PENALTIES:
        stable = [part for part in stable_parts if part["penalty"] == penalty]
        studies = sum(int(part["studies"]) for part in stable)
        sequence_alerts = sum(int(part["sequence_alerts"]) for part in stable)
        row: dict[str, Any] = {
            "development_only": True,
            "development_seed_base": DEVELOPMENT_BASE,
            "penalty_multiplier": penalty,
            "practical_effect_threshold": 0.04,
            "stable_studies": studies,
            "sequence_false_alert_rate": sequence_alerts / (studies * STRESS_SIZE),
            "family_28_rate": sum(int(part["family_events"]) for part in stable) / studies,
            "family_64_rate": sum(int(part["stress_events"]) for part in stable) / studies,
        }
        for effect in (0.30, 0.45):
            selected = [
                part
                for part in power_parts
                if part["penalty"] == penalty and part["effect"] == effect
            ]
            row[f"n250_delta_error_{effect:.2f}_raw_recall"] = sum(
                int(part["alerts"]) for part in selected
            ) / sum(int(part["trials"]) for part in selected)
        rows.append(row)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
