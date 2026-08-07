"""Prospective simulated calibration on a development seed namespace."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from coderdrift.config import CalibrationConfig
from coderdrift.temporal.pelt import detect


def _seed(base: int, *parts: int) -> int:
    payload = ":".join(str(value) for value in (base, *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def simulate_sequence(
    *, n: int, baseline: float, effect: float, seed: int, changed: bool
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    probability = np.full(n, baseline, dtype=float)
    if changed:
        probability[n // 2 :] += effect
    return rng.binomial(1, probability).astype(float)


def evaluate_candidate(
    config: CalibrationConfig,
    *,
    penalty: float,
    replicates: int,
    seed_base: int,
) -> dict[str, float]:
    stable_alerts = 0
    effect_alerts = {effect: 0 for effect in config.observed_effects}
    location_errors: dict[float, list[float]] = {effect: [] for effect in config.observed_effects}
    for replicate in range(replicates):
        stable = simulate_sequence(
            n=config.minimum_sequence_length,
            baseline=config.baseline_probability,
            effect=0.0,
            seed=_seed(seed_base, 0, replicate),
            changed=False,
        )
        stable_result = detect(
            stable,
            penalty_multiplier=penalty,
            practical_effect_threshold=config.practical_effect_threshold,
        )
        stable_alerts += int(stable_result.alert)
        for effect_index, effect in enumerate(config.observed_effects, start=1):
            changed = simulate_sequence(
                n=config.minimum_sequence_length,
                baseline=config.baseline_probability,
                effect=effect,
                seed=_seed(seed_base, effect_index, replicate),
                changed=True,
            )
            result = detect(
                changed,
                penalty_multiplier=penalty,
                practical_effect_threshold=config.practical_effect_threshold,
            )
            if result.alert and result.location is not None:
                effect_alerts[effect] += 1
                location_errors[effect].append(
                    abs(result.location - config.minimum_sequence_length // 2)
                    / config.minimum_sequence_length
                )
    record: dict[str, float] = {
        "penalty_multiplier": penalty,
        "stable_false_alert_probability": stable_alerts / replicates,
    }
    for effect in config.observed_effects:
        key = f"effect_{effect:.3f}"
        record[f"{key}_recall"] = effect_alerts[effect] / replicates
        record[f"{key}_median_normalized_location_error"] = (
            float(np.median(location_errors[effect])) if location_errors[effect] else float("nan")
        )
    return record


def calibrate(config: CalibrationConfig) -> Path:
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    records = [
        evaluate_candidate(
            config,
            penalty=penalty,
            replicates=config.development_replicates,
            seed_base=config.development_seed_namespace,
        )
        for penalty in config.penalty_candidates
    ]
    candidates = pd.DataFrame.from_records(records).sort_values("penalty_multiplier")
    recall_columns = [
        str(column) for column in candidates.columns if str(column).endswith("_recall")
    ]
    eligible = candidates.loc[
        (candidates["stable_false_alert_probability"] <= config.sequence_false_alert_target)
        & (candidates[recall_columns].min(axis=1) >= 0.80)
    ]
    if eligible.empty:
        selected: dict[str, object] = {
            "status": "REVISE",
            "reason": "no candidate met development false-alert and recall gates",
        }
    else:
        # Prefer the most conservative passing candidate; ties favor better minimum recall.
        choice = eligible.sort_values(
            ["penalty_multiplier", *recall_columns],
            ascending=[False] + [False] * len(recall_columns),
        ).iloc[0]
        selected = {
            "status": "SELECTED_FOR_LOCKED_VALIDATION",
            "penalty_multiplier": float(choice["penalty_multiplier"]),
            "selection_rule": (
                "largest penalty meeting <=0.05 stable alert and >=0.80 recall "
                "for every declared effect"
            ),
            "development_seed_namespace": config.development_seed_namespace,
            "real_temporal_outcomes_inspected": False,
        }
    candidates.to_csv(output / "development_candidates.csv", index=False, lineterminator="\n")
    (output / "selection.json").write_text(
        json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "calibration_config.json").write_text(
        config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return output
