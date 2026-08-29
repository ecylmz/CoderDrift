"""Prospective design-aware calibration on a development seed namespace."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from coderdrift.config import CalibrationConfig, CalibrationScenarioConfig
from coderdrift.provenance.manifest import sha256_file
from coderdrift.simulation.generator import (
    GeneratedSequence,
    deterministic_seed,
    simulate_family,
)
from coderdrift.temporal.pelt import detect
from coderdrift.temporal.support import stability_region

_seed = deterministic_seed


def simulate_sequence(
    *, n: int, baseline: float, effect: float, seed: int, changed: bool
) -> np.ndarray:
    """Backwards-compatible independent Bernoulli fixture used by older clients."""
    rng = np.random.default_rng(seed)
    probability = np.full(n, baseline, dtype=float)
    if changed:
        probability[n // 2 :] += effect
    return rng.binomial(1, probability).astype(float)


def evaluate_generated_sequence(
    generated: GeneratedSequence,
    *,
    scenario: CalibrationScenarioConfig,
    penalty: float,
    practical_effect_threshold: float,
    minimum_sequence_length: int,
    support_threshold: float,
    support_replicates: int,
    support_seed: int,
    qualify_support: bool,
) -> dict[str, object]:
    eligible = generated.observed_length >= minimum_sequence_length
    if eligible:
        result = detect(
            generated.values,
            penalty_multiplier=penalty,
            practical_effect_threshold=practical_effect_threshold,
        )
    else:
        result = None
    raw_alert = bool(result is not None and result.alert)
    support_probability: float | None = None
    support_qualified = False
    if (
        qualify_support
        and result is not None
        and result.alert
        and result.location is not None
    ):
        region = stability_region(
            generated.values,
            penalty_multiplier=penalty,
            practical_effect_threshold=practical_effect_threshold,
            replicates=support_replicates,
            seed=support_seed,
        )
        support_probability = region.support_probability
        support_qualified = support_probability >= support_threshold
    location = result.location if result is not None else None
    nearest_error: float | None = None
    if (
        location is not None
        and generated.true_change_locations
        and scenario.change_shape != "gradual"
        and generated.observed_length > 0
    ):
        nearest_error = min(
            abs(location - truth) for truth in generated.true_change_locations
        ) / generated.observed_length
    return {
        **generated.metadata(),
        "eligible_sequence": eligible,
        "raw_alert": raw_alert,
        "support_probability": support_probability,
        "support_qualified_alert": support_qualified,
        "detected_location": location,
        "nearest_true_change_normalized_error": nearest_error,
        "failure_or_no_detection": not raw_alert,
    }


def _candidate_replicates(
    config: CalibrationConfig,
    *,
    penalty: float,
    replicates: int,
    seed_base: int,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(config.resolved_scenarios):
        for replicate in range(replicates):
            seed = deterministic_seed(seed_base, "scenario", scenario_index, replicate)
            generated = simulate_family(
                design=config.resolved_design,
                scenario=scenario,
                evidence_channel=config.evidence_channel,
                label_type=config.label_type,
                family_size=1,
                seed=seed,
            )[0]
            records.append(
                {
                    "penalty_multiplier": penalty,
                    "scenario_id": scenario.scenario_id,
                    "replicate": replicate,
                    "seed": seed,
                    **evaluate_generated_sequence(
                        generated,
                        scenario=scenario,
                        penalty=penalty,
                        practical_effect_threshold=config.practical_effect_threshold,
                        minimum_sequence_length=config.minimum_sequence_length,
                        support_threshold=config.support_threshold,
                        support_replicates=config.support_replicates,
                        support_seed=deterministic_seed(
                            seed_base, "support", scenario_index, replicate
                        ),
                        qualify_support=False,
                    ),
                }
            )
    return pd.DataFrame.from_records(records)


def _scenario_summary(replicates: pd.DataFrame) -> pd.DataFrame:
    return (
        replicates.groupby(["penalty_multiplier", "scenario_id"], sort=True)
        .agg(
            replications=("replicate", "size"),
            eligible_rate=("eligible_sequence", "mean"),
            raw_alert_rate=("raw_alert", "mean"),
            median_normalized_location_error=(
                "nearest_true_change_normalized_error",
                "median",
            ),
            q90_normalized_location_error=(
                "nearest_true_change_normalized_error",
                lambda values: values.quantile(0.90),
            ),
            mean_observed_metric_change=("observed_metric_change", "mean"),
            mean_availability_rate=("availability_rate", "mean"),
            failure_or_no_detection_count=("failure_or_no_detection", "sum"),
        )
        .reset_index()
    )


def evaluate_candidate(
    config: CalibrationConfig,
    *,
    penalty: float,
    replicates: int,
    seed_base: int,
) -> dict[str, float]:
    """Return the legacy compact candidate summary using the generalized DGP."""
    frame = _candidate_replicates(
        config, penalty=penalty, replicates=replicates, seed_base=seed_base
    )
    scenarios = {scenario.scenario_id: scenario for scenario in config.resolved_scenarios}
    shapes = frame["scenario_id"].map(lambda value: scenarios[str(value)].change_shape)
    stable = frame.loc[shapes == "stable"]
    changed = frame.loc[shapes != "stable"]
    return {
        "penalty_multiplier": penalty,
        "stable_false_alert_probability": float(stable["raw_alert"].mean()),
        "minimum_changed_recall": float(
            changed.groupby("scenario_id", sort=True)["raw_alert"].mean().min()
        ),
    }


def calibrate(config: CalibrationConfig) -> Path:
    """Evaluate declared candidates and freeze one result-blind selection decision."""
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    all_replicates = pd.concat(
        [
            _candidate_replicates(
                config,
                penalty=penalty,
                replicates=config.development_replicates,
                seed_base=config.development_seed_namespace,
            )
            for penalty in config.penalty_candidates
        ],
        ignore_index=True,
    ).sort_values(["penalty_multiplier", "scenario_id", "replicate"])
    scenario_summary = _scenario_summary(all_replicates)
    scenario_lookup = {
        scenario.scenario_id: scenario for scenario in config.resolved_scenarios
    }
    candidate_rows: list[dict[str, object]] = []
    for penalty, group in scenario_summary.groupby("penalty_multiplier", sort=True):
        stable = group.loc[
            group["scenario_id"].map(
                lambda value: scenario_lookup[str(value)].change_shape == "stable"
            )
        ]
        changed = group.loc[
            group["scenario_id"].map(
                lambda value: scenario_lookup[str(value)].change_shape != "stable"
            )
        ]
        candidate_rows.append(
            {
                "penalty_multiplier": penalty,
                "maximum_stable_false_alert_rate": float(stable["raw_alert_rate"].max()),
                "minimum_changed_raw_recall": float(changed["raw_alert_rate"].min()),
                "minimum_eligibility_rate": float(group["eligible_rate"].min()),
            }
        )
    candidates = pd.DataFrame.from_records(candidate_rows).sort_values("penalty_multiplier")
    eligible = candidates.loc[
        (
            candidates["maximum_stable_false_alert_rate"]
            <= config.sequence_false_alert_target
        )
        & (candidates["minimum_changed_raw_recall"] >= config.minimum_recall)
        & (candidates["minimum_eligibility_rate"] == 1.0)
    ]
    if eligible.empty:
        selected: dict[str, object] = {
            "status": "REVISE",
            "reason": "no candidate met the prespecified development gates",
            "automatic_retuning": False,
        }
    else:
        choice = eligible.sort_values(
            ["penalty_multiplier", "minimum_changed_raw_recall"],
            ascending=[False, False],
        ).iloc[0]
        selected = {
            "status": "SELECTED_FOR_LOCKED_VALIDATION",
            "penalty_multiplier": float(choice["penalty_multiplier"]),
            "selection_rule": (
                "largest candidate meeting the declared stable false-alert, minimum raw "
                "recall, and sequence-eligibility gates"
            ),
            "development_seed_namespace": config.development_seed_namespace,
            "locked_seed_namespace_not_used": config.locked_seed_namespace,
            "real_temporal_outcomes_inspected": False,
            "automatic_retuning": False,
        }
    config_path = output / "calibration_config.json"
    replicate_path = output / "development_replicates.parquet"
    scenario_path = output / "development_scenario_summary.csv"
    candidate_path = output / "development_candidates.csv"
    selection_path = output / "selection.json"
    config_path.write_text(
        config.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8"
    )
    all_replicates.to_parquet(replicate_path, index=False)
    scenario_summary.to_csv(scenario_path, index=False, lineterminator="\n")
    candidates.to_csv(candidate_path, index=False, lineterminator="\n")
    selection_path.write_text(
        json.dumps(selected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    artifacts = [config_path, replicate_path, scenario_path, candidate_path, selection_path]
    manifest = {
        "schema_version": "coderdrift-calibration-development-2",
        "stage": "development calibration and candidate selection",
        "development_seed_namespace": config.development_seed_namespace,
        "locked_seed_namespace_used": False,
        "real_temporal_outcomes_inspected": False,
        "automatic_retuning": False,
        "artifact_hashes": {path.name: sha256_file(path) for path in artifacts},
    }
    (output / "development_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
