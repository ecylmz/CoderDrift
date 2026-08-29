"""Disjoint-seed validation and fail-closed immutable profile locking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pandas as pd
from scipy.stats import beta

from coderdrift.calibration.development import evaluate_generated_sequence
from coderdrift.calibration.profile import (
    PROFILE_ROOT,
    CalibrationProfile,
    write_locked_profile,
)
from coderdrift.config import CalibrationConfig
from coderdrift.provenance.manifest import sha256_file
from coderdrift.simulation.generator import deterministic_seed, simulate_family


def one_sided_upper(successes: int, trials: int, confidence: float = 0.95) -> float:
    """Exact one-sided binomial bound for independent Monte Carlo events."""
    if successes == trials:
        return 1.0
    return float(beta.ppf(confidence, successes + 1, trials - successes))


def _locked_replicates(config: CalibrationConfig, penalty: float) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(config.resolved_scenarios):
        stable = scenario.change_shape == "stable"
        family_size = config.family_size if stable else 1
        for replicate in range(config.locked_replicates):
            seed = deterministic_seed(
                config.locked_seed_namespace, "scenario", scenario_index, replicate
            )
            family = simulate_family(
                design=config.resolved_design,
                scenario=scenario,
                evidence_channel=config.evidence_channel,
                label_type=config.label_type,
                family_size=family_size,
                seed=seed,
            )
            for member, generated in enumerate(family):
                records.append(
                    {
                        "scenario_id": scenario.scenario_id,
                        "replicate": replicate,
                        "family_member": member,
                        "seed": deterministic_seed(seed, "member", member),
                        **evaluate_generated_sequence(
                            generated,
                            scenario=scenario,
                            penalty=penalty,
                            practical_effect_threshold=config.practical_effect_threshold,
                            minimum_sequence_length=config.minimum_sequence_length,
                            support_threshold=config.support_threshold,
                            support_replicates=config.support_replicates,
                            support_seed=deterministic_seed(
                                config.locked_seed_namespace,
                                "support",
                                scenario_index,
                                replicate,
                                member,
                            ),
                            qualify_support=True,
                        ),
                    }
                )
    return pd.DataFrame.from_records(records).sort_values(
        ["scenario_id", "replicate", "family_member"]
    )


def _summarize_locked(
    config: CalibrationConfig, replicates: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object]]:
    summary = (
        replicates.groupby("scenario_id", sort=True)
        .agg(
            sequence_evaluations=("family_member", "size"),
            independent_replications=("replicate", "nunique"),
            eligible_rate=("eligible_sequence", "mean"),
            raw_alert_rate=("raw_alert", "mean"),
            support_qualified_alert_or_recall_rate=(
                "support_qualified_alert",
                "mean",
            ),
            median_support_probability=("support_probability", "median"),
            median_normalized_location_error=(
                "nearest_true_change_normalized_error",
                "median",
            ),
            q25_normalized_location_error=(
                "nearest_true_change_normalized_error",
                lambda values: values.quantile(0.25),
            ),
            q75_normalized_location_error=(
                "nearest_true_change_normalized_error",
                lambda values: values.quantile(0.75),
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
    scenario_lookup = {
        scenario.scenario_id: scenario for scenario in config.resolved_scenarios
    }
    summary["change_shape"] = summary["scenario_id"].map(
        lambda value: scenario_lookup[str(value)].change_shape
    )
    stable_ids = {
        scenario.scenario_id
        for scenario in config.resolved_scenarios
        if scenario.change_shape == "stable"
    }
    stable = replicates.loc[replicates["scenario_id"].isin(stable_ids)]
    family_events = (
        stable.groupby(["scenario_id", "replicate"], sort=True)[
            ["raw_alert", "support_qualified_alert"]
        ]
        .any()
        .reset_index()
    )
    raw_family_alerts = int(family_events["raw_alert"].sum())
    qualified_family_alerts = int(family_events["support_qualified_alert"].sum())
    family_trials = len(family_events)
    family_summary = {
        "independent_monte_carlo_unit": "one complete simulated analysis family",
        "family_alert_definition": "at least one support-qualified alert in the family",
        "family_trials": family_trials,
        "raw_family_alerts": raw_family_alerts,
        "raw_family_alert_rate": raw_family_alerts / family_trials,
        "support_qualified_family_alerts": qualified_family_alerts,
        "support_qualified_family_alert_rate": qualified_family_alerts / family_trials,
        "family_one_sided_clopper_pearson_upper_95": one_sided_upper(
            qualified_family_alerts, family_trials
        ),
        "sequence_rate_note": (
            "Sequence alert rates are descriptive because members share each simulated family; "
            "no sequence-level binomial confidence bound is reported."
        ),
    }
    return summary, family_summary


def _profile_from_validation(
    config: CalibrationConfig,
    *,
    penalty: float,
    family_summary: dict[str, object],
    artifact_hashes: dict[str, str],
) -> CalibrationProfile:
    changed = [
        scenario for scenario in config.resolved_scenarios if scenario.change_shape != "stable"
    ]
    shapes = tuple(sorted({scenario.change_shape for scenario in changed}))
    locations = tuple(
        sorted({location for scenario in changed for location in scenario.change_locations})
    )
    effects = tuple(sorted({scenario.effect_size for scenario in changed}))
    design = config.resolved_design
    known_unsupported = (
        "conditions outside the exact declared null DGP and validated scenario domain",
        "causal attribution to fatigue, deterioration, negligence, or bias",
        "distribution-free false-alert guarantees for arbitrary real datasets",
    )
    family_bound = float(
        cast(float, family_summary["family_one_sided_clopper_pearson_upper_95"])
    )
    return CalibrationProfile(
        profile_id=config.profile_id,
        profile_version=config.profile_version,
        dataset_role=config.dataset_role,
        label_type=config.label_type,
        label_order=config.label_order,
        evidence_channel=config.evidence_channel,
        metric=config.metric,
        assignment_design=config.assignment_design,
        reference_mapping=None,
        primary_dimension=config.primary_dimension,
        minimum_sequence_length=config.minimum_sequence_length,
        family_definition=f"declared analysis family of {config.family_size} sequences",
        family_size=config.family_size,
        dataset_union_definition=None,
        pelt_cost="l2",
        penalty_multiplier=penalty,
        practical_effect_threshold=config.practical_effect_threshold,
        minimum_segment_rule="max(20,ceil(0.10*n))",
        candidate_jump_rule="max(1,floor(n/50))",
        support_method="sequence-preserving segment-wise block bootstrap",
        support_threshold=config.support_threshold,
        block_length_rule="bounded_cube_root",
        inner_replicates=config.support_replicates,
        development_seed_namespace=config.development_seed_namespace,
        locked_seed_namespace=config.locked_seed_namespace,
        validated_effect_domain=f"latent error changes {effects}; observed effects are artifacted",
        validated_change_shape=", ".join(shapes),
        validated_location_domain=str(locations),
        sequence_false_alert_bound=config.sequence_false_alert_target,
        family_false_alert_bound=family_bound,
        dataset_union_false_alert_bound=None,
        validation_artifact_hashes=artifact_hashes,
        known_limitations=known_unsupported,
        calibrated_null_dgp=design.model_dump(mode="json"),
        validated_change_shapes=shapes,
        validated_change_location_domain=locations,
        validated_effect_sizes=effects,
        dependence_assumptions=(
            f"{design.dependence.structure}; rho={design.dependence.rho}; "
            f"block_length={design.dependence.block_length}"
        ),
        overlap_missingness_assumptions=(
            f"assignment={design.assignment.model_dump(mode='json')}; "
            f"missingness={design.missingness.model_dump(mode='json')}"
        ),
        heterogeneity_assumptions=str(design.heterogeneity.model_dump(mode="json")),
        family_definition_metadata={
            "size": config.family_size,
            "independent_monte_carlo_unit": "simulated family replicate",
            "family_false_alert_event": "at least one support-qualified alert",
        },
        sequence_length_domain=design.sequence_lengths,
        known_unsupported_conditions=known_unsupported,
        artifact_provenance={
            "schema_version": "coderdrift-calibration-locked-2",
            "artifact_hashes": artifact_hashes,
            "real_temporal_outcomes_inspected": False,
            "automatic_retuning": False,
        },
    )


def lock_profile(calibration_run: Path) -> Path:
    """Validate once on untouched seeds and write a profile only when every gate passes."""
    config = CalibrationConfig.model_validate_json(
        (calibration_run / "calibration_config.json").read_text(encoding="utf-8")
    )
    selection: dict[str, Any] = json.loads(
        (calibration_run / "selection.json").read_text(encoding="utf-8")
    )
    if selection.get("status") != "SELECTED_FOR_LOCKED_VALIDATION":
        raise RuntimeError("development calibration did not select a lock candidate")
    if selection.get("development_seed_namespace") != config.development_seed_namespace:
        raise RuntimeError("selection artifact does not match the development seed namespace")
    penalty = float(selection["penalty_multiplier"])
    replicates = _locked_replicates(config, penalty)
    scenario_summary, family_summary = _summarize_locked(config, replicates)
    stable_summary = scenario_summary.loc[scenario_summary["change_shape"] == "stable"]
    changed_summary = scenario_summary.loc[scenario_summary["change_shape"] != "stable"]
    maximum_sequence_false_alert = float(
        stable_summary["support_qualified_alert_or_recall_rate"].max()
    )
    minimum_recall = float(
        changed_summary["support_qualified_alert_or_recall_rate"].min()
    )
    family_bound = float(
        cast(float, family_summary["family_one_sided_clopper_pearson_upper_95"])
    )
    gate_pass = (
        maximum_sequence_false_alert <= config.sequence_false_alert_target
        and family_bound <= config.family_false_alert_target
        and minimum_recall >= config.minimum_recall
        and float(scenario_summary["eligible_rate"].min()) == 1.0
    )
    validation = {
        "schema_version": "coderdrift-calibration-locked-2",
        "gate_pass": gate_pass,
        "penalty_multiplier": penalty,
        "maximum_descriptive_sequence_false_alert_rate": maximum_sequence_false_alert,
        "minimum_support_qualified_recall": minimum_recall,
        "required_minimum_recall": config.minimum_recall,
        "family_false_alert_target": config.family_false_alert_target,
        "sequence_false_alert_rate_target": config.sequence_false_alert_target,
        "locked_seed_namespace": config.locked_seed_namespace,
        "development_seed_namespace_used": False,
        "real_temporal_outcomes_inspected": False,
        "automatic_retuning": False,
        **family_summary,
    }
    replicate_path = calibration_run / "locked_replicates.parquet"
    scenario_path = calibration_run / "locked_scenario_summary.csv"
    validation_path = calibration_run / "locked_validation.json"
    replicates.to_parquet(replicate_path, index=False)
    scenario_summary.to_csv(scenario_path, index=False, lineterminator="\n")
    validation_path.write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    hashed_inputs = [
        calibration_run / "calibration_config.json",
        calibration_run / "development_manifest.json",
        calibration_run / "selection.json",
        replicate_path,
        scenario_path,
        validation_path,
    ]
    artifact_hashes = {path.name: sha256_file(path) for path in hashed_inputs}
    locked_manifest = {
        "schema_version": "coderdrift-calibration-locked-2",
        "gate_pass": gate_pass,
        "locked_seed_namespace": config.locked_seed_namespace,
        "development_seed_namespace_used": False,
        "real_temporal_outcomes_inspected": False,
        "automatic_retuning": False,
        "artifact_hashes": artifact_hashes,
    }
    (calibration_run / "locked_manifest.json").write_text(
        json.dumps(locked_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not gate_pass:
        raise RuntimeError("locked validation failed; claims must narrow without retuning")
    profile = _profile_from_validation(
        config,
        penalty=penalty,
        family_summary=family_summary,
        artifact_hashes=artifact_hashes,
    )
    run_profile = write_locked_profile(profile, calibration_run / f"{config.profile_id}.json")
    if config.register_profile:
        return write_locked_profile(profile, PROFILE_ROOT / f"{config.profile_id}.json")
    return run_profile
