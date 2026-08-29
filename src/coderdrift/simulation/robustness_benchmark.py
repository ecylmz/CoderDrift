"""Frozen-profile robustness benchmark over prespecified design departures."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from coderdrift.calibration.development import evaluate_generated_sequence
from coderdrift.calibration.locking import one_sided_upper
from coderdrift.calibration.profile import load_profile
from coderdrift.config import (
    AssignmentSimulationConfig,
    CalibrationScenarioConfig,
    CompositionSimulationConfig,
    DependenceSimulationConfig,
    HeterogeneitySimulationConfig,
    MissingnessSimulationConfig,
    ReferenceSimulationConfig,
    SimulationDesignConfig,
)
from coderdrift.phase0b.simulation import MULTIPREF_DISTRIBUTIONS, WEBCROWD_DISTRIBUTION
from coderdrift.provenance.manifest import sha256_file
from coderdrift.simulation.generator import deterministic_seed, simulate_family


@dataclass(frozen=True)
class RobustnessScenario:
    scenario_id: str
    departure_group: str
    departure_types: str
    change_shape: Literal["stable", "abrupt", "gradual", "multiple"]
    change_locations: tuple[float, ...]
    effect_size: float
    dependence_structure: Literal["independent", "ar1", "local_block"] = "independent"
    dependence_rho: float = 0.0
    assignment_structure: Literal[
        "fixed_overlap", "rotating_overlap", "changing_overlap"
    ] = "rotating_overlap"
    overlap_probability: float = 0.75
    late_overlap_probability: float = 0.75
    missingness_structure: Literal["none", "mcar", "increasing"] = "none"
    missing_probability: float = 0.0
    late_missing_probability: float = 0.0
    item_difficulty_sd: float = 0.0
    target_coder_sd: float = 0.0
    peer_coder_sd: float = 0.0
    item_composition: Literal["stable", "changing"] = "stable"
    coder_composition: Literal["stable", "changing"] = "stable"
    late_peer_error_shift: float = 0.0

    @property
    def no_change(self) -> bool:
        return self.change_shape == "stable"


def robustness_scenarios() -> tuple[RobustnessScenario, ...]:
    """Prespecified fractional matrix; no row is selected from observed performance."""
    rows = [
        RobustnessScenario("stable_baseline", "no change", "no change", "stable", (), 0.0),
    ]
    rows.extend(
        RobustnessScenario(
            f"abrupt_location_{location:.2f}",
            "change location",
            "abrupt; location",
            "abrupt",
            (location,),
            0.30,
        )
        for location in (0.25, 0.50, 0.75)
    )
    rows.extend(
        RobustnessScenario(
            f"gradual_location_{location:.2f}",
            "gradual drift",
            "gradual; location",
            "gradual",
            (location,),
            0.30,
        )
        for location in (0.25, 0.50, 0.75)
    )
    rows.extend(
        [
            RobustnessScenario(
                "abrupt_effect_weak", "effect size", "weak effect", "abrupt", (0.50,), 0.15
            ),
            RobustnessScenario(
                "abrupt_effect_strong",
                "effect size",
                "strong effect",
                "abrupt",
                (0.50,),
                0.45,
            ),
        ]
    )
    rows.extend(
        RobustnessScenario(
            f"multiple_effect_{effect:.2f}",
            "multiple changes",
            "two changes; effect size",
            "multiple",
            (0.25, 0.75),
            effect,
        )
        for effect in (0.15, 0.30, 0.45)
    )
    rows.extend(
        [
            RobustnessScenario(
                "dependence_moderate",
                "dependence",
                "moderate local dependence",
                "abrupt",
                (0.50,),
                0.30,
                dependence_structure="ar1",
                dependence_rho=0.40,
            ),
            RobustnessScenario(
                "dependence_strong",
                "dependence",
                "strong local dependence",
                "abrupt",
                (0.50,),
                0.30,
                dependence_structure="ar1",
                dependence_rho=0.70,
            ),
            RobustnessScenario(
                "reduced_overlap",
                "missingness and overlap",
                "reduced overlap; MCAR",
                "abrupt",
                (0.50,),
                0.30,
                overlap_probability=0.40,
                late_overlap_probability=0.40,
                missingness_structure="mcar",
                missing_probability=0.15,
                late_missing_probability=0.15,
            ),
            RobustnessScenario(
                "changing_overlap_missingness",
                "missingness and overlap",
                "changing overlap; increasing missingness",
                "abrupt",
                (0.50,),
                0.30,
                assignment_structure="changing_overlap",
                overlap_probability=0.80,
                late_overlap_probability=0.35,
                missingness_structure="increasing",
                missing_probability=0.02,
                late_missing_probability=0.25,
            ),
            RobustnessScenario(
                "coder_heterogeneity",
                "heterogeneity",
                "heterogeneous coder effects",
                "abrupt",
                (0.50,),
                0.30,
                target_coder_sd=0.08,
                peer_coder_sd=0.08,
            ),
            RobustnessScenario(
                "item_heterogeneity",
                "heterogeneity",
                "heterogeneous item difficulty",
                "abrupt",
                (0.50,),
                0.30,
                item_difficulty_sd=0.08,
            ),
            RobustnessScenario(
                "coder_item_heterogeneity",
                "heterogeneity",
                "heterogeneous coder and item effects",
                "abrupt",
                (0.50,),
                0.30,
                item_difficulty_sd=0.08,
                target_coder_sd=0.08,
                peer_coder_sd=0.08,
            ),
            RobustnessScenario(
                "item_composition_change",
                "composition",
                "varying item composition",
                "abrupt",
                (0.50,),
                0.30,
                item_composition="changing",
            ),
            RobustnessScenario(
                "coder_composition_change",
                "composition",
                "varying coder composition",
                "abrupt",
                (0.50,),
                0.30,
                coder_composition="changing",
                late_peer_error_shift=0.12,
            ),
            RobustnessScenario(
                "item_coder_composition_change",
                "composition",
                "varying item and coder composition",
                "abrupt",
                (0.50,),
                0.30,
                item_composition="changing",
                coder_composition="changing",
                late_peer_error_shift=0.12,
            ),
            RobustnessScenario(
                "stable_dependence",
                "no-change stress",
                "no change; moderate dependence",
                "stable",
                (),
                0.0,
                dependence_structure="ar1",
                dependence_rho=0.40,
            ),
            RobustnessScenario(
                "stable_changing_overlap",
                "no-change stress",
                "no change; changing overlap and missingness",
                "stable",
                (),
                0.0,
                assignment_structure="changing_overlap",
                overlap_probability=0.80,
                late_overlap_probability=0.35,
                missingness_structure="increasing",
                missing_probability=0.02,
                late_missing_probability=0.25,
            ),
            RobustnessScenario(
                "stable_heterogeneity",
                "no-change stress",
                "no change; coder and item heterogeneity",
                "stable",
                (),
                0.0,
                item_difficulty_sd=0.08,
                target_coder_sd=0.08,
                peer_coder_sd=0.08,
            ),
            RobustnessScenario(
                "stable_composition_change",
                "no-change stress",
                "no injected coder change; varying composition",
                "stable",
                (),
                0.0,
                item_composition="changing",
                coder_composition="changing",
                late_peer_error_shift=0.12,
            ),
            RobustnessScenario(
                "combined_realistic_stress",
                "combined stress",
                "gradual; dependence; changing overlap; heterogeneity; composition",
                "gradual",
                (0.35,),
                0.30,
                dependence_structure="ar1",
                dependence_rho=0.40,
                assignment_structure="changing_overlap",
                overlap_probability=0.80,
                late_overlap_probability=0.40,
                missingness_structure="increasing",
                missing_probability=0.02,
                late_missing_probability=0.20,
                item_difficulty_sd=0.06,
                target_coder_sd=0.06,
                peer_coder_sd=0.06,
                item_composition="changing",
                coder_composition="changing",
                late_peer_error_shift=0.08,
            ),
        ]
    )
    return tuple(rows)


def _profile_design(profile_id: str, scenario: RobustnessScenario) -> SimulationDesignConfig:
    profile = load_profile(profile_id)
    if profile_id == "multipref_overall_peer":
        probabilities = MULTIPREF_DISTRIBUTIONS["overall"]
    elif profile_id == "webcrowd_binary_reference":
        probabilities = (
            WEBCROWD_DISTRIBUTION[0] + WEBCROWD_DISTRIBUTION[1],
            WEBCROWD_DISTRIBUTION[2] + WEBCROWD_DISTRIBUTION[3],
        )
    else:
        probabilities = WEBCROWD_DISTRIBUTION
    late = tuple(reversed(probabilities)) if scenario.item_composition == "changing" else None
    mean_peers = 3 if profile_id == "multipref_overall_peer" else 4
    return SimulationDesignConfig(
        sequence_lengths=(profile.minimum_sequence_length,),
        baseline_error_probability=0.12,
        label_probabilities=tuple(float(value) for value in probabilities),
        assignment=AssignmentSimulationConfig(
            structure=scenario.assignment_structure,
            mean_peer_count=mean_peers,
            peer_pool_size=max(profile.family_size, mean_peers + 1),
            overlap_probability=scenario.overlap_probability,
            late_overlap_probability=scenario.late_overlap_probability,
        ),
        missingness=MissingnessSimulationConfig(
            structure=scenario.missingness_structure,
            probability=scenario.missing_probability,
            late_probability=scenario.late_missing_probability,
        ),
        heterogeneity=HeterogeneitySimulationConfig(
            item_difficulty_sd=scenario.item_difficulty_sd,
            target_coder_sd=scenario.target_coder_sd,
            peer_coder_sd=scenario.peer_coder_sd,
        ),
        dependence=DependenceSimulationConfig(
            structure=scenario.dependence_structure,
            rho=scenario.dependence_rho,
            block_length=8,
        ),
        composition=CompositionSimulationConfig(
            item_composition=scenario.item_composition,
            coder_composition=scenario.coder_composition,
            late_label_probabilities=late,
            late_peer_error_shift=scenario.late_peer_error_shift,
        ),
        reference=(
            ReferenceSimulationConfig(
                baseline_error_probability=0.05,
                heterogeneity_sd=scenario.item_difficulty_sd / 2,
            )
            if profile.evidence_channel in {"reference", "binary_reference"}
            else None
        ),
    )


def _scenario_config(
    profile_id: str, scenario: RobustnessScenario
) -> CalibrationScenarioConfig:
    profile = load_profile(profile_id)
    return CalibrationScenarioConfig(
        scenario_id=scenario.scenario_id,
        sequence_length=profile.minimum_sequence_length,
        change_shape=scenario.change_shape,
        change_locations=scenario.change_locations,
        effect_size=scenario.effect_size,
    )


def _task(payload: tuple[str, RobustnessScenario, int, int]) -> list[dict[str, object]]:
    profile_id, scenario, replicate, namespace = payload
    profile = load_profile(profile_id)
    scenario_config = _scenario_config(profile_id, scenario)
    family_size = profile.family_size if scenario.no_change else 1
    seed = deterministic_seed(namespace, profile_id, scenario.scenario_id, replicate)
    family = simulate_family(
        design=_profile_design(profile_id, scenario),
        scenario=scenario_config,
        evidence_channel=profile.evidence_channel,
        label_type=profile.label_type,
        family_size=family_size,
        seed=seed,
    )
    records = []
    for member, generated in enumerate(family):
        records.append(
            {
                "profile_id": profile_id,
                **asdict(scenario),
                "replicate": replicate,
                "family_member": member,
                "seed": deterministic_seed(seed, "member", member),
                **evaluate_generated_sequence(
                    generated,
                    scenario=scenario_config,
                    penalty=profile.penalty_multiplier,
                    practical_effect_threshold=profile.practical_effect_threshold,
                    minimum_sequence_length=profile.minimum_sequence_length,
                    support_threshold=profile.support_threshold,
                    support_replicates=profile.inner_replicates,
                    support_seed=deterministic_seed(
                        namespace, "support", profile_id, scenario.scenario_id, replicate, member
                    ),
                    qualify_support=True,
                ),
            }
        )
    return records


def _summarize(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["profile_id", "scenario_id"]
    summary = (
        frame.groupby(keys, sort=True)
        .agg(
            sequence_evaluations=("family_member", "size"),
            replications=("replicate", "nunique"),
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
    metadata_columns = [
        "departure_group",
        "departure_types",
        "change_shape",
        "change_locations",
        "effect_size",
        "dependence_structure",
        "dependence_rho",
        "assignment_structure",
        "missingness_structure",
        "item_difficulty_sd",
        "target_coder_sd",
        "peer_coder_sd",
        "item_composition",
        "coder_composition",
    ]
    metadata = frame[keys + metadata_columns].drop_duplicates(keys)
    summary = summary.merge(metadata, on=keys, validate="one_to_one")
    summary["family_monte_carlo_false_alert_rate"] = np.nan
    summary["family_one_sided_cp_upper_95"] = np.nan
    for index, row in summary.loc[summary["change_shape"] == "stable"].iterrows():
        subset = frame.loc[
            (frame["profile_id"] == row["profile_id"])
            & (frame["scenario_id"] == row["scenario_id"])
        ]
        events = subset.groupby("replicate")["support_qualified_alert"].any()
        alerts = int(events.sum())
        summary.at[index, "family_monte_carlo_false_alert_rate"] = alerts / len(events)
        summary.at[index, "family_one_sided_cp_upper_95"] = one_sided_upper(
            alerts, len(events)
        )
    return summary


def _figure(summary: pd.DataFrame, output: Path) -> None:
    grouped = (
        summary.groupby(["departure_group", "profile_id"], sort=False)[
            "support_qualified_alert_or_recall_rate"
        ]
        .mean()
        .unstack("profile_id")
    )
    columns = [
        "multipref_overall_peer",
        "webcrowd_peer_n500",
        "webcrowd_binary_reference",
    ]
    grouped = grouped.reindex(columns=columns)
    labels = ["MultiPref peer", "Web peer", "Web reference"]
    figure, axis = plt.subplots(figsize=(7.2, 5.4))
    image = axis.imshow(grouped.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(columns)), labels=labels, rotation=20, ha="right")
    axis.set_yticks(range(len(grouped.index)), labels=list(grouped.index))
    for row in range(len(grouped.index)):
        for column in range(len(columns)):
            value = float(cast(Any, grouped.iloc[row, column]))
            color = "white" if value < 0.45 else "black"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=color)
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Support-qualified alert / recall rate")
    axis.set_xlabel("Frozen built-in profile")
    axis.set_ylabel("Prespecified departure group")
    figure.tight_layout()
    figure.savefig(output / "robustness_matrix.svg")
    figure.savefig(output / "robustness_matrix.pdf")
    plt.close(figure)


def run_robustness_benchmark(config_path: Path) -> Path:
    """Run the fixed matrix with an independent namespace and hash every result."""
    root = Path(__file__).resolve().parents[3]
    config: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("robustness configuration must be a mapping")
    output = root / str(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    namespace = int(config["seed_namespace"])
    replications = int(config["replications_per_scenario"])
    scenarios = robustness_scenarios()
    profile_ids = tuple(str(value) for value in config["profile_ids"])
    scenario_frame = pd.DataFrame.from_records([asdict(row) for row in scenarios])
    scenario_path = output / "scenarios.csv"
    scenario_frame.to_csv(scenario_path, index=False, lineterminator="\n")
    payloads = [
        (profile_id, scenario, replicate, namespace)
        for profile_id in profile_ids
        for scenario in scenarios
        for replicate in range(replications)
    ]
    workers = int(config.get("workers", 1))
    if workers == 1:
        nested = [_task(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            nested = list(executor.map(_task, payloads, chunksize=1))
    records = [record for group in nested for record in group]
    replicate_frame = pd.DataFrame.from_records(records).sort_values(
        ["profile_id", "scenario_id", "replicate", "family_member"]
    )
    summary = _summarize(replicate_frame)
    replicate_path = output / "replicate_results.parquet"
    summary_path = output / "summary.csv"
    replicate_frame.to_parquet(replicate_path, index=False)
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    _figure(summary, output)
    copied_config = output / "config.yml"
    copied_config.write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    artifact_paths = [
        copied_config,
        scenario_path,
        replicate_path,
        summary_path,
        output / "robustness_matrix.svg",
        output / "robustness_matrix.pdf",
    ]
    manifest = {
        "schema_version": "coderdrift-robustness-1",
        "seed_namespace": namespace,
        "development_or_locked_calibration_seeds_used": False,
        "profile_parameters_retuned": False,
        "matrix_selection": "prespecified fractional stress matrix",
        "replications_per_scenario": replications,
        "profile_ids": profile_ids,
        "scenario_count": len(scenarios),
        "metric_definitions": {
            "multiple_change_location": "distance to the nearest injected change",
            "gradual_location": "not reported because there is no exact breakpoint",
            "family_false_alert": "at least one support-qualified alert in a no-change family",
            "cp_bound": (
                "exact one-sided 95% Clopper-Pearson bound for independent Monte Carlo "
                "family events under the scenario generator"
            ),
        },
        "artifact_hashes": {
            str(path.relative_to(root)): sha256_file(path) for path in artifact_paths
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
