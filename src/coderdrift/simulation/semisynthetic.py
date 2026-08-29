"""Structure-preserving semi-synthetic validation on a local MultiPref graph."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from coderdrift.calibration.development import evaluate_generated_sequence
from coderdrift.calibration.locking import one_sided_upper
from coderdrift.calibration.profile import load_profile
from coderdrift.config import CalibrationScenarioConfig
from coderdrift.io.multipref import PREFERENCE_ORDER
from coderdrift.provenance.manifest import sha256_file
from coderdrift.simulation.generator import GeneratedSequence, deterministic_seed


@dataclass(frozen=True)
class GraphStructure:
    item_codes: np.ndarray
    coder_codes: np.ndarray
    sequence: np.ndarray
    category_codes: np.ndarray
    item_categories: np.ndarray
    category_probabilities: np.ndarray
    coder_row_indices: tuple[np.ndarray, ...]
    eligible_coders: tuple[int, ...]
    aliases: dict[int, str]
    unique_peer_counts: dict[int, int]
    item_depths: np.ndarray
    graph_sha256: str


def _graph_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    ordered = frame.sort_values(["item_id", "coder_id", "sequence"], kind="mergesort")
    for row in ordered[["item_id", "coder_id", "sequence"]].itertuples(index=False):
        digest.update(f"{row.item_id}\t{row.coder_id}\t{row.sequence}\n".encode())
    return digest.hexdigest()


def _load_structure(source: Path, minimum_length: int, dimension: str) -> GraphStructure:
    frame = pd.read_parquet(source)
    frame = frame.loc[frame["dimension"] == dimension].copy()
    if frame.empty:
        raise ValueError(f"semi-synthetic source has no {dimension!r} rows")
    frame = frame.sort_values(["coder_id", "sequence"], kind="mergesort").reset_index(drop=True)
    item_values = sorted(frame["item_id"].astype(str).unique())
    coder_values = sorted(frame["coder_id"].astype(str).unique())
    category_values = sorted(frame["item_category"].astype(str).unique())
    item_lookup = {value: index for index, value in enumerate(item_values)}
    coder_lookup = {value: index for index, value in enumerate(coder_values)}
    category_lookup = {value: index for index, value in enumerate(category_values)}
    item_codes = frame["item_id"].astype(str).map(item_lookup).to_numpy(dtype=int)
    coder_codes = frame["coder_id"].astype(str).map(coder_lookup).to_numpy(dtype=int)
    category_codes = frame["item_category"].astype(str).map(category_lookup).to_numpy(dtype=int)
    sequence = frame["sequence"].to_numpy(dtype=int)
    label_lookup = {label: index for index, label in enumerate(PREFERENCE_ORDER)}
    label_codes = frame["label"].map(label_lookup).to_numpy(dtype=int)
    category_counts = np.zeros((len(category_values), len(PREFERENCE_ORDER)), dtype=float)
    np.add.at(category_counts, (category_codes, label_codes), 1)
    category_probabilities = category_counts / category_counts.sum(axis=1, keepdims=True)
    first_rows = frame.drop_duplicates("item_id", keep="first")
    item_categories = (
        first_rows.set_index(first_rows["item_id"].astype(str))["item_category"]
        .astype(str)
        .map(category_lookup)
        .reindex(item_values)
        .to_numpy(dtype=int)
    )
    coder_row_indices = tuple(
        np.flatnonzero(coder_codes == coder).astype(int) for coder in range(len(coder_values))
    )
    eligible = tuple(
        coder for coder, indices in enumerate(coder_row_indices) if len(indices) >= minimum_length
    )
    aliases = {coder: f"S{index + 1:03d}" for index, coder in enumerate(eligible)}
    unique_peer_counts: dict[int, int] = {}
    item_to_coders: dict[int, set[int]] = {}
    for item, coder in zip(item_codes, coder_codes, strict=True):
        item_to_coders.setdefault(int(item), set()).add(int(coder))
    for coder in eligible:
        peers: set[int] = set()
        for row_index in coder_row_indices[coder]:
            peers.update(item_to_coders[int(item_codes[row_index])] - {coder})
        unique_peer_counts[coder] = len(peers)
    item_depths = np.bincount(item_codes, minlength=len(item_values))
    return GraphStructure(
        item_codes=item_codes,
        coder_codes=coder_codes,
        sequence=sequence,
        category_codes=category_codes,
        item_categories=item_categories,
        category_probabilities=category_probabilities,
        coder_row_indices=coder_row_indices,
        eligible_coders=eligible,
        aliases=aliases,
        unique_peer_counts=unique_peer_counts,
        item_depths=item_depths,
        graph_sha256=_graph_digest(frame),
    )


def _effect_profile(shape: str, locations: tuple[float, ...], effect: float, n: int) -> np.ndarray:
    values = np.zeros(n)
    indices = [round(location * n) for location in locations]
    if shape == "abrupt":
        values[indices[0] :] = effect
    elif shape == "gradual":
        start = indices[0]
        end = min(n, start + max(2, round(0.35 * n)))
        values[start:end] = np.linspace(0, effect, end - start)
        values[end:] = effect
    elif shape == "multiple":
        values[indices[0] : indices[1]] = effect
    return values


def _draw_labels(
    truth: np.ndarray,
    error_probability: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    errors = rng.random(len(truth)) < error_probability
    direction = rng.choice(np.asarray([-1, 1], dtype=int), size=len(truth))
    direction = np.where(truth == 0, 1, direction)
    direction = np.where(truth == len(PREFERENCE_ORDER) - 1, -1, direction)
    return np.where(errors, truth + direction, truth).astype(int)


def _simulate_panel(
    structure: GraphStructure,
    *,
    baseline: float,
    item_sd: float,
    coder_sd: float,
    target_coder: int | None,
    scenario: CalibrationScenarioConfig,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    item_truth = np.empty(len(structure.item_categories), dtype=int)
    for category in range(len(structure.category_probabilities)):
        indices = np.flatnonzero(structure.item_categories == category)
        item_truth[indices] = rng.choice(
            len(PREFERENCE_ORDER),
            size=len(indices),
            p=structure.category_probabilities[category],
        )
    item_effect = rng.normal(0, item_sd, size=len(item_truth))
    coder_effect = rng.normal(0, coder_sd, size=len(structure.coder_row_indices))
    error = np.clip(
        baseline
        + item_effect[structure.item_codes]
        + coder_effect[structure.coder_codes],
        0.001,
        0.95,
    )
    if target_coder is not None:
        target_rows = structure.coder_row_indices[target_coder]
        error[target_rows] = np.clip(
            error[target_rows]
            + _effect_profile(
                scenario.change_shape,
                scenario.change_locations,
                scenario.effect_size,
                len(target_rows),
            ),
            0.001,
            0.95,
        )
    truth_by_row = item_truth[structure.item_codes]
    labels = _draw_labels(truth_by_row, error, rng)
    counts = np.zeros((len(item_truth), len(PREFERENCE_ORDER)), dtype=int)
    np.add.at(counts, (structure.item_codes, labels), 1)
    distances = np.abs(
        np.arange(len(PREFERENCE_ORDER))[:, np.newaxis]
        - np.arange(len(PREFERENCE_ORDER))[np.newaxis, :]
    )
    total_distance = np.sum(counts[structure.item_codes] * distances[labels], axis=1)
    peers = structure.item_depths[structure.item_codes] - 1
    peer_discordance = total_distance / (peers * (len(PREFERENCE_ORDER) - 1))
    return np.asarray(peer_discordance, dtype=float), coder_effect


def _generated_sequence(
    structure: GraphStructure,
    values: np.ndarray,
    coder: int,
    scenario: CalibrationScenarioConfig,
    coder_effect: float,
) -> GeneratedSequence:
    row_indices = structure.coder_row_indices[coder]
    sequence = values[row_indices]
    locations = tuple(round(location * len(sequence)) for location in scenario.change_locations)
    quarter = max(1, len(sequence) // 4)
    return GeneratedSequence(
        values=sequence,
        requested_length=len(sequence),
        observed_length=len(sequence),
        true_change_locations=locations,
        change_shape=scenario.change_shape,
        latent_effect_size=scenario.effect_size,
        observed_metric_change=float(sequence[-quarter:].mean() - sequence[:quarter].mean()),
        availability_rate=1.0,
        mean_peer_count=float(
            np.mean(structure.item_depths[structure.item_codes[row_indices]] - 1)
        ),
        unique_peer_identities=structure.unique_peer_counts[coder],
        item_difficulty_sd=0.04,
        target_coder_effect=coder_effect,
        dependence_structure="conditional independent given observed graph",
        dependence_rho=0.0,
        assignment_structure="observed MultiPref assignment graph",
        missingness_structure="observed MultiPref availability",
        item_composition="observed category/source sequence",
        coder_composition="observed coder assignment sequence",
    )


def _scenario_from_payload(
    payload: dict[str, Any], *, n: int, effect: float
) -> CalibrationScenarioConfig:
    shape = str(payload["change_shape"])
    return CalibrationScenarioConfig(
        scenario_id=str(payload["scenario_id"]),
        sequence_length=n,
        change_shape=cast(Any, shape),
        change_locations=tuple(float(value) for value in payload["change_locations"]),
        effect_size=0.0 if shape == "stable" else effect,
    )


def _summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scenario_id, group in results.groupby("scenario_id", sort=False):
        injected = group.loc[group["injected_sequence"]]
        no_change = not bool(group["ground_truth_change"].any())
        record: dict[str, object] = {
            "scenario_id": scenario_id,
            "change_shape": group["change_shape"].iloc[0],
            "change_locations": group["declared_change_locations"].iloc[0],
            "effect_size": float(group["effect_size"].iloc[0]),
            "replications": int(group["replicate"].nunique()),
            "eligible_sequences": int(group["eligible_sequences"].iloc[0]),
            "injected_sequences": len(injected),
            "sequence_evaluations": len(group),
            "raw_recall": float(injected["raw_alert"].mean()) if len(injected) else np.nan,
            "support_qualified_recall": (
                float(injected["support_qualified_alert"].mean()) if len(injected) else np.nan
            ),
            "median_normalized_location_error": (
                float(injected["nearest_true_change_normalized_error"].median())
                if len(injected)
                and group["change_shape"].iloc[0] != "gradual"
                else np.nan
            ),
            "q25_normalized_location_error": (
                float(injected["nearest_true_change_normalized_error"].quantile(0.25))
                if len(injected)
                and group["change_shape"].iloc[0] != "gradual"
                else np.nan
            ),
            "q75_normalized_location_error": (
                float(injected["nearest_true_change_normalized_error"].quantile(0.75))
                if len(injected)
                and group["change_shape"].iloc[0] != "gradual"
                else np.nan
            ),
            "failure_or_no_detection_count": (
                int(injected["failure_or_no_detection"].sum()) if len(injected) else 0
            ),
            "sequence_false_alert_rate": (
                float(group["support_qualified_alert"].mean()) if no_change else np.nan
            ),
            "family_monte_carlo_false_alert_rate": np.nan,
            "family_one_sided_cp_upper_95": np.nan,
        }
        if no_change:
            events = group.groupby("replicate")["support_qualified_alert"].any()
            alerts = int(events.sum())
            record["family_monte_carlo_false_alert_rate"] = alerts / len(events)
            record["family_one_sided_cp_upper_95"] = one_sided_upper(alerts, len(events))
        rows.append(record)
    return pd.DataFrame.from_records(rows)


def _figure(summary: pd.DataFrame, output: Path) -> None:
    changed = summary.loc[summary["change_shape"] != "stable"].copy()
    labels = changed["scenario_id"].str.replace("_", " ").tolist()
    values = changed["support_qualified_recall"].to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    bars = axis.bar(np.arange(len(values)), values, color="#0072B2", edgecolor="black", width=0.72)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Support-qualified recall")
    axis.set_xlabel("Known injection on the observed MultiPref assignment graph")
    axis.set_xticks(np.arange(len(labels)), labels=labels, rotation=25, ha="right")
    for bar, value in zip(bars, values, strict=True):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.2f}", ha="center")
    axis.grid(axis="y", color="#d0d0d0", linewidth=0.6)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(output / "semisynthetic_recall.svg")
    figure.savefig(output / "semisynthetic_recall.pdf")
    plt.close(figure)


def run_semisynthetic_validation(config_path: Path) -> Path:
    """Generate known changes on the real graph without exporting third-party records."""
    root = Path(__file__).resolve().parents[3]
    config: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("semi-synthetic configuration must be a mapping")
    source = root / str(config["source"])
    output = root / str(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    profile = load_profile(str(config["profile_id"]))
    structure = _load_structure(source, profile.minimum_sequence_length, str(config["dimension"]))
    namespace = int(config["seed_namespace"])
    replications = int(config["replications_per_scenario"])
    baseline = float(config["baseline_error_probability"])
    effect = float(config["injection_effect_size"])
    item_sd = float(config["item_difficulty_sd"])
    coder_sd = float(config["coder_effect_sd"])
    records: list[dict[str, object]] = []
    minimum_n = min(len(structure.coder_row_indices[coder]) for coder in structure.eligible_coders)
    for scenario_index, scenario_payload in enumerate(config["scenarios"]):
        scenario = _scenario_from_payload(scenario_payload, n=minimum_n, effect=effect)
        stable = scenario.change_shape == "stable"
        for replicate in range(replications):
            target = (
                None
                if stable
                else structure.eligible_coders[replicate % len(structure.eligible_coders)]
            )
            seed = deterministic_seed(namespace, scenario_index, replicate)
            values, coder_effects = _simulate_panel(
                structure,
                baseline=baseline,
                item_sd=item_sd,
                coder_sd=coder_sd,
                target_coder=target,
                scenario=scenario,
                seed=seed,
            )
            evaluated_coders = structure.eligible_coders if stable else (cast(int, target),)
            for coder in evaluated_coders:
                generated = _generated_sequence(
                    structure, values, coder, scenario, float(coder_effects[coder])
                )
                result = evaluate_generated_sequence(
                    generated,
                    scenario=scenario,
                    penalty=profile.penalty_multiplier,
                    practical_effect_threshold=profile.practical_effect_threshold,
                    minimum_sequence_length=profile.minimum_sequence_length,
                    support_threshold=profile.support_threshold,
                    support_replicates=profile.inner_replicates,
                    support_seed=deterministic_seed(
                        namespace, "support", scenario_index, replicate, coder
                    ),
                    qualify_support=True,
                )
                records.append(
                    {
                        "profile_id": profile.profile_id,
                        "scenario_id": scenario.scenario_id,
                        "change_shape": scenario.change_shape,
                        "declared_change_locations": json.dumps(scenario.change_locations),
                        "effect_size": scenario.effect_size,
                        "replicate": replicate,
                        "sequence_alias": structure.aliases[coder],
                        "eligible_sequences": len(structure.eligible_coders),
                        "injected_sequence": coder == target,
                        "ground_truth_change": not stable and coder == target,
                        "channel": profile.evidence_channel,
                        "seed": deterministic_seed(seed, "sequence", coder),
                        **result,
                    }
                )
    result_frame = pd.DataFrame.from_records(records).sort_values(
        ["scenario_id", "replicate", "sequence_alias"]
    )
    summary = _summarize(result_frame)
    result_path = output / "sequence_results.parquet"
    summary_path = output / "summary.csv"
    result_frame.to_parquet(result_path, index=False)
    summary.to_csv(summary_path, index=False, lineterminator="\n")
    design_summary = {
        "source_sha256": sha256_file(source),
        "assignment_graph_sha256": structure.graph_sha256,
        "rows_used": len(structure.item_codes),
        "items": len(structure.item_categories),
        "coders": len(structure.coder_row_indices),
        "eligible_sequences": len(structure.eligible_coders),
        "minimum_eligible_workload": min(
            len(structure.coder_row_indices[coder]) for coder in structure.eligible_coders
        ),
        "maximum_eligible_workload": max(
            len(structure.coder_row_indices[coder]) for coder in structure.eligible_coders
        ),
        "item_depth_distribution": {
            str(depth): int(np.sum(structure.item_depths == depth))
            for depth in sorted(set(map(int, structure.item_depths)))
        },
        "category_conditional_label_probabilities": structure.category_probabilities.tolist(),
        "preserved": config["preserved_structure"],
        "privacy": "no row-level labels, item IDs, coder IDs, or assignment edges are exported",
    }
    design_path = output / "design_summary.json"
    design_path.write_text(
        json.dumps(design_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _figure(summary, output)
    copied_config = output / "config.yml"
    copied_config.write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    artifact_paths = [
        copied_config,
        design_path,
        result_path,
        summary_path,
        output / "semisynthetic_recall.svg",
        output / "semisynthetic_recall.pdf",
    ]
    manifest = {
        "schema_version": "coderdrift-semisynthetic-1",
        "seed_namespace": namespace,
        "development_or_locked_calibration_seeds_used": False,
        "profile_parameters_retuned": False,
        "raw_third_party_data_committed": False,
        "assignment_graph_source": "local prepared MultiPref structure",
        "injection_ground_truth": "one target sequence per changed replicate",
        "metric_definitions": {
            "multiple_change_location": "distance to the nearest injected change",
            "gradual_location": "not reported because there is no exact breakpoint",
            "family_false_alert": "at least one support-qualified alert in the no-injection family",
        },
        "artifact_hashes": {
            str(path.relative_to(root)): sha256_file(path) for path in artifact_paths
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
