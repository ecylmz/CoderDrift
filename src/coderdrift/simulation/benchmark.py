"""Run the deterministic expanded stress benchmark and preserve replicate records."""

from __future__ import annotations

import hashlib
import json
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

from coderdrift.calibration.profile import load_profile
from coderdrift.phase0b.simulation import ChangeShape, TransportSpec, simulate_sequence
from coderdrift.provenance.manifest import sha256_file
from coderdrift.simulation.baselines import (
    fixed_batch_decline,
    global_agreement_only,
    rolling_fixed_threshold,
    uncalibrated_pelt,
    ura_style_static_coder_to_team,
)
from coderdrift.simulation.design import BenchmarkCell, benchmark_cells
from coderdrift.temporal.pelt import detect


def _seed(base: int, cell_index: int, replicate: int) -> int:
    payload = f"{base}:{cell_index}:{replicate}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _evaluate(payload: tuple[int, BenchmarkCell, int, int]) -> dict[str, object]:
    cell_index, cell, replicate, seed_base = payload
    profile = load_profile(cell.channel_role)
    panel = simulate_sequence(
        TransportSpec(
            dataset_design=cast(Any, cell.dataset_design),
            n=cell.n,
            seed=_seed(seed_base, cell_index, replicate),
            change_shape=cast(ChangeShape, cell.change_shape),
            change_fraction=cell.location,
            delta_error=cell.effect,
            label_distribution=cell.label_distribution,
            missing_rate=cell.missing_rate,
            serial_rho=cell.serial_rho,
            tie_rate=cell.tie_rate,
            tie_rule=cast(Any, cell.tie_rule),
            tie_resolution_seed=_seed(seed_base + 1, cell_index, replicate),
        )
    )
    values = panel.peer if cell.channel == "peer" else panel.reference
    result = detect(
        values,
        penalty_multiplier=profile.penalty_multiplier,
        practical_effect_threshold=profile.practical_effect_threshold,
    )
    location_error = (
        abs(result.location - panel.change_index) / cell.n
        if result.location is not None and cell.change_shape == "abrupt"
        else None
    )
    observed_delta = float(
        values[panel.change_index :].mean() - values[: panel.change_index].mean()
    )
    return {
        "cell_id": cell.cell_id,
        "channel_role": cell.channel_role,
        "replicate": replicate,
        "seed": _seed(seed_base, cell_index, replicate),
        "raw_calibrated_pelt": result.alert,
        "location": result.location,
        "location_error": location_error,
        "detection_delay": result.location - panel.change_index
        if result.location is not None
        else None,
        "observed_metric_delta": observed_delta,
        "pre_metric_mean": float(values[: panel.change_index].mean()),
        "post_metric_mean": float(values[panel.change_index :].mean()),
        "global_agreement_only": global_agreement_only(values),
        "fixed_batch_decline": fixed_batch_decline(values),
        "rolling_fixed_threshold": rolling_fixed_threshold(values),
        "uncalibrated_pelt": uncalibrated_pelt(values),
        "ura_style_static": ura_style_static_coder_to_team(values),
        "peer_count_mean": float(panel.peer_counts.mean()),
        "unique_peer_identities": panel.unique_peer_identities,
        "peer_identity_switches": panel.peer_identity_switches,
    }


def _aggregate(replicates: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        replicates.groupby("cell_id", sort=True)
        .agg(
            replicates=("replicate", "size"),
            raw_alert_probability=("raw_calibrated_pelt", "mean"),
            median_normalized_location_error=("location_error", "median"),
            median_detection_delay=("detection_delay", "median"),
            mean_observed_metric_delta=("observed_metric_delta", "mean"),
            p10_observed_metric_delta=(
                "observed_metric_delta",
                lambda values: values.quantile(0.10),
            ),
            p90_observed_metric_delta=(
                "observed_metric_delta",
                lambda values: values.quantile(0.90),
            ),
            pre_metric_mean=("pre_metric_mean", "mean"),
            post_metric_mean=("post_metric_mean", "mean"),
            mean_peer_count=("peer_count_mean", "mean"),
            median_unique_peers=("unique_peer_identities", "median"),
            median_peer_switches=("peer_identity_switches", "median"),
        )
        .reset_index()
    )
    return cells.merge(metrics, on="cell_id", validate="one_to_one")


def _baseline_table(replicates: pd.DataFrame) -> pd.DataFrame:
    methods = [
        "global_agreement_only",
        "fixed_batch_decline",
        "rolling_fixed_threshold",
        "uncalibrated_pelt",
        "ura_style_static",
        "raw_calibrated_pelt",
    ]
    records = []
    for cell_id, group in replicates.groupby("cell_id", sort=True):
        for method in methods:
            records.append(
                {
                    "cell_id": cell_id,
                    "method": method,
                    "alert_probability": float(group[method].mean()),
                    "temporal_localization": method
                    not in {"global_agreement_only", "ura_style_static"},
                    "support_qualification": False,
                }
            )
    return pd.DataFrame.from_records(records)


def _copy_locked_validation(root: Path) -> pd.DataFrame:
    phase0c = pd.read_csv(root / "artifacts/phase0c/final_transport_confirmation.csv")
    phase0c = phase0c.loc[
        phase0c["cell_id"].isin(
            [
                "webcrowd25k_peer_n500_latent_0.30",
                "webcrowd25k_peer_n500_latent_0.45",
                "webcrowd25k_binary_reference_n250_latent_0.30",
                "webcrowd25k_binary_reference_n250_latent_0.45",
            ]
        )
    ].copy()
    phase0b = pd.read_csv(root / "artifacts/phase0b/transport_performance.csv")
    multi = phase0b.loc[
        (phase0b["dataset"] == "multipref")
        & (phase0b["channel"] == "peer")
        & (phase0b["dataset_design"] == "multipref")
        & (phase0b["label_distribution"] == "multipref_overall")
        & (phase0b["n"] == 250)
        & (phase0b["change_shape"] == "abrupt")
        & (phase0b["change_fraction"] == 0.50)
        & (phase0b["delta_error"].isin([0.30, 0.45]))
    ].copy()
    multi["cell_id"] = multi["delta_error"].map(
        lambda effect: f"multipref_peer_n250_latent_{effect:.2f}"
    )
    multi["median_observed_metric_delta"] = multi["median_estimated_metric_effect"]
    multi["mean_observed_metric_delta"] = float("nan")
    columns = [
        "cell_id",
        "n",
        "raw_pelt_recall",
        "final_policy_recall",
        "median_normalized_location_error",
        "median_observed_metric_delta",
        "mean_observed_metric_delta",
    ]
    return pd.concat([phase0c[columns], multi[columns]], ignore_index=True, sort=False)


def run_benchmark(config_path: Path) -> Path:
    root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("benchmark configuration must be a mapping")
    output = root / Path(str(config["output_dir"]))
    output.mkdir(parents=True, exist_ok=True)
    cells_tuple = benchmark_cells()
    cells = pd.DataFrame.from_records([cell.as_record() for cell in cells_tuple])
    cells.to_csv(output / "scenarios.csv", index=False, lineterminator="\n")
    replicates = int(config.get("stress_replicates", 100))
    workers = int(config.get("workers", 1))
    seed_base = int(config["seed_base"])
    payloads = [
        (cell_index, cell, replicate, seed_base)
        for cell_index, cell in enumerate(cells_tuple)
        for replicate in range(replicates)
    ]
    tracemalloc.start()
    started = time.perf_counter()
    if workers == 1:
        records = [_evaluate(payload) for payload in payloads]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            records = list(executor.map(_evaluate, payloads, chunksize=10))
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    replicate_frame = pd.DataFrame.from_records(records).sort_values(["cell_id", "replicate"])
    replicate_frame.to_parquet(output / "replicate_results.parquet", index=False)
    results = _aggregate(replicate_frame, cells)
    results.to_csv(output / "benchmark_results.csv", index=False, lineterminator="\n")
    _baseline_table(replicate_frame).to_csv(
        output / "baseline_results.csv", index=False, lineterminator="\n"
    )
    _copy_locked_validation(root).to_csv(
        output / "locked_profile_validation.csv", index=False, lineterminator="\n"
    )
    resource = {
        "stress_cells": len(cells),
        "replicates_per_cell": replicates,
        "sequence_evaluations": len(replicate_frame),
        "wall_seconds": elapsed,
        "evaluations_per_second": len(replicate_frame) / elapsed,
        "coordinator_peak_memory_mb": peak / 1024**2,
        "workers": workers,
        "measurement_note": (
            "engineering measurement; timing is not a deterministic scientific result"
        ),
    }
    (output / "resource_measurement.json").write_text(
        json.dumps(resource, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    deterministic_files = [
        output / "scenarios.csv",
        output / "replicate_results.parquet",
        output / "benchmark_results.csv",
        output / "baseline_results.csv",
        output / "locked_profile_validation.csv",
    ]
    manifest = {
        "schema_version": "coderdrift-benchmark-1",
        "design": "192-cell three-channel randomized stress benchmark",
        "seed_base": seed_base,
        "stress_replicates": replicates,
        "real_temporal_outcomes_inspected": False,
        "post_hoc_retuning": False,
        "deterministic_hashes": {
            str(path.relative_to(root)): sha256_file(path) for path in deterministic_files
        },
        "frozen_validation_sources": [
            "artifacts/phase0b/transport_performance.csv",
            "artifacts/phase0c/final_transport_confirmation.csv",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
