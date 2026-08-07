#!/usr/bin/env python3
"""Run exactly eight final balanced transport cells with conditional stability work."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.phase0.detection import detect_pelt
from coderdrift.phase0b.policy import Channel, apply_primary_policy, load_policy
from coderdrift.phase0c.decision import raw_stability_screen
from coderdrift.phase0c.integrity import verify_phase0c_lock
from coderdrift.phase0c.simulation import (
    BalancedPanel,
    observed_metric_delta,
    simulate_balanced_peer_panel,
    simulate_corrected_binary_reference_panel,
)

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "configs/phase0c/locked_confirmation.json"
POLICY_LOCK = ROOT / "configs/phase0b/locked_primary.json"
OUTPUT_DIR = ROOT / "artifacts/phase0c"


def cells() -> list[dict[str, Any]]:
    return [
        {
            "cell_id": f"webcrowd25k_{channel}_n{n}_latent_{effect:.2f}",
            "channel": channel,
            "n": n,
            "latent_delta_error": effect,
        }
        for channel in ("peer", "binary_reference")
        for n in (250, 500)
        for effect in (0.30, 0.45)
    ]


def simulate(cell: dict[str, Any], seed: int) -> BalancedPanel:
    if cell["channel"] == "peer":
        return simulate_balanced_peer_panel(
            n=int(cell["n"]),
            seed=seed,
            latent_delta_error=float(cell["latent_delta_error"]),
        )
    return simulate_corrected_binary_reference_panel(
        n=int(cell["n"]),
        seed=seed,
        latent_delta_error=float(cell["latent_delta_error"]),
        scenario="target_change",
    )


def raw_chunk(
    payload: tuple[dict[str, Any], dict[str, Any], int, int, int],
) -> list[dict[str, Any]]:
    settings, cell, cell_index, start, stop = payload
    policy = load_policy(POLICY_LOCK)
    policy_channel: Channel = "reference" if cell["channel"] == "binary_reference" else "peer"
    detector = policy.channel_policy("webcrowd25k", policy_channel).detector()
    rows: list[dict[str, Any]] = []
    for replicate in range(start, stop):
        seed = int(settings["outer_seed_base"] + cell_index * 1_000_000 + replicate)
        panel = simulate(cell, seed)
        results = [detect_pelt(values, detector) for values in panel.metrics]
        target = results[0]
        change = panel.change_index
        target_pre = float(panel.target_errors[:change].mean())
        target_post = float(panel.target_errors[change:].mean())
        if panel.reference_errors is None:
            reference_pre = np.nan
            reference_post = np.nan
        else:
            reference_pre = float(panel.reference_errors[:change].mean())
            reference_post = float(panel.reference_errors[change:].mean())
        unchanged_raw = sum(result.alert for result in results[1:])
        rows.append(
            {
                **cell,
                "replicate": replicate,
                "seed": seed,
                "change_index": change,
                "raw_pelt_alert": bool(target.alert),
                "raw_pelt_location": target.location,
                "raw_pelt_effect": target.effect,
                "raw_normalized_location_error": (
                    abs(target.location - change) / int(cell["n"])
                    if target.alert and target.location is not None
                    else np.nan
                ),
                "raw_detection_delay": (
                    target.location - change
                    if target.alert and target.location is not None
                    else np.nan
                ),
                "observed_metric_delta": observed_metric_delta(panel.target_metric, change),
                "metric_mean_pre": float(panel.target_metric[:change].mean()),
                "metric_mean_post": float(panel.target_metric[change:].mean()),
                "realized_target_error_pre": target_pre,
                "realized_target_error_post": target_post,
                "realized_target_error_delta": target_post - target_pre,
                "realized_reference_error_pre": reference_pre,
                "realized_reference_error_post": reference_post,
                "unchanged_coder_raw_alert_count": unchanged_raw,
                "raw_coder_attribution_precision": (
                    int(target.alert) / (int(target.alert) + unchanged_raw)
                    if target.alert or unchanged_raw
                    else np.nan
                ),
                "actual_peer_depth_mean": float(panel.peer_depth.mean()),
                "actual_peer_depth_minimum": int(panel.peer_depth.min()),
                "actual_peer_depth_maximum": int(panel.peer_depth.max()),
                "assignment_complete_panel": panel.assignment_complete,
                "unique_peer_identities": 4,
                "peer_identity_switches": 0,
            }
        )
    return rows


def stability_chunk(
    payload: tuple[dict[str, Any], dict[str, Any], int, int, int],
) -> list[dict[str, Any]]:
    settings, cell, cell_index, start, stop = payload
    policy = load_policy(POLICY_LOCK)
    policy_channel: Channel = "reference" if cell["channel"] == "binary_reference" else "peer"
    rows: list[dict[str, Any]] = []
    for replicate in range(start, stop):
        seed = int(settings["outer_seed_base"] + cell_index * 1_000_000 + replicate)
        panel = simulate(cell, seed)
        coder_results = []
        for coder, values in enumerate(panel.metrics):
            result = apply_primary_policy(
                values,
                policy,
                dataset="webcrowd25k",
                channel=policy_channel,
                support_seed=int(
                    settings["inner_seed_base"] + cell_index * 10_000_000 + replicate * 10 + coder
                ),
                stability_replicates=int(settings["stability_inner_replicates"]),
            )
            coder_results.append(result)
        target = coder_results[0]
        unchanged_final = sum(result.final_alert for result in coder_results[1:])
        rows.append(
            {
                "cell_id": cell["cell_id"],
                "replicate": replicate,
                "full_stability_qualified_primary_alert": target.final_alert,
                "stability_support_probability": target.support_probability,
                "stability_lower": target.stability_lower,
                "stability_upper": target.stability_upper,
                "unchanged_coder_final_alert_count": unchanged_final,
                "final_coder_attribution_precision": (
                    int(target.final_alert) / (int(target.final_alert) + unchanged_final)
                    if target.final_alert or unchanged_final
                    else np.nan
                ),
            }
        )
    return rows


def summarize(
    raw: pd.DataFrame,
    stability: pd.DataFrame,
    screening: dict[str, tuple[bool, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    transport_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []
    for cell in cells():
        cell_id = str(cell["cell_id"])
        data = raw[raw["cell_id"] == cell_id].sort_values("replicate")
        selected, status = screening[cell_id]
        support = stability[stability["cell_id"] == cell_id] if selected else pd.DataFrame()
        if selected:
            merged = data.merge(support, on=["cell_id", "replicate"], how="left")
            final_alerted = merged[merged["full_stability_qualified_primary_alert"]]
            final_recall = float(merged["full_stability_qualified_primary_alert"].mean())
            unchanged_final = int(merged["unchanged_coder_final_alert_count"].sum())
            final_total = int(final_alerted.shape[0]) + unchanged_final
            precision = int(final_alerted.shape[0]) / final_total if final_total else np.nan
            final_location = final_alerted["raw_normalized_location_error"]
            final_delay = final_alerted["raw_detection_delay"]
            supports = merged.loc[merged["raw_pelt_alert"], "stability_support_probability"]
            exact_viable = (
                final_recall >= 0.80
                and (float(final_location.median()) if len(final_location) else np.inf) <= 0.10
                and unchanged_final / (4 * len(merged)) <= 0.05
            )
            decision = "PASS" if exact_viable else "FAIL_AFTER_STABILITY"
        else:
            merged = data
            final_alerted = pd.DataFrame()
            final_recall = np.nan
            unchanged_final = 0
            precision = np.nan
            final_location = pd.Series(dtype=float)
            final_delay = pd.Series(dtype=float)
            supports = pd.Series(dtype=float)
            exact_viable = False
            decision = status
        observed = data["observed_metric_delta"].astype(float)
        transport_rows.append(
            {
                **cell,
                "outer_simulated_panels": len(data),
                "raw_pelt_alert_count": int(data["raw_pelt_alert"].sum()),
                "raw_pelt_recall": float(data["raw_pelt_alert"].mean()),
                "full_stability_qualified_primary_alert_count": (
                    int(final_alerted.shape[0]) if selected else None
                ),
                "final_policy_recall": final_recall,
                "precision": precision,
                "median_detection_delay": (
                    float(final_delay.median()) if len(final_delay) else np.nan
                ),
                "median_normalized_location_error": (
                    float(final_location.median()) if len(final_location) else np.nan
                ),
                "median_observed_metric_delta": float(observed.median()),
                "mean_observed_metric_delta": float(observed.mean()),
                "p10_observed_metric_delta": float(observed.quantile(0.10)),
                "p90_observed_metric_delta": float(observed.quantile(0.90)),
                "mean_stability_support_probability_among_raw_alerts": (
                    float(supports.mean()) if len(supports) else np.nan
                ),
                "coder_attribution_precision": precision,
                "unchanged_coder_raw_alert_count": int(
                    data["unchanged_coder_raw_alert_count"].sum()
                ),
                "unchanged_coder_raw_false_alert_probability": float(
                    data["unchanged_coder_raw_alert_count"].sum() / (4 * len(data))
                ),
                "unchanged_coder_final_alert_count": unchanged_final if selected else None,
                "unchanged_coder_final_false_alert_probability": (
                    unchanged_final / (4 * len(data)) if selected else np.nan
                ),
                "actual_peer_depth_mean": float(data["actual_peer_depth_mean"].mean()),
                "actual_peer_depth_minimum": int(data["actual_peer_depth_minimum"].min()),
                "actual_peer_depth_maximum": int(data["actual_peer_depth_maximum"].max()),
                "assignment_mode": "balanced_complete_panel_five_coders",
                "median_unique_peer_identities": 4,
                "median_peer_identity_switches": 0,
                "stability_execution_status": status,
                "stability_viable": exact_viable,
                "cell_gate_result": decision,
            }
        )
        effect_rows.append(
            {
                **cell,
                "outer_simulated_panels": len(data),
                "target_error_probability_pre": 0.10,
                "target_error_probability_post": 0.10 + float(cell["latent_delta_error"]),
                "mean_realized_target_error_pre": float(data["realized_target_error_pre"].mean()),
                "mean_realized_target_error_post": float(data["realized_target_error_post"].mean()),
                "mean_realized_target_error_delta": float(
                    data["realized_target_error_delta"].mean()
                ),
                "pre_change_metric_mean": np.nan,
                "post_change_metric_mean": np.nan,
                "median_observed_metric_delta": float(observed.median()),
                "mean_observed_metric_delta": float(observed.mean()),
                "p10_observed_metric_delta": float(observed.quantile(0.10)),
                "p90_observed_metric_delta": float(observed.quantile(0.90)),
                "latent_observed_correlation_within_channel_length": np.nan,
                "effect_comparison_scope": ("same_latent_change_not_same_detector_scale_change"),
            }
        )
        if selected:
            raw_count = int(data["raw_pelt_alert"].sum())
            qualified = int(final_alerted.shape[0])
            widths = (final_alerted["stability_upper"] - final_alerted["stability_lower"]) / int(
                cell["n"]
            )
            inclusion = (final_alerted["stability_lower"] <= final_alerted["change_index"]) & (
                final_alerted["change_index"] <= final_alerted["stability_upper"]
            )
            stability_rows.append(
                {
                    **cell,
                    "execution_status": status,
                    "outer_simulated_panels": len(data),
                    "raw_alerted_panels": raw_count,
                    "inner_replications_per_raw_alerted_panel": 250,
                    "support_qualification_rate": qualified / raw_count if raw_count else 0.0,
                    "conditional_true_location_inclusion": (
                        float(inclusion.mean()) if qualified else np.nan
                    ),
                    "unconditional_joint_inclusion": float(inclusion.sum() / len(data)),
                    "median_normalized_region_width": (
                        float(widths.median()) if qualified else np.nan
                    ),
                    "p90_normalized_region_width": (
                        float(widths.quantile(0.90)) if qualified else np.nan
                    ),
                    "support_threshold": 0.60,
                    "permitted_label": "empirical location stability region",
                    "stability_viable": exact_viable,
                }
            )
        else:
            stability_rows.append(
                {
                    **cell,
                    "execution_status": status,
                    "outer_simulated_panels": len(data),
                    "raw_alerted_panels": int(data["raw_pelt_alert"].sum()),
                    "inner_replications_per_raw_alerted_panel": 0,
                    "support_qualification_rate": np.nan,
                    "conditional_true_location_inclusion": np.nan,
                    "unconditional_joint_inclusion": np.nan,
                    "median_normalized_region_width": np.nan,
                    "p90_normalized_region_width": np.nan,
                    "support_threshold": 0.60,
                    "permitted_label": "empirical location stability region",
                    "stability_viable": False,
                }
            )
    effect_frame = pd.DataFrame(effect_rows)
    for channel in ("peer", "binary_reference"):
        for n in (250, 500):
            raw_subset = raw[(raw["channel"] == channel) & (raw["n"] == n)]
            correlation = float(
                raw_subset["latent_delta_error"].corr(raw_subset["observed_metric_delta"])
            )
            mask = (effect_frame["channel"] == channel) & (effect_frame["n"] == n)
            effect_frame.loc[mask, "latent_observed_correlation_within_channel_length"] = (
                correlation
            )
    for index in effect_frame.index:
        effect_cell_id = str(effect_frame.loc[index, "cell_id"])
        cell_data = raw[raw["cell_id"] == effect_cell_id]
        effect_frame.loc[index, "pre_change_metric_mean"] = float(
            cell_data["metric_mean_pre"].mean()
        )
        effect_frame.loc[index, "post_change_metric_mean"] = float(
            cell_data["metric_mean_post"].mean()
        )
    return pd.DataFrame(transport_rows), pd.DataFrame(stability_rows), effect_frame


def generator_validation(settings: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    n = int(settings["generator_validation_n"])
    for scenario_index, scenario in enumerate(("stable", "target_change", "reference_change")):
        for effect in (0.30, 0.45):
            panel = simulate_corrected_binary_reference_panel(
                n=n,
                seed=int(
                    settings["validation_seed_base"] + scenario_index * 100 + round(effect * 100)
                ),
                latent_delta_error=effect,
                scenario=scenario,  # type: ignore[arg-type]
            )
            change = panel.change_index
            if panel.reference_errors is None:
                raise RuntimeError("binary reference generator omitted reference errors")
            rows.append(
                {
                    "scenario": scenario,
                    "n": n,
                    "latent_delta_error": effect,
                    "requested_target_error_pre": panel.target_pre_error_probability,
                    "requested_target_error_post": panel.target_post_error_probability,
                    "realized_target_error_pre": float(panel.target_errors[:change].mean()),
                    "realized_target_error_post": float(panel.target_errors[change:].mean()),
                    "realized_target_error_delta": float(
                        panel.target_errors[change:].mean() - panel.target_errors[:change].mean()
                    ),
                    "requested_reference_error_pre": panel.reference_pre_error_probability,
                    "requested_reference_error_post": panel.reference_post_error_probability,
                    "realized_reference_error_pre": float(panel.reference_errors[:change].mean()),
                    "realized_reference_error_post": float(panel.reference_errors[change:].mean()),
                    "binary_disagreement_delta": observed_metric_delta(panel.target_metric, change),
                    "target_reference_processes_separate": True,
                    "detector_input_is_generated_binary_disagreement": True,
                    "monte_carlo_tolerance": 0.01,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    settings: dict[str, Any] = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_phase0c_lock(settings, ROOT)
    if int(settings["outer_simulated_panels"]) != 1000:
        raise RuntimeError("Phase 0C requires exactly 1,000 outer panels per cell")
    if int(settings["stability_inner_replicates"]) != 250:
        raise RuntimeError("Phase 0C requires exactly 250 conditional inner replications")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    generator_validation(settings).to_csv(
        OUTPUT_DIR / "corrected_binary_generator_validation.csv",
        index=False,
        lineterminator="\n",
    )
    cell_list = cells()
    payloads = [
        (settings, cell, cell_index, start, min(1000, start + 25))
        for cell_index, cell in enumerate(cell_list)
        for start in range(0, 1000, 25)
    ]
    with ProcessPoolExecutor(max_workers=int(settings["worker_processes"])) as executor:
        parts = list(executor.map(raw_chunk, payloads))
    raw = pd.DataFrame([row for part in parts for row in part]).sort_values(
        ["cell_id", "replicate"]
    )
    screening = {
        str(cell["cell_id"]): raw_stability_screen(raw[raw["cell_id"] == cell["cell_id"]])
        for cell in cell_list
    }
    selected = [
        (index, cell) for index, cell in enumerate(cell_list) if screening[str(cell["cell_id"])][0]
    ]
    stability_payloads = [
        (settings, cell, cell_index, start, min(1000, start + 5))
        for cell_index, cell in selected
        for start in range(0, 1000, 5)
    ]
    if stability_payloads:
        with ProcessPoolExecutor(max_workers=int(settings["worker_processes"])) as executor:
            stability_parts = list(executor.map(stability_chunk, stability_payloads))
        stability = pd.DataFrame([row for part in stability_parts for row in part])
    else:
        stability = pd.DataFrame(columns=["cell_id", "replicate"])
    transport, stability_summary, effects = summarize(raw, stability, screening)
    raw.to_csv(OUTPUT_DIR / "final_transport_panel_records.csv", index=False, lineterminator="\n")
    transport.to_csv(
        OUTPUT_DIR / "final_transport_confirmation.csv", index=False, lineterminator="\n"
    )
    stability_summary.to_csv(
        OUTPUT_DIR / "final_stability_confirmation.csv", index=False, lineterminator="\n"
    )
    effects.to_csv(OUTPUT_DIR / "effect_scale_comparison.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
