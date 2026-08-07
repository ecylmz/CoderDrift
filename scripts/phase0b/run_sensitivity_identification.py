#!/usr/bin/env python3
"""Run locked case-mix sensitivity and identification safeguards."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from coderdrift.phase0.detection import detect_pelt
from coderdrift.phase0.falsification import (
    block_permutation,
    circular_shift,
    pseudo_time,
    restricted_within_stratum_permutation,
    reverse_sequence,
)
from coderdrift.phase0.metrics import case_mix_residualized
from coderdrift.phase0b.integrity import verify_locked_inputs
from coderdrift.phase0b.policy import apply_primary_policy, load_policy
from coderdrift.phase0b.simulation import ChangeShape, TransportSpec, simulate_sequence

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "configs/phase0b/locked_primary.json"
ARTIFACT_DIR = ROOT / "artifacts/phase0b"

CHANNELS = (
    ("multipref", "peer", "multipref_overall"),
    ("webcrowd25k", "peer", "webcrowd25k"),
    ("webcrowd25k", "reference", "webcrowd25k"),
)


def evaluate_case_mix_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    settings, index, dataset, channel, labels, scenario, start, stop = payload
    policy = load_policy(LOCK_PATH)
    alerts = {"unadjusted": 0, "pre_annotation_strata_adjusted": 0}
    common_support = 0
    minimum_stratum_counts: list[int] = []
    effect_ratios: list[float] = []
    for replicate in range(start, stop):
        seed = int(
            settings["transport_stress_seed_base"] + 700_000_000 + index * 1_000_000 + replicate
        )
        panel = simulate_sequence(
            TransportSpec(
                dataset_design=dataset,
                n=250,
                seed=seed,
                change_shape=cast(ChangeShape, scenario),
                delta_error=0.30,
                label_distribution=labels,
                missing_rate=0.1,
            )
        )
        values = panel.peer if channel == "peer" else panel.reference
        adjusted = case_mix_residualized(values, panel.pre_annotation_stratum)
        location = panel.change_index
        segment_counts = [
            int(np.sum(panel.pre_annotation_stratum[:location] == stratum)) for stratum in (0, 1)
        ] + [int(np.sum(panel.pre_annotation_stratum[location:] == stratum)) for stratum in (0, 1)]
        minimum_stratum_counts.append(min(segment_counts))
        common_support += min(segment_counts) >= 10
        unadjusted_effect = float(values[location:].mean() - values[:location].mean())
        adjusted_effect = float(adjusted[location:].mean() - adjusted[:location].mean())
        if unadjusted_effect != 0:
            effect_ratios.append(adjusted_effect / unadjusted_effect)
        for method_index, (method, sequence) in enumerate(
            (("unadjusted", values), ("pre_annotation_strata_adjusted", adjusted))
        ):
            result = apply_primary_policy(
                sequence,
                policy,
                dataset=dataset,
                channel=channel,
                support_seed=int(
                    settings["resampling_seed_base"]
                    + 700_000_000
                    + index * 1_000_000
                    + replicate * 10
                    + method_index
                ),
            )
            alerts[method] += result.final_alert
    return {
        "index": index,
        "scenario": scenario,
        "dataset": dataset,
        "channel": channel,
        "trials": stop - start,
        "alerts": alerts,
        "common_support": common_support,
        "minimum_stratum_counts": minimum_stratum_counts,
        "effect_ratios": effect_ratios,
    }


def evaluate_identification_chunk(payload: tuple[Any, ...]) -> dict[str, Any]:
    settings, index, dataset, channel, labels, diagnostic, start, stop = payload
    policy = load_policy(LOCK_PATH)
    detector = policy.channel_policy(dataset, channel).detector()
    alerts = 0
    symmetry_matches = 0
    for replicate in range(start, stop):
        seed = int(settings["identification_seed_base"] + index * 1_000_000 + replicate)
        scenario = (
            diagnostic
            if diagnostic
            in {
                "stable",
                "prevalence_only",
                "difficulty_only",
                "shared_change",
                "reference_noise_only",
            }
            else "abrupt"
        )
        panel = simulate_sequence(
            TransportSpec(
                dataset_design=dataset,
                n=250,
                seed=seed,
                change_shape=cast(ChangeShape, scenario),
                delta_error=0.30,
                label_distribution=labels,
                missing_rate=0.1,
            )
        )
        original = panel.peer if channel == "peer" else panel.reference
        if diagnostic == "restricted_within_coder_permutation":
            values = restricted_within_stratum_permutation(
                original,
                panel.pre_annotation_stratum,
                seed=seed + 100_000,
            )
        elif diagnostic == "block_permutation":
            values = block_permutation(original, block_length=10, seed=seed + 200_000)
        elif diagnostic == "circular_shift":
            values = circular_shift(original, offset=37 + replicate % 177)
        elif diagnostic == "pseudo_time":
            values = pseudo_time(original, seed=seed + 300_000)
        elif diagnostic == "sequence_reversal":
            values = reverse_sequence(original)
        else:
            values = original
        result = apply_primary_policy(
            values,
            policy,
            dataset=dataset,
            channel=channel,
            support_seed=int(
                settings["resampling_seed_base"] + 900_000_000 + index * 1_000_000 + replicate
            ),
        )
        alerts += result.final_alert
        if diagnostic == "sequence_reversal":
            reversed_raw = detect_pelt(values, detector)
            original_raw = detect_pelt(original, detector)
            if reversed_raw.alert == original_raw.alert:
                if not reversed_raw.alert:
                    symmetry_matches += 1
                elif reversed_raw.location is not None and original_raw.location is not None:
                    symmetry_matches += abs(
                        reversed_raw.location + original_raw.location - 250
                    ) <= max(reversed_raw.jump, original_raw.jump)
    return {
        "index": index,
        "dataset": dataset,
        "channel": channel,
        "diagnostic": diagnostic,
        "trials": stop - start,
        "alerts": alerts,
        "symmetry_matches": symmetry_matches,
    }


def chunks(total: int, size: int) -> list[tuple[int, int]]:
    return [(start, min(total, start + size)) for start in range(0, total, size)]


def main() -> None:
    settings: dict[str, Any] = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify_locked_inputs(settings, ROOT)
    replicates = int(settings["sensitivity_replicates"])
    case_cells = [
        (dataset, channel, labels, scenario)
        for dataset, channel, labels in CHANNELS
        for scenario in ("stable", "abrupt", "prevalence_only", "difficulty_only")
    ]
    case_payloads = [
        (settings, index, *cell, start, stop)
        for index, cell in enumerate(case_cells)
        for start, stop in chunks(replicates, 15)
    ]
    diagnostics = (
        "stable",
        "prevalence_only",
        "difficulty_only",
        "shared_change",
        "reference_noise_only",
        "original_abrupt",
        "restricted_within_coder_permutation",
        "block_permutation",
        "circular_shift",
        "pseudo_time",
        "sequence_reversal",
    )
    identification_cells = [
        (dataset, channel, labels, diagnostic)
        for dataset, channel, labels in CHANNELS
        for diagnostic in diagnostics
    ]
    identification_payloads = [
        (settings, index, *cell, start, stop)
        for index, cell in enumerate(identification_cells)
        for start, stop in chunks(replicates, 15)
    ]
    with ProcessPoolExecutor(max_workers=settings["worker_processes"]) as executor:
        case_parts = list(executor.map(evaluate_case_mix_chunk, case_payloads))
        identification_parts = list(
            executor.map(evaluate_identification_chunk, identification_payloads)
        )
    case_rows: list[dict[str, Any]] = []
    for index, (dataset, channel, _, scenario) in enumerate(case_cells):
        parts = [part for part in case_parts if part["index"] == index]
        minimum_counts = [value for part in parts for value in part["minimum_stratum_counts"]]
        effect_ratios = [value for part in parts for value in part["effect_ratios"]]
        for method in ("unadjusted", "pre_annotation_strata_adjusted"):
            alerts = sum(int(part["alerts"][method]) for part in parts)
            case_rows.append(
                {
                    "dataset": dataset,
                    "channel": channel,
                    "scenario": scenario,
                    "method": method,
                    "replicates": replicates,
                    "alert_probability": alerts / replicates,
                    "common_support_probability": sum(int(part["common_support"]) for part in parts)
                    / replicates,
                    "minimum_segment_stratum_count_p10": float(np.quantile(minimum_counts, 0.1)),
                    "median_adjusted_to_unadjusted_effect_ratio": (
                        float(np.median(effect_ratios)) if effect_ratios else np.nan
                    ),
                    "adjustment_variables": "pre_annotation_difficulty_stratum",
                    "causal_identification_claim": False,
                }
            )
    identification_rows: list[dict[str, Any]] = []
    labels = {
        "stable": "unresolved temporal change",
        "prevalence_only": "unresolved temporal change",
        "difficulty_only": "case-mix-associated instability",
        "shared_change": "peer-relative divergence",
        "reference_noise_only": "reference-instability warning",
        "original_abrupt": "temporal reliability instability",
        "restricted_within_coder_permutation": "temporal falsification",
        "block_permutation": "temporal falsification",
        "circular_shift": "temporal falsification",
        "pseudo_time": "temporal falsification",
        "sequence_reversal": "algorithmic symmetry diagnostic only",
    }
    for index, (dataset, channel, _, diagnostic) in enumerate(identification_cells):
        parts = [part for part in identification_parts if part["index"] == index]
        identification_rows.append(
            {
                "dataset": dataset,
                "channel": channel,
                "diagnostic": diagnostic,
                "replicates": replicates,
                "final_policy_alert_probability": sum(int(part["alerts"]) for part in parts)
                / replicates,
                "reversal_symmetry_match_probability": (
                    sum(int(part["symmetry_matches"]) for part in parts) / replicates
                    if diagnostic == "sequence_reversal"
                    else np.nan
                ),
                "permitted_evidence_label": labels[diagnostic],
                "causal_coder_deterioration_claim": False,
            }
        )
    pd.DataFrame(case_rows).to_csv(
        ARTIFACT_DIR / "case_mix_sensitivity.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(identification_rows).to_csv(
        ARTIFACT_DIR / "identification_checks.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    main()
