#!/usr/bin/env python3
"""Derive locked real-data correspondence, sensitivity, and falsification summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coderdrift.calibration.profile import load_profile
from coderdrift.provenance.manifest import sha256_file
from coderdrift.temporal.pelt import detect
from coderdrift.temporal.robustness import (
    block_permutation,
    circular_shift,
    pseudo_time,
    restricted_permutation,
    reversal,
)
from coderdrift.temporal.support import bounded_cube_root, stability_region

ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    "multipref_overall_peer": {
        "path": ROOT / "evaluation/multipref/audit",
        "data": ROOT / "data/derived/multipref_canonical.parquet",
        "stratum": "item_category",
        "value": "peer_discordance",
    },
    "webcrowd_peer_n500": {
        "path": ROOT / "evaluation/webcrowd25k/peer_audit",
        "data": ROOT / "data/derived/webcrowd25k_ordinal.parquet",
        "stratum": "assignment_group",
        "value": "peer_discordance",
    },
    "webcrowd_binary_reference": {
        "path": ROOT / "evaluation/webcrowd25k/reference_audit",
        "data": ROOT / "data/derived/webcrowd25k_binary_reference.parquet",
        "stratum": "assignment_group",
        "value": "reference_error",
    },
}


def locked_original_counts(change_points: pd.DataFrame) -> tuple[int, int, int]:
    """Return the exact locked primary-family counts from an audit bundle."""
    primary = change_points.loc[change_points["permitted_mode"] == "primary"]
    return (
        len(primary),
        int(primary["raw_candidate"].astype(bool).sum()),
        int(primary["primary_alert"].astype(bool).sum()),
    )


def public_correspondence(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace dataset pseudonyms with local, non-linkable sequence aliases."""
    public = frame.copy()
    public["sequence_alias"] = ""
    common_indices = public.index[public["peer_supported"].astype(bool)]
    unsupported_indices = public.index[~public["peer_supported"].astype(bool)]
    public.loc[common_indices, "sequence_alias"] = [
        f"W{index + 1:02d}" for index in range(len(common_indices))
    ]
    public.loc[unsupported_indices, "sequence_alias"] = [
        f"U{index + 1:02d}" for index in range(len(unsupported_indices))
    ]
    return public.drop(columns="coder_id")


def correspondence() -> pd.DataFrame:
    peer_path = ROOT / "evaluation/webcrowd25k/peer_audit"
    reference_path = ROOT / "evaluation/webcrowd25k/reference_audit"
    peer = pd.read_csv(peer_path / "change_points.csv").set_index("coder_id")
    reference = pd.read_csv(reference_path / "change_points.csv").set_index("coder_id")
    reference_primary = reference.loc[reference["permitted_mode"] == "primary"]
    records: list[dict[str, object]] = []
    for coder_id, ref in reference_primary.iterrows():
        peer_supported = (
            coder_id in peer.index and peer.loc[coder_id, "permitted_mode"] == "primary"
        )
        peer_alert = bool(peer.loc[coder_id, "primary_alert"]) if peer_supported else False
        reference_alert = bool(ref["primary_alert"])
        if not peer_supported:
            category = "peer_unsupported"
        elif peer_alert and reference_alert:
            category = "both"
        elif peer_alert:
            category = "peer_only"
        elif reference_alert:
            category = "reference_only"
        else:
            category = "neither"
        peer_location = peer.loc[coder_id, "location"] if peer_supported else np.nan
        ref_location = ref["location"]
        records.append(
            {
                "coder_id": coder_id,
                "peer_supported": peer_supported,
                "category": category,
                "peer_primary_alert": peer_alert,
                "reference_primary_alert": reference_alert,
                "peer_direction": peer.loc[coder_id, "direction"] if peer_supported else np.nan,
                "reference_direction": ref["direction"],
                "peer_location": peer_location,
                "reference_location": ref_location,
                "absolute_location_distance": (
                    abs(float(peer_location) - float(ref_location))
                    if pd.notna(peer_location) and pd.notna(ref_location)
                    else np.nan
                ),
                "peer_effect": peer.loc[coder_id, "effect"] if peer_supported else np.nan,
                "reference_effect": ref["effect"],
                "interpretation": (
                    "reference-instability warning; peer channel did not corroborate"
                    if category == "reference_only"
                    else "peer-relative divergence without reference corroboration"
                    if category == "peer_only"
                    else "separate peer and fallible-reference evidence"
                    if category == "both"
                    else "unsupported for peer-primary comparison"
                    if category == "peer_unsupported"
                    else "no calibrated temporal instability in either channel"
                ),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(["category", "coder_id"])


def case_mix_summary() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for role, settings in RUNS.items():
        changes = pd.read_csv(settings["path"] / "change_points.csv")
        sensitivity = pd.read_csv(settings["path"] / "case_mix_sensitivity.csv")
        joined = changes.merge(sensitivity, on="coder_id", validate="one_to_one")
        primary = joined.loc[joined["permitted_mode"] == "primary"]
        raw = primary["raw_candidate"].astype(bool)
        adjusted = primary["adjusted_raw_candidate"].astype(bool)
        records.append(
            {
                "channel_role": role,
                "primary_sequences": len(primary),
                "raw_candidates": int(raw.sum()),
                "adjusted_candidates": int(adjusted.sum()),
                "persisted": int((raw & adjusted).sum()),
                "attenuated_to_no_candidate": int((raw & ~adjusted).sum()),
                "emerged_after_adjustment": int((~raw & adjusted).sum()),
                "minimum_common_stratum_count": int(
                    primary["minimum_common_stratum_count_per_segment"].min()
                ),
                "interpretation": (
                    "secondary pre-annotation-strata sensitivity; no causal identification"
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def category_profiles() -> tuple[pd.DataFrame, pd.DataFrame]:
    metric = pd.read_csv(ROOT / "evaluation/multipref/audit/coder_profiles.csv")
    source = pd.read_parquet(
        ROOT / "data/derived/multipref_canonical.parquet",
        columns=[
            "dimension",
            "item_id",
            "coder_id",
            "sequence",
            "item_category",
            "item_source",
            "coder_group",
        ],
    )
    source = source.loc[source["dimension"] == "overall"]
    joined = metric.merge(
        source,
        on=["dimension", "item_id", "coder_id", "sequence"],
        validate="one_to_one",
    )
    midpoint = joined.groupby("coder_id")["sequence"].transform("max") / 2
    joined["period"] = np.where(joined["sequence"] <= midpoint, "early", "late")
    category = (
        joined.groupby(["item_category", "period"])
        .agg(
            rows=("item_id", "size"),
            coders=("coder_id", "nunique"),
            mean=("peer_discordance", "mean"),
        )
        .reset_index()
        .pivot(index="item_category", columns="period", values=["rows", "coders", "mean"])
    )
    category.columns = [f"{metric}_{period}" for metric, period in category.columns]
    category = category.reset_index()
    category["late_minus_early"] = category["mean_late"] - category["mean_early"]
    category["role"] = "secondary descriptive localization"
    group = (
        joined.groupby(["coder_group", "period"])
        .agg(
            rows=("item_id", "size"),
            coders=("coder_id", "nunique"),
            mean=("peer_discordance", "mean"),
        )
        .reset_index()
        .pivot(index="coder_group", columns="period", values=["rows", "coders", "mean"])
    )
    group.columns = [f"{metric}_{period}" for metric, period in group.columns]
    group = group.reset_index()
    group["late_minus_early"] = group["mean_late"] - group["mean_early"]
    group["role"] = "secondary descriptive subgroup"
    return category, group


def secondary_dimensions() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for dimension in ("helpful", "truthful", "harmless"):
        base = ROOT / f"evaluation/multipref/secondary_{dimension}"
        changes = pd.read_csv(base / "change_points.csv")
        overall = pd.read_csv(base / "overall_metrics.csv").iloc[0]
        records.append(
            {
                "dimension": dimension,
                "sequences": len(changes),
                "exploratory_candidates": int(changes["raw_candidate"].sum()),
                "primary_alerts": int(changes["primary_alert"].sum()),
                "percent_agreement": overall["percent_agreement"],
                "krippendorff_alpha": overall["krippendorff_alpha"],
                "gwet_ac2": overall["gwet_ac2"],
                "role": "secondary or descriptive; no primary family",
            }
        )
    return pd.DataFrame.from_records(records)


def falsification_checks() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for role_index, (role, settings) in enumerate(RUNS.items()):
        profile = load_profile(role)
        locked_sequences, locked_raw, locked_supported = locked_original_counts(
            pd.read_csv(settings["path"] / "change_points.csv")
        )
        values = pd.read_csv(settings["path"] / "coder_profiles.csv")
        eligibility = pd.read_csv(settings["path"] / "eligibility.csv")
        primary_ids = set(
            eligibility.loc[eligibility["permitted_mode"] == "primary", "coder_id"].astype(str)
        )
        source = pd.read_parquet(
            settings["data"],
            columns=["dimension", "item_id", "coder_id", "sequence", settings["stratum"]],
        )
        joined = values.merge(
            source,
            on=["dimension", "item_id", "coder_id", "sequence"],
            validate="one_to_one",
        )
        for method in (
            "original",
            "restricted_permutation",
            "block_permutation",
            "circular_shift",
            "pseudo_time",
            "reversal",
        ):
            if method == "original":
                records.append(
                    {
                        "channel_role": role,
                        "method": method,
                        "sequences": locked_sequences,
                        "raw_candidates": locked_raw,
                        "support_qualified": locked_supported,
                        "support_qualified_probability": (locked_supported / locked_sequences),
                        "reversal_symmetry_probability": np.nan,
                        "interpretation": "locked primary audit result",
                    }
                )
                continue
            raw_alerts = 0
            final_alerts = 0
            symmetry_matches = 0
            for coder_index, (_coder_id, group) in enumerate(
                joined.loc[joined["coder_id"].astype(str).isin(primary_ids)].groupby(
                    "coder_id", sort=True
                )
            ):
                ordered = group.sort_values("sequence")
                original = ordered[settings["value"]].to_numpy(dtype=float)
                seed = 9500002210000000000 + role_index * 1_000_000 + coder_index
                if method == "restricted_permutation":
                    transformed = restricted_permutation(
                        original, ordered[settings["stratum"]].to_numpy(), seed=seed
                    )
                elif method == "block_permutation":
                    transformed = block_permutation(
                        original, block_length=bounded_cube_root(len(original)), seed=seed
                    )
                elif method == "circular_shift":
                    transformed = circular_shift(original, offset=max(1, len(original) // 3))
                elif method == "pseudo_time":
                    transformed = pseudo_time(original, seed=seed)
                elif method == "reversal":
                    transformed = reversal(original)
                result = detect(
                    transformed,
                    penalty_multiplier=profile.penalty_multiplier,
                    practical_effect_threshold=profile.practical_effect_threshold,
                )
                raw_alerts += int(result.alert)
                if result.alert:
                    region = stability_region(
                        transformed,
                        penalty_multiplier=profile.penalty_multiplier,
                        practical_effect_threshold=profile.practical_effect_threshold,
                        replicates=profile.inner_replicates,
                        seed=seed + 100_000,
                    )
                    final_alerts += int(region.support_probability >= profile.support_threshold)
                if method == "reversal":
                    base = detect(
                        original,
                        penalty_multiplier=profile.penalty_multiplier,
                        practical_effect_threshold=profile.practical_effect_threshold,
                    )
                    if result.alert == base.alert:
                        if not result.alert:
                            symmetry_matches += 1
                        elif result.location is not None and base.location is not None:
                            symmetry_matches += int(
                                abs(result.location + base.location - len(original))
                                <= max(result.jump, base.jump)
                            )
            records.append(
                {
                    "channel_role": role,
                    "method": method,
                    "sequences": len(primary_ids),
                    "raw_candidates": raw_alerts,
                    "support_qualified": final_alerts,
                    "support_qualified_probability": final_alerts / len(primary_ids),
                    "reversal_symmetry_probability": (
                        symmetry_matches / len(primary_ids) if method == "reversal" else np.nan
                    ),
                    "interpretation": (
                        "algorithmic symmetry only"
                        if method == "reversal"
                        else "temporal falsification; not causal identification"
                    ),
                }
            )
    return pd.DataFrame.from_records(records)


def main() -> None:
    correspondence_frame = correspondence()
    case_mix = case_mix_summary()
    category, subgroup = category_profiles()
    secondary = secondary_dimensions()
    falsification = falsification_checks()
    web_output = ROOT / "evaluation/webcrowd25k"
    multi_output = ROOT / "evaluation/multipref"
    public_correspondence(correspondence_frame).to_csv(
        web_output / "correspondence.csv", index=False, lineterminator="\n"
    )
    common = correspondence_frame.loc[correspondence_frame["peer_supported"]]
    union = {
        "reference_primary_members": len(correspondence_frame),
        "peer_primary_members": int(correspondence_frame["peer_supported"].sum()),
        "common_primary_coders": len(common),
        "common_category_counts": {
            str(key): int(value) for key, value in common["category"].value_counts().items()
        },
        "unique_coders_with_any_primary_alert": int(
            correspondence_frame.loc[
                correspondence_frame["peer_primary_alert"]
                | correspondence_frame["reference_primary_alert"],
                "coder_id",
            ].nunique()
        ),
        "interpretation": (
            "observed union count; calibrated false-alert probability remains the "
            "locked simulation bound"
        ),
    }
    (web_output / "dataset_union.json").write_text(
        json.dumps(union, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    case_mix.to_csv(ROOT / "evaluation/case_mix_summary.csv", index=False, lineterminator="\n")
    falsification.to_csv(
        ROOT / "evaluation/falsification_checks.csv", index=False, lineterminator="\n"
    )
    category.to_csv(multi_output / "category_profiles.csv", index=False, lineterminator="\n")
    subgroup.to_csv(multi_output / "subgroup_profiles.csv", index=False, lineterminator="\n")
    secondary.to_csv(
        multi_output / "secondary_dimension_summary.csv", index=False, lineterminator="\n"
    )
    output_paths = [
        web_output / "correspondence.csv",
        web_output / "dataset_union.json",
        ROOT / "evaluation/case_mix_summary.csv",
        ROOT / "evaluation/falsification_checks.csv",
        multi_output / "category_profiles.csv",
        multi_output / "subgroup_profiles.csv",
        multi_output / "secondary_dimension_summary.csv",
    ]
    manifest: dict[str, Any] = {
        "schema_version": "coderdrift-real-results-1",
        "preanalysis_lock_sha256": sha256_file(ROOT / "locks/real_outcome_preanalysis.json"),
        "input_manifest_hashes": {
            str(settings["path"].relative_to(ROOT) / "manifest.json"): sha256_file(
                settings["path"] / "manifest.json"
            )
            for settings in RUNS.values()
        },
        "output_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in output_paths},
        "threshold_retuning": False,
        "minimum_sequence_changes": False,
    }
    (ROOT / "evaluation/real_results_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
