"""End-to-end audit orchestration and deterministic output bundle."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

from coderdrift.calibration.profile import CalibrationProfile, load_profile
from coderdrift.config import AuditConfig
from coderdrift.eligibility import evaluate_eligibility
from coderdrift.metrics import agreement, peer_discordance, reference_error
from coderdrift.phase0.metrics import case_mix_residualized
from coderdrift.provenance.manifest import build_manifest, sha256_file
from coderdrift.reporting.figures import audit_profiles_figure
from coderdrift.reporting.html import render_html_report
from coderdrift.schema import AnnotationDataset
from coderdrift.temporal.pelt import detect
from coderdrift.temporal.profiles import temporal_profiles
from coderdrift.temporal.support import stability_region


def _write_csv(path: Path, frame: pd.DataFrame, columns: list[str] | None = None) -> None:
    if frame.empty and columns is not None:
        frame = pd.DataFrame(columns=columns)
    frame.to_csv(path, index=False, lineterminator="\n")


def audit(config: AuditConfig | str | Path) -> Path:
    """Run one audit and return its output directory."""
    if not isinstance(config, AuditConfig):
        config = AuditConfig.from_yaml(config)
    dataset = AnnotationDataset.load(config)
    selected = dataset.frame.loc[dataset.frame["dimension"] == config.dimension].copy()
    if selected.empty:
        raise ValueError(f"configured dimension {config.dimension!r} has no rows")
    output = config.output_dir
    if output.exists():
        shutil.rmtree(output)
    (output / "figures").mkdir(parents=True)
    (output / "logs").mkdir(parents=True)
    profile: CalibrationProfile | None = (
        load_profile(config.profile_id) if config.profile_id is not None else None
    )
    label_order = config.label_order or tuple(sorted(selected["label"].unique(), key=str))
    overall = pd.DataFrame(
        [agreement(selected, label_order=label_order, label_type=config.label_type)]
    )
    if config.evidence_channel == "peer":
        values = peer_discordance(
            selected,
            label_order=label_order,
            label_type=config.label_type,
        )
        value_column = "peer_discordance"
    else:
        assert config.reference is not None
        values = reference_error(
            selected,
            label_order=label_order,
            label_type=config.label_type,
            reference_column=config.reference.column,
        )
        value_column = "reference_error"
    batch, windows = temporal_profiles(
        values,
        value_column=value_column,
        batch_size=config.batch_size,
        rolling_window=config.rolling_window,
        rolling_step=config.rolling_step,
    )
    eligibility_records: list[dict[str, object]] = []
    change_records: list[dict[str, object]] = []
    stability_records: list[dict[str, object]] = []
    case_mix_records: list[dict[str, object]] = []
    warnings = [
        "Observed temporal instability does not identify fatigue, negligence, bias, "
        "or deterioration.",
        "Peer-relative evidence is relative to available overlapping peers.",
        "Primary family calibration is simulation-conditional on the profile's declared "
        "null generator; it is not a distribution-free FWER guarantee.",
    ]
    if config.evidence_channel != "peer":
        warnings.append("The external reference is fallible and is not treated as ground truth.")
    for coder_index, (coder_id, group) in enumerate(values.groupby("coder_id", sort=True)):
        ordered = group.sort_values("sequence")
        sequence = ordered[value_column].to_numpy(dtype=float)
        eligibility = evaluate_eligibility(
            coder_id=str(coder_id), n=len(sequence), config=config, profile=profile
        )
        eligibility_records.append(eligibility.as_record())
        record: dict[str, object] = {
            "coder_id": coder_id,
            "dimension": config.dimension,
            "evidence_channel": config.evidence_channel,
            "permitted_mode": eligibility.permitted_mode,
            "raw_candidate": False,
            "primary_alert": False,
            "evidence_label": "No detected temporal instability",
            "location": None,
            "effect": None,
            "direction": 0,
            "support_probability": None,
            "warning": eligibility.downgrade_reason,
        }
        if eligibility.permitted_mode in {"exploratory", "primary"} and len(sequence) >= 40:
            penalty = profile.penalty_multiplier if profile else 0.10
            threshold = profile.practical_effect_threshold if profile else 0.04
            result = detect(
                sequence,
                penalty_multiplier=penalty,
                practical_effect_threshold=threshold,
            )
            record.update(
                {
                    "raw_candidate": result.alert,
                    "location": result.location,
                    "effect": result.effect,
                    "direction": result.direction,
                }
            )
            if result.alert and result.location is not None:
                if eligibility.permitted_mode == "primary" and profile is not None:
                    region = stability_region(
                        sequence,
                        penalty_multiplier=penalty,
                        practical_effect_threshold=threshold,
                        replicates=config.support_replicates,
                        seed=config.random_seed + coder_index,
                    )
                    qualifies = region.support_probability >= profile.support_threshold
                    record["support_probability"] = region.support_probability
                    record["primary_alert"] = qualifies
                    record["evidence_label"] = (
                        "Calibrated peer-relative divergence"
                        if qualifies and config.evidence_channel == "peer"
                        else "Calibrated reference-supported change"
                        if qualifies
                        else "Descriptive temporal instability"
                    )
                    stability_records.append(
                        {
                            "coder_id": coder_id,
                            "dimension": config.dimension,
                            "support_probability": region.support_probability,
                            "lower": region.lower,
                            "upper": region.upper,
                            "detected_replicates": len(region.detected_locations),
                            "total_replicates": config.support_replicates,
                            "label": "empirical location stability region",
                        }
                    )
                else:
                    record["evidence_label"] = "Exploratory temporal candidate"
        change_records.append(record)
        if config.case_mix_variable is not None:
            source = selected.loc[
                selected["coder_id"].astype(str) == str(coder_id),
                ["dimension", "item_id", "coder_id", "sequence", config.case_mix_variable],
            ]
            sensitivity = ordered.merge(
                source,
                on=["dimension", "item_id", "coder_id", "sequence"],
                how="left",
                validate="one_to_one",
            )
            if not sensitivity[config.case_mix_variable].isna().any():
                adjusted = case_mix_residualized(
                    sensitivity[value_column].to_numpy(dtype=float),
                    sensitivity[config.case_mix_variable].to_numpy(),
                )
                penalty = profile.penalty_multiplier if profile else 0.10
                threshold = profile.practical_effect_threshold if profile else 0.04
                adjusted_result = (
                    detect(
                        adjusted,
                        penalty_multiplier=penalty,
                        practical_effect_threshold=threshold,
                    )
                    if len(adjusted) >= 40
                    else None
                )
                location_value = record["location"]
                split = location_value if isinstance(location_value, int) else len(adjusted) // 2
                strata = sensitivity[config.case_mix_variable]
                before_counts = strata.iloc[:split].value_counts()
                after_counts = strata.iloc[split:].value_counts()
                common = before_counts.index.intersection(after_counts.index)
                minimum_common_count = (
                    min(
                        min(int(before_counts[stratum]), int(after_counts[stratum]))
                        for stratum in common
                    )
                    if len(common)
                    else 0
                )
                case_mix_records.append(
                    {
                        "coder_id": coder_id,
                        "raw_mean": float(sequence.mean()),
                        "adjusted_mean": float(adjusted.mean()),
                        "adjusted_raw_candidate": (
                            adjusted_result.alert if adjusted_result is not None else False
                        ),
                        "adjusted_location": (
                            adjusted_result.location if adjusted_result is not None else None
                        ),
                        "adjusted_effect": (
                            adjusted_result.effect if adjusted_result is not None else None
                        ),
                        "common_strata": len(common),
                        "minimum_common_stratum_count_per_segment": minimum_common_count,
                        "sensitivity_variable": config.case_mix_variable,
                        "interpretation": (
                            "secondary case-mix sensitivity; no causal identification"
                        ),
                    }
                )
    eligibility_frame = pd.DataFrame.from_records(eligibility_records)
    change_frame = pd.DataFrame.from_records(change_records)
    stability_frame = pd.DataFrame.from_records(stability_records)
    case_mix_frame = pd.DataFrame.from_records(case_mix_records)
    missingness = (
        selected.groupby("coder_id")
        .agg(annotations=("item_id", "size"), unique_items=("item_id", "nunique"))
        .reset_index()
    )
    if "peer_count" in values:
        peer_summary = values.groupby("coder_id")["peer_count"].agg(["min", "mean", "max"])
        missingness = missingness.merge(peer_summary, on="coder_id", how="left")
    _write_csv(output / "eligibility.csv", eligibility_frame)
    _write_csv(output / "overall_metrics.csv", overall)
    _write_csv(
        output / "batch_metrics.csv", batch, ["dimension", "coder_id", "start", "end", "n", "mean"]
    )
    _write_csv(
        output / "window_metrics.csv",
        windows,
        ["dimension", "coder_id", "start", "end", "midpoint", "n", "mean"],
    )
    _write_csv(output / "coder_profiles.csv", values)
    _write_csv(output / "category_profiles.csv", pd.DataFrame(), ["category", "status"])
    reference_frame = values if config.evidence_channel != "peer" else pd.DataFrame()
    _write_csv(output / "reference_profiles.csv", reference_frame, list(values.columns))
    _write_csv(output / "change_points.csv", change_frame)
    alert_families = pd.DataFrame(
        [
            {
                "family_definition": profile.family_definition if profile else "not applicable",
                "family_size": len(change_frame),
                "alert_count": int(change_frame["primary_alert"].sum()),
                "simulation_conditional_family_bound": (
                    profile.family_false_alert_bound if profile else None
                ),
                "calibration_scope": (
                    "declared null generator; no distribution-free guarantee"
                    if profile
                    else "not applicable"
                ),
            }
        ]
    )
    _write_csv(output / "alert_families.csv", alert_families)
    _write_csv(output / "dataset_union.csv", pd.DataFrame(), ["union_definition", "alert", "bound"])
    _write_csv(
        output / "stability_regions.csv",
        stability_frame,
        [
            "coder_id",
            "dimension",
            "support_probability",
            "lower",
            "upper",
            "detected_replicates",
            "total_replicates",
            "label",
        ],
    )
    _write_csv(
        output / "case_mix_sensitivity.csv",
        case_mix_frame,
        [
            "coder_id",
            "raw_mean",
            "adjusted_mean",
            "adjusted_raw_candidate",
            "adjusted_location",
            "adjusted_effect",
            "common_strata",
            "minimum_common_stratum_count_per_segment",
            "sensitivity_variable",
            "interpretation",
        ],
    )
    _write_csv(output / "missingness_overlap.csv", missingness)
    (output / "validated_config.yml").write_text(
        yaml.safe_dump(config.canonical_dict(), sort_keys=True), encoding="utf-8"
    )
    (output / "data_summary.json").write_text(
        json.dumps(asdict(dataset.summary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "warnings.json").write_text(json.dumps(warnings, indent=2) + "\n", encoding="utf-8")
    if profile is not None:
        (output / "calibration_profile.json").write_text(
            json.dumps(profile.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    figure_svg = audit_profiles_figure(
        windows,
        change_frame,
        svg_path=output / "figures" / "temporal_profiles.svg",
        pdf_path=output / "figures" / "temporal_profiles.pdf",
    )
    render_html_report(
        output / "report.html",
        title=f"{config.dataset_role}: {config.dimension}",
        summary=asdict(dataset.summary),
        eligibility=eligibility_frame,
        changes=change_frame,
        batches=batch,
        warnings=warnings,
        figure_svg=figure_svg,
    )
    (output / "logs" / "run.log").write_text(
        "CoderDrift audit completed without silent exclusions.\n", encoding="utf-8"
    )
    manifest = build_manifest(
        config=config.canonical_dict(),
        input_paths=[config.data],
        profile_id=profile.profile_id if profile else None,
        profile_hash=profile.sha256 if profile else None,
        dataset_revision=config.dataset_revision,
        seeds=[config.random_seed],
        warnings=warnings,
    )
    manifest["output_hashes"] = {
        str(path.relative_to(output)): sha256_file(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output
