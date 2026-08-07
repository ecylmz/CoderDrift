#!/usr/bin/env python3
"""Validate deterministic schemas for the required Phase 0B evidence artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from coderdrift.phase0.benchmark import sha256_path, write_json

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = ROOT / "artifacts/phase0b"
OUTPUT = ARTIFACT_DIR / "artifact_schema_validation.json"

TRANSPORT_COLUMNS = (
    "artifact_group",
    "dataset",
    "channel",
    "dataset_design",
    "label_distribution",
    "n",
    "delta_error",
    "change_shape",
    "change_fraction",
    "missing_rate",
    "serial_rho",
    "tie_rate",
    "tie_rule",
    "primary_family_included",
    "assignment_mode",
    "replicates",
    "raw_pelt_recall",
    "final_policy_recall",
    "recall_batch_p10",
    "precision",
    "sequence_false_alert_probability",
    "raw_sequence_false_alert_probability",
    "familywise_false_alert_probability",
    "median_detection_delay",
    "median_normalized_location_error",
    "p90_normalized_location_error",
    "median_estimated_metric_effect",
    "mean_stability_support",
    "stability_qualification_probability",
    "conditional_true_location_inclusion",
    "median_normalized_location_region_width",
    "coder_attribution_precision",
    "peer_alert_probability",
    "reference_alert_probability",
    "mean_simulated_peer_count",
    "median_unique_peer_identities",
    "median_peer_identity_switches",
    "tie_resolution",
    "tie_panel_key",
)

CSV_SCHEMAS = {
    "prior_art_matrix.csv": (
        "publication_or_software_name",
        "persistent_identifier",
        "publication_year",
        "peer_review_status",
        "implementation_availability",
        "maintenance_status",
        "license",
        "required_data_structure",
        "temporal_modelling_capability",
        "latent_truth_assumptions",
        "rater_severity_modelling",
        "external_reference_support",
        "coder_to_peer_diagnostics",
        "change_point_localization",
        "multiplicity_control",
        "sequence_length_calibration",
        "uncertainty_method",
        "reporting_workflow",
        "exact_overlap_with_coderdrift",
        "exact_remaining_difference",
    ),
    "development_policy_candidates.csv": (
        "stage",
        "dataset",
        "channel",
        "penalty_multiplier",
        "practical_effect_threshold",
        "block_length_rule",
        "support_threshold",
        "sequence_false_alert_rate",
        "family_28_rate",
        "family_50_rate",
        "family_64_rate",
        "n250_delta_error_0.30_recall",
        "n250_delta_error_0.45_recall",
        "n500_delta_error_0.30_recall",
        "n500_delta_error_0.45_recall",
        "passes_development_margin",
    ),
    "sequence_calibration.csv": (
        "dataset",
        "channel",
        "family_size_used_for_sequence_pool",
        "actual_primary_family",
        "minimum_n",
        "maximum_n",
        "joint_assignment_graph_simulation",
        "mean_shared_item_annotation_proportion",
        "successes",
        "trials",
        "estimate",
        "two_sided_lower_95",
        "two_sided_upper_95",
        "one_sided_upper_95",
        "gate_target",
        "gate_applies",
        "gate_pass",
    ),
    "familywise_calibration.csv": (
        "dataset",
        "channel",
        "family_size",
        "actual_primary_family",
        "joint_assignment_graph_simulation",
        "mean_shared_item_annotation_proportion",
        "successes",
        "trials",
        "estimate",
        "two_sided_lower_95",
        "two_sided_upper_95",
        "one_sided_upper_95",
        "mean_false_alert_count",
        "p95_false_alert_count",
        "maximum_false_alert_count",
        "gate_target",
        "gate_applies",
        "gate_pass",
    ),
    "dataset_union_calibration.csv": (
        "dataset",
        "family_size",
        "actual_primary_family",
        "joint_assignment_graph_simulation",
        "successes",
        "trials",
        "estimate",
        "two_sided_lower_95",
        "two_sided_upper_95",
        "one_sided_upper_95",
        "peer_family_events",
        "reference_family_events",
        "dataset_union_mean_false_alert_count",
        "dataset_union_p95_false_alert_count",
        "dataset_union_maximum_false_alert_count",
        "gate_target",
        "gate_applies",
        "gate_pass",
    ),
    "case_mix_sensitivity.csv": (
        "dataset",
        "channel",
        "scenario",
        "method",
        "replicates",
        "alert_probability",
        "common_support_probability",
        "minimum_segment_stratum_count_p10",
        "median_adjusted_to_unadjusted_effect_ratio",
        "adjustment_variables",
        "causal_identification_claim",
    ),
    "identification_checks.csv": (
        "dataset",
        "channel",
        "diagnostic",
        "replicates",
        "final_policy_alert_probability",
        "reversal_symmetry_match_probability",
        "permitted_evidence_label",
        "causal_coder_deterioration_claim",
    ),
    "stability_region_validation.csv": (
        "condition",
        "dataset",
        "channel",
        "labels",
        "shape",
        "effect",
        "location",
        "missing",
        "serial_rho",
        "n",
        "outer_simulated_panels",
        "inner_resampling_replications",
        "original_raw_alert_probability",
        "original_primary_alert_probability",
        "mean_resampling_support_among_raw_alerts",
        "stability_qualification_given_raw_alert",
        "support_near_threshold_probability_among_raw_alerts",
        "probability_resamples_support_primary_alert",
        "conditional_true_location_inclusion",
        "unconditional_joint_inclusion_probability",
        "median_normalized_region_width",
        "p90_normalized_region_width",
        "support_threshold",
        "block_length_rule",
        "bootstrap_non_detections_counted_in_support",
        "location_quantiles_conditioned_on_bootstrap_detection",
        "permitted_label",
    ),
    **{
        name: TRANSPORT_COLUMNS
        for name in (
            "transport_performance.csv",
            "assignment_graph_stress.csv",
            "label_distribution_stress.csv",
            "binary_reference_stress.csv",
            "change_location_stress.csv",
            "gradual_change_stress.csv",
            "timestamp_tie_stress.csv",
        )
    },
}

JSON_REQUIRED_KEYS = {
    "development_selection.json": {
        "selected_detectors",
        "complete_policy_selection",
        "locked_seeds_touched",
        "observational_temporal_outcomes_inspected",
    },
    "locked_primary.json": {
        "minimum_sequence_length",
        "channels",
        "stability_support_threshold",
        "block_length_rule",
        "locked_script_hashes",
        "development_input_hashes",
    },
}


def main() -> None:
    validated: list[dict[str, object]] = []
    for name, schema in CSV_SCHEMAS.items():
        path = ARTIFACT_DIR / name
        if not path.is_file():
            raise RuntimeError(f"required artifact is missing: {path}")
        frame = pd.read_csv(path)
        actual = tuple(frame.columns)
        if actual != schema:
            raise RuntimeError(f"schema mismatch for {name}: {actual}")
        if frame.empty:
            raise RuntimeError(f"required artifact has no rows: {name}")
        validated.append(
            {
                "path": str(path.relative_to(ROOT)),
                "rows": len(frame),
                "columns": len(frame.columns),
                "sha256": sha256_path(path),
            }
        )
    for name, required in JSON_REQUIRED_KEYS.items():
        path = ARTIFACT_DIR / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        missing = sorted(required - payload.keys())
        if missing:
            raise RuntimeError(f"required JSON keys missing from {name}: {missing}")
        validated.append(
            {
                "path": str(path.relative_to(ROOT)),
                "keys": len(payload),
                "sha256": sha256_path(path),
            }
        )
    write_json(
        OUTPUT,
        {
            "schema_version": "phase0b-artifact-validation-1",
            "status": "PASS",
            "validated_artifacts": sorted(validated, key=lambda item: str(item["path"])),
        },
    )


if __name__ == "__main__":
    main()
