"""Disjoint-seed validation and fail-closed immutable profile locking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scipy.stats import beta

from coderdrift.calibration.development import _seed, evaluate_candidate, simulate_sequence
from coderdrift.calibration.profile import CalibrationProfile, write_locked_profile
from coderdrift.config import CalibrationConfig
from coderdrift.temporal.pelt import detect


def one_sided_upper(successes: int, trials: int, confidence: float = 0.95) -> float:
    if successes == trials:
        return 1.0
    return float(beta.ppf(confidence, successes + 1, trials - successes))


def lock_profile(calibration_run: Path) -> Path:
    config = CalibrationConfig.model_validate_json(
        (calibration_run / "calibration_config.json").read_text(encoding="utf-8")
    )
    selection: dict[str, Any] = json.loads(
        (calibration_run / "selection.json").read_text(encoding="utf-8")
    )
    if selection.get("status") != "SELECTED_FOR_LOCKED_VALIDATION":
        raise RuntimeError("development calibration did not select a lock candidate")
    penalty = float(selection["penalty_multiplier"])
    locked = evaluate_candidate(
        config,
        penalty=penalty,
        replicates=config.locked_replicates,
        seed_base=config.locked_seed_namespace,
    )
    family_successes = 0
    sequence_successes = 0
    sequence_trials = config.locked_replicates * config.family_size
    for study in range(config.locked_replicates):
        any_alert = False
        for member in range(config.family_size):
            sequence = simulate_sequence(
                n=config.minimum_sequence_length,
                baseline=config.baseline_probability,
                effect=0.0,
                seed=_seed(config.locked_seed_namespace, 99, study, member),
                changed=False,
            )
            alert = detect(
                sequence,
                penalty_multiplier=penalty,
                practical_effect_threshold=config.practical_effect_threshold,
            ).alert
            sequence_successes += int(alert)
            any_alert |= alert
        family_successes += int(any_alert)
    validation = {
        **locked,
        "sequence_alerts": sequence_successes,
        "sequence_trials": sequence_trials,
        "sequence_one_sided_upper_95": one_sided_upper(sequence_successes, sequence_trials),
        "family_alerts": family_successes,
        "family_trials": config.locked_replicates,
        "family_one_sided_upper_95": one_sided_upper(family_successes, config.locked_replicates),
    }
    recall_values = [value for key, value in locked.items() if key.endswith("_recall")]
    gate_pass = (
        validation["sequence_one_sided_upper_95"] <= config.sequence_false_alert_target
        and validation["family_one_sided_upper_95"] <= config.family_false_alert_target
        and min(recall_values) >= 0.80
    )
    validation["gate_pass"] = gate_pass
    (calibration_run / "locked_validation.json").write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not gate_pass:
        raise RuntimeError("locked validation failed; claims must narrow without retuning")
    profile = CalibrationProfile(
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
        inner_replicates=250,
        development_seed_namespace=config.development_seed_namespace,
        locked_seed_namespace=config.locked_seed_namespace,
        validated_effect_domain=f"observed metric changes {config.observed_effects}",
        validated_change_shape="single abrupt midpoint change",
        validated_location_domain="midpoint only",
        sequence_false_alert_bound=config.sequence_false_alert_target,
        family_false_alert_bound=config.family_false_alert_target,
        dataset_union_false_alert_bound=None,
        validation_artifact_hashes={"locked_validation": "locked_validation.json"},
        known_limitations=(
            "generic demonstration profile valid only for its declared independent "
            "Bernoulli design",
            "gradual, boundary, off-grid, dependent, and multi-change processes are unsupported",
        ),
    )
    return write_locked_profile(profile, calibration_run / f"{config.profile_id}.json")
