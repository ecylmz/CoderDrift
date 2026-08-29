from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

import coderdrift.calibration.locking as locking
from coderdrift.calibration.development import calibrate
from coderdrift.calibration.locking import lock_profile
from coderdrift.calibration.profile import CalibrationProfile
from coderdrift.config import (
    AssignmentSimulationConfig,
    AuditConfig,
    CalibrationConfig,
    CalibrationScenarioConfig,
    CompositionSimulationConfig,
    DependenceSimulationConfig,
    HeterogeneitySimulationConfig,
    MissingnessSimulationConfig,
    SimulationDesignConfig,
)
from coderdrift.eligibility import evaluate_eligibility
from coderdrift.simulation.generator import deterministic_seed, simulate_family


def explicit_design() -> SimulationDesignConfig:
    return SimulationDesignConfig(
        sequence_lengths=(120,),
        baseline_error_probability=0.10,
        label_probabilities=(0.55, 0.45),
        assignment=AssignmentSimulationConfig(
            structure="rotating_overlap",
            mean_peer_count=2,
            peer_pool_size=5,
            overlap_probability=0.75,
            late_overlap_probability=0.75,
        ),
        missingness=MissingnessSimulationConfig(
            structure="mcar", probability=0.02, late_probability=0.02
        ),
        heterogeneity=HeterogeneitySimulationConfig(
            item_difficulty_sd=0.02,
            target_coder_sd=0.01,
            peer_coder_sd=0.02,
        ),
        dependence=DependenceSimulationConfig(
            structure="local_block", rho=0.20, block_length=4
        ),
        composition=CompositionSimulationConfig(
            item_composition="stable", coder_composition="stable"
        ),
    )


def explicit_config(output: Path, *, profile_id: str = "custom_fixture") -> CalibrationConfig:
    return CalibrationConfig(
        profile_id=profile_id,
        profile_version="1.1.0",
        dataset_role="custom_fixture",
        label_type="nominal",
        evidence_channel="peer",
        metric="nominal peer disagreement",
        assignment_design="rotating partial overlap",
        minimum_sequence_length=100,
        family_size=1,
        penalty_candidates=(0.20,),
        practical_effect_threshold=0.02,
        support_threshold=0.50,
        development_replicates=50,
        locked_replicates=100,
        family_false_alert_target=0.80,
        sequence_false_alert_target=0.80,
        development_seed_namespace=7100000000000000000,
        locked_seed_namespace=7200000000000000000,
        output_dir=output,
        simulation_design=explicit_design(),
        validation_scenarios=(
            CalibrationScenarioConfig(
                scenario_id="stable", sequence_length=120, change_shape="stable"
            ),
            CalibrationScenarioConfig(
                scenario_id="changed",
                sequence_length=120,
                change_shape="abrupt",
                change_locations=(0.5,),
                effect_size=0.45,
            ),
        ),
        minimum_recall=0.10,
        support_replicates=10,
    )


def test_design_config_rejects_dead_or_inconsistent_fields() -> None:
    with pytest.raises(ValidationError, match="different early and late overlap"):
        AssignmentSimulationConfig(
            structure="changing_overlap",
            mean_peer_count=2,
            peer_pool_size=4,
            overlap_probability=0.50,
            late_overlap_probability=0.50,
        )
    seed_payload = explicit_config(Path("unused")).model_dump()
    seed_payload["locked_seed_namespace"] = 7100000000000000000
    with pytest.raises(ValidationError, match="disjoint"):
        CalibrationConfig.model_validate(seed_payload)
    with pytest.raises(ValidationError, match="require at least two locations"):
        CalibrationScenarioConfig(
            scenario_id="bad_multiple",
            sequence_length=120,
            change_shape="multiple",
            change_locations=(0.5,),
            effect_size=0.30,
        )


def test_design_generator_is_deterministic_and_uses_declared_structure() -> None:
    scenario = CalibrationScenarioConfig(
        scenario_id="off_centre",
        sequence_length=120,
        change_shape="abrupt",
        change_locations=(0.25,),
        effect_size=0.30,
    )
    first = simulate_family(
        design=explicit_design(),
        scenario=scenario,
        evidence_channel="peer",
        label_type="nominal",
        family_size=3,
        seed=deterministic_seed(7300000000000000000, "fixture"),
    )
    second = simulate_family(
        design=explicit_design(),
        scenario=scenario,
        evidence_channel="peer",
        label_type="nominal",
        family_size=3,
        seed=deterministic_seed(7300000000000000000, "fixture"),
    )
    assert len(first) == 3
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.values, right.values)
        assert left.metadata() == right.metadata()
        assert left.dependence_structure == "local_block"
        assert left.assignment_structure == "rotating_overlap"
        assert left.missingness_structure == "mcar"
        assert left.observed_length <= left.requested_length


def test_custom_profile_requires_exact_declared_design() -> None:
    profile = CalibrationProfile.model_validate(
        {
            **json.loads(Path("profiles/multipref_overall_peer.json").read_text()),
            "profile_id": "custom_fixture",
            "dataset_role": "custom_fixture",
            "label_type": "nominal",
            "label_order": None,
            "primary_dimension": "overall",
            "minimum_sequence_length": 100,
            "family_size": 1,
            "calibrated_null_dgp": explicit_design().model_dump(mode="json"),
        }
    )
    base = {
        "data": "unused.parquet",
        "dataset_role": "custom_fixture",
        "label_type": "nominal",
        "dimension": "overall",
        "evidence_channel": "peer",
        "requested_mode": "primary",
        "profile_id": "custom_fixture",
        "family_size": 1,
    }
    missing = AuditConfig.model_validate(base)
    rejected = evaluate_eligibility(coder_id="c1", n=120, config=missing, profile=profile)
    assert rejected.permitted_mode == "exploratory"
    assert "declared simulation design" in rejected.downgrade_reason

    matching = AuditConfig.model_validate({**base, "simulation_design": explicit_design()})
    accepted = evaluate_eligibility(coder_id="c1", n=120, config=matching, profile=profile)
    assert accepted.permitted_mode == "primary"
    assert accepted.profile_compatible


def test_locked_failure_retains_provenance_and_emits_no_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = explicit_config(tmp_path)
    (tmp_path / "calibration_config.json").write_text(
        config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (tmp_path / "development_manifest.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "selection.json").write_text(
        json.dumps(
            {
                "status": "SELECTED_FOR_LOCKED_VALIDATION",
                "penalty_multiplier": 0.20,
                "development_seed_namespace": config.development_seed_namespace,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records: list[dict[str, object]] = []
    for scenario_id, changed in (("stable", False), ("changed", True)):
        for replicate in range(100):
            alert = not changed or replicate < 95
            records.append(
                {
                    "scenario_id": scenario_id,
                    "replicate": replicate,
                    "family_member": 0,
                    "eligible_sequence": True,
                    "raw_alert": alert,
                    "support_qualified_alert": alert,
                    "support_probability": 1.0 if alert else 0.0,
                    "nearest_true_change_normalized_error": 0.0 if changed and alert else np.nan,
                    "observed_metric_change": 0.0 if not changed else 0.45,
                    "availability_rate": 1.0,
                    "failure_or_no_detection": not alert,
                }
            )
    monkeypatch.setattr(
        locking,
        "_locked_replicates",
        lambda *_args, **_kwargs: pd.DataFrame(records),
    )

    with pytest.raises(RuntimeError, match="without retuning"):
        lock_profile(tmp_path)
    validation = json.loads((tmp_path / "locked_validation.json").read_text())
    manifest = json.loads((tmp_path / "locked_manifest.json").read_text())
    assert not validation["gate_pass"]
    assert not validation["automatic_retuning"]
    assert not manifest["development_seed_namespace_used"]
    assert manifest["artifact_hashes"]
    assert not (tmp_path / "custom_fixture.json").exists()


def test_explicit_custom_calibration_end_to_end_and_profile_provenance(tmp_path: Path) -> None:
    config = explicit_config(tmp_path)
    calibrate(config)
    profile_path = lock_profile(tmp_path)
    profile = CalibrationProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    assert profile.profile_id == "custom_fixture"
    assert profile.calibrated_null_dgp == explicit_design().model_dump(mode="json")
    assert profile.validated_change_shapes == ("abrupt",)
    assert profile.artifact_provenance is not None
    assert profile.artifact_provenance["automatic_retuning"] is False
    assert profile.validation_artifact_hashes
    assert len(profile.sha256) == 64
