from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from coderdrift.adjustment import stratified_standardization
from coderdrift.calibration.development import calibrate
from coderdrift.calibration.locking import lock_profile, one_sided_upper
from coderdrift.calibration.multiplicity import dataset_union, summarize_alert_matrix
from coderdrift.calibration.profile import CalibrationProfile, write_locked_profile
from coderdrift.config import CalibrationConfig
from coderdrift.temporal.robustness import (
    block_permutation,
    circular_shift,
    pseudo_time,
    restricted_permutation,
    reversal,
)
from coderdrift.temporal.support import bounded_cube_root, stability_region


def test_falsification_transformations_are_deterministic() -> None:
    values = np.arange(12, dtype=float)
    strata = np.repeat(["a", "b", "c"], 4)
    assert np.array_equal(
        restricted_permutation(values, strata, seed=7),
        restricted_permutation(values, strata, seed=7),
    )
    assert np.array_equal(
        block_permutation(values, block_length=3, seed=8),
        block_permutation(values, block_length=3, seed=8),
    )
    assert np.array_equal(pseudo_time(values, seed=9), pseudo_time(values, seed=9))
    assert np.array_equal(circular_shift(values, offset=2), np.roll(values, 2))
    assert np.array_equal(reversal(values), values[::-1])


def test_multiplicity_summaries_and_union_are_explicit() -> None:
    alerts = np.array([[False, False], [True, False], [True, True]])
    summary = summarize_alert_matrix(alerts)
    assert summary.trials == 3
    assert summary.probability_any == pytest.approx(2 / 3)
    assert summary.mean_count == 1.0
    assert summary.maximum_count == 2
    np.testing.assert_array_equal(
        dataset_union(np.array([False, True]), np.array([True, False])),
        [True, True],
    )

    for invalid in (np.array([]), np.array([True, False])):
        with pytest.raises(ValueError, match="non-empty"):
            summarize_alert_matrix(invalid)
    with pytest.raises(ValueError, match="identical shapes"):
        dataset_union(np.array([True]), np.array([True, False]))


def test_temporal_support_bounds_and_validation() -> None:
    assert bounded_cube_root(1) == 5
    assert bounded_cube_root(125) == 5
    assert bounded_cube_root(1000) == 10
    with pytest.raises(ValueError, match="replicates"):
        stability_region(
            np.zeros(40),
            penalty_multiplier=0.10,
            practical_effect_threshold=0.04,
            replicates=0,
            seed=7,
        )
    region = stability_region(
        np.r_[np.zeros(30), np.ones(30)],
        penalty_multiplier=0.01,
        practical_effect_threshold=0.04,
        replicates=5,
        seed=7,
    )
    assert region.support_probability >= 0


def test_falsification_transformations_reject_invalid_shapes() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        restricted_permutation(np.arange(3), np.arange(2), seed=1)
    with pytest.raises(ValueError, match="block_length"):
        block_permutation(np.arange(3), block_length=0, seed=1)
    with pytest.raises(ValueError, match="cannot be empty"):
        circular_shift(np.array([]), offset=1)


def test_stratified_standardization_requires_common_support() -> None:
    values = np.asarray([0.1, 0.4, 0.2, 0.6])
    strata = np.asarray(["easy", "hard", "easy", "hard"])
    periods = np.asarray(["pre", "pre", "post", "post"])
    result = stratified_standardization(values, strata, periods)
    assert list(result["period"]) == ["post", "pre"]
    assert set(result["common_strata"]) == {2}
    with pytest.raises(ValueError, match="no common"):
        stratified_standardization(
            values[:2], np.asarray(["easy", "hard"]), np.asarray(["pre", "post"])
        )


def test_one_sided_upper_handles_zero_events() -> None:
    assert 0 < one_sided_upper(0, 5000) < 0.001
    assert one_sided_upper(10, 10) == 1.0


def test_locked_profile_is_write_once(tmp_path: Path) -> None:
    source = Path("profiles/multipref_overall_peer.json")
    profile = CalibrationProfile.model_validate_json(source.read_text(encoding="utf-8"))
    destination = tmp_path / "profile.json"
    write_locked_profile(profile, destination)
    write_locked_profile(profile, destination)
    changed = profile.model_copy(update={"penalty_multiplier": 0.2})
    with pytest.raises(FileExistsError, match="different content"):
        write_locked_profile(changed, destination)


def test_calibration_uses_disjoint_locked_validation(tmp_path: Path) -> None:
    config = CalibrationConfig(
        profile_id="fixture_profile",
        profile_version="1.0.0",
        dataset_role="fixture",
        label_type="nominal",
        evidence_channel="peer",
        metric="binary disagreement",
        minimum_sequence_length=100,
        family_size=2,
        penalty_candidates=(0.20, 0.30, 0.40),
        practical_effect_threshold=0.04,
        support_threshold=0.60,
        development_replicates=60,
        locked_replicates=100,
        baseline_probability=0.10,
        observed_effects=(0.35,),
        development_seed_namespace=1100000000000000000,
        locked_seed_namespace=2200000000000000000,
        output_dir=tmp_path,
    )
    calibrate(config)
    profile_path = lock_profile(tmp_path)
    profile = CalibrationProfile.model_validate_json(profile_path.read_text(encoding="utf-8"))
    assert profile.profile_id == "fixture_profile"
    assert profile.development_seed_namespace != profile.locked_seed_namespace
