"""Regression tests for the complete policy and Monte Carlo gate calculations."""

import json

import numpy as np
import pytest

from coderdrift.phase0b.integrity import verify_locked_inputs
from coderdrift.phase0b.policy import (
    apply_primary_policy,
    block_length_for,
    load_policy,
    validate_disjoint_seed_namespaces,
)
from coderdrift.phase0b.statistics import binomial_bounds, dataset_union


def complete_payload() -> dict[str, object]:
    channel = {"penalty_multiplier": 0.06, "practical_effect_threshold": 0.04}
    return {
        "minimum_sequence_length": 250,
        "minimum_segment_rule": "max_20_ceil_0.10n",
        "candidate_jump_rule": "max_1_floor_n_over_50",
        "stability_support_threshold": 0.7,
        "stability_replicates": 250,
        "stability_interval_mass": 0.9,
        "block_length_rule": "cube_root_bounded",
        "channels": {
            "multipref_peer": channel,
            "webcrowd25k_peer": channel,
            "webcrowd25k_reference": channel,
        },
        "primary_dimension": "overall",
        "multipref_family_size": 64,
        "webcrowd25k_family_size": 28,
        "family_stress_sizes": [28, 50, 64],
        "multipref_family_definition": "overall peer family",
        "webcrowd25k_peer_family_definition": "ordinal peer family",
        "webcrowd25k_reference_family_definition": "binary reference family",
        "dataset_union_policy": "paired union",
        "secondary_analysis_policy": "all other analyses secondary",
    }


def test_one_sided_bound_and_dataset_union() -> None:
    bounds = binomial_bounds(0, 5000)
    assert bounds.one_sided_upper_95 == pytest.approx(0.000599, rel=0.01)
    assert binomial_bounds(5000, 5000).one_sided_upper_95 == 1
    union = dataset_union(np.array([False, True, False]), np.array([False, False, True]))
    np.testing.assert_array_equal(union, [False, True, True])
    with pytest.raises(ValueError, match="same-length"):
        dataset_union(np.array([True]), np.array([True, False]))


def test_development_and_locked_seed_namespaces_are_disjoint() -> None:
    bases = {
        "development": 1_000_000_210_000_000_000,
        "locked": 2_000_000_410_000_000_000,
        "resampling": 3_000_000_610_000_000_000,
    }
    assert validate_disjoint_seed_namespaces(bases) == {
        "development": 1,
        "locked": 2,
        "resampling": 3,
    }
    bases["development"] = 2_000_000_210_000_000_000
    with pytest.raises(ValueError, match="disjoint"):
        validate_disjoint_seed_namespaces(bases)


@pytest.mark.parametrize("n", [250, 500])
def test_block_rules_are_bounded(n: int) -> None:
    minimum = max(20, round(0.1 * n))
    for rule in ("fixed_10", "cube_root_bounded", "square_root_bounded"):
        value = block_length_for(n, minimum, rule)  # type: ignore[arg-type]
        assert 5 <= value <= minimum // 2


def test_policy_requires_every_primary_field(tmp_path: pytest.TempPathFactory) -> None:
    payload = complete_payload()
    path = tmp_path / "policy.json"  # type: ignore[operator]
    path.write_text(json.dumps(payload), encoding="utf-8")
    policy = load_policy(path)
    assert policy.family_stress_sizes == (28, 50, 64)
    del payload["dataset_union_policy"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields"):
        load_policy(path)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [("multipref_family_size", 63), ("webcrowd25k_family_size", 29)],
)
def test_actual_family_sizes_64_and_28_are_enforced(
    tmp_path: pytest.TempPathFactory, field: str, invalid: int
) -> None:
    payload = complete_payload()
    payload[field] = invalid
    path = tmp_path / f"invalid-{field}.json"  # type: ignore[operator]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="actual primary family sizes"):
        load_policy(path)


def test_stress_family_sizes_28_50_and_64_are_enforced(
    tmp_path: pytest.TempPathFactory,
) -> None:
    payload = complete_payload()
    payload["family_stress_sizes"] = [28, 64]
    path = tmp_path / "invalid-stress-sizes.json"  # type: ignore[operator]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="28, 50, and 64"):
        load_policy(path)


def test_stability_support_and_deterministic_rerun(tmp_path: pytest.TempPathFactory) -> None:
    path = tmp_path / "policy.json"  # type: ignore[operator]
    path.write_text(json.dumps(complete_payload()), encoding="utf-8")
    policy = load_policy(path)
    sequence = np.r_[np.zeros(125), np.ones(125)]
    first = apply_primary_policy(
        sequence,
        policy,
        dataset="multipref",
        channel="peer",
        support_seed=44,
        stability_replicates=30,
    )
    second = apply_primary_policy(
        sequence,
        policy,
        dataset="multipref",
        channel="peer",
        support_seed=44,
        stability_replicates=30,
    )
    assert first == second
    assert first.final_alert
    assert first.support_probability >= policy.stability_support_threshold
    ineligible = apply_primary_policy(
        np.r_[np.zeros(50), np.ones(50)],
        policy,
        dataset="multipref",
        channel="peer",
        support_seed=44,
    )
    assert not ineligible.eligible


def test_lock_integrity_fails_on_changed_input(tmp_path: pytest.TempPathFactory) -> None:
    root = tmp_path  # type: ignore[assignment]
    source = root / "source.py"  # type: ignore[operator]
    source.write_text("one\n", encoding="utf-8")
    import hashlib

    settings = {"locked_script_hashes": {"source.py": hashlib.sha256(b"one\n").hexdigest()}}
    verify_locked_inputs(settings, root)  # type: ignore[arg-type]
    source.write_text("two\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        verify_locked_inputs(settings, root)  # type: ignore[arg-type]
