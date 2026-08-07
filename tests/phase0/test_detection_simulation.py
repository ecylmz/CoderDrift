"""Determinism and regression tests for simulation and PELT detection."""

import numpy as np

from coderdrift.phase0.detection import DetectionConfig, detect_pelt, minimum_segment_length
from coderdrift.phase0.simulation import SimulationSpec, simulate_panel


def test_simulation_is_deterministic_and_separate_from_detector() -> None:
    spec = SimulationSpec("S1", n=100, seed=123)
    first = simulate_panel(spec)
    second = simulate_panel(spec)
    np.testing.assert_array_equal(first.labels, second.labels)
    np.testing.assert_array_equal(first.reference, second.reference)
    assert first.changed_coders == (0,)
    assert first.change_index == 50
    assert first.categories == 4


def test_pelt_known_step_regression() -> None:
    values = np.r_[np.zeros(50), np.ones(50)]
    result = detect_pelt(values, DetectionConfig(penalty_multiplier=1.0, effect_threshold=0.2))
    assert result.alert
    assert result.location == 50
    assert result.effect == 1.0
    assert result.minimum_segment == 20


def test_minimum_segment_rule() -> None:
    assert minimum_segment_length(50) == 20
    assert minimum_segment_length(100) == 20
    assert minimum_segment_length(250) == 25
