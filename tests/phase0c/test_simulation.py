"""Regression tests for corrected Phase 0C balanced generators and effect scales."""

import numpy as np
import pytest

from coderdrift.phase0c.simulation import (
    observed_metric_delta,
    simulate_balanced_peer_panel,
    simulate_corrected_binary_reference_panel,
)


@pytest.mark.parametrize("effect", [0.30, 0.45])
def test_exact_binary_target_error_change_generation(effect: float) -> None:
    panel = simulate_corrected_binary_reference_panel(
        n=200_000,
        seed=500 + round(effect * 100),
        latent_delta_error=effect,
        scenario="target_change",
    )
    change = panel.change_index
    realized = float(panel.target_errors[change:].mean() - panel.target_errors[:change].mean())
    assert (
        panel.target_post_error_probability - panel.target_pre_error_probability
        == pytest.approx(effect)
    )
    assert realized == pytest.approx(effect, abs=0.01)


def test_target_and_reference_changes_are_separate() -> None:
    target_change = simulate_corrected_binary_reference_panel(
        n=200_000,
        seed=611,
        latent_delta_error=0.30,
        scenario="target_change",
    )
    reference_change = simulate_corrected_binary_reference_panel(
        n=200_000,
        seed=612,
        latent_delta_error=0.30,
        scenario="reference_change",
    )
    location = target_change.change_index
    assert target_change.reference_errors is not None
    assert reference_change.reference_errors is not None
    assert float(
        target_change.reference_errors[location:].mean()
        - target_change.reference_errors[:location].mean()
    ) == pytest.approx(0.0, abs=0.01)
    assert float(
        reference_change.target_errors[location:].mean()
        - reference_change.target_errors[:location].mean()
    ) == pytest.approx(0.0, abs=0.01)
    assert float(
        reference_change.reference_errors[location:].mean()
        - reference_change.reference_errors[:location].mean()
    ) == pytest.approx(0.30, abs=0.01)


def test_binary_disagreement_is_actual_xor_detector_input() -> None:
    panel = simulate_corrected_binary_reference_panel(
        n=500,
        seed=77,
        latent_delta_error=0.30,
        scenario="target_change",
    )
    assert panel.reference_errors is not None
    expected = np.logical_xor(panel.target_errors, panel.reference_errors).astype(float)
    np.testing.assert_array_equal(panel.target_metric, expected)
    assert set(np.unique(panel.target_metric)) <= {0.0, 1.0}


def test_observed_metric_delta_calculation() -> None:
    sequence = np.asarray([0.0, 0.0, 1.0, 0.0])
    assert observed_metric_delta(sequence, 2) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="internal change"):
        observed_metric_delta(sequence, 4)


def test_balanced_peer_simulation_is_deterministic() -> None:
    first = simulate_balanced_peer_panel(n=250, seed=98, latent_delta_error=0.30)
    second = simulate_balanced_peer_panel(n=250, seed=98, latent_delta_error=0.30)
    np.testing.assert_array_equal(first.metrics, second.metrics)
    np.testing.assert_array_equal(first.target_errors, second.target_errors)
    assert first.assignment_complete
    np.testing.assert_array_equal(first.peer_depth, np.full(250, 4))


def test_balanced_binary_reference_simulation_is_deterministic() -> None:
    first = simulate_corrected_binary_reference_panel(
        n=500, seed=99, latent_delta_error=0.45, scenario="target_change"
    )
    second = simulate_corrected_binary_reference_panel(
        n=500, seed=99, latent_delta_error=0.45, scenario="target_change"
    )
    np.testing.assert_array_equal(first.metrics, second.metrics)
    np.testing.assert_array_equal(first.reference_errors, second.reference_errors)
