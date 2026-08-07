"""Transport-generator tests for the Phase 0B design stresses."""

import numpy as np
import pytest

from coderdrift.phase0.detection import DetectionConfig, detect_pelt
from coderdrift.phase0b.family_simulation import simulate_stable_family
from coderdrift.phase0b.simulation import TransportSpec, simulate_sequence


def test_off_grid_breakpoint_is_detectable() -> None:
    panel = simulate_sequence(
        TransportSpec(
            "balanced",
            n=250,
            seed=18,
            change_shape="abrupt",
            change_fraction=0.41,
            delta_error=0.45,
        )
    )
    result = detect_pelt(panel.reference, DetectionConfig(0.06, 0.04))
    assert result.alert
    assert result.location is not None
    assert abs(result.location - panel.change_index) / 250 <= 0.1


@pytest.mark.parametrize("missing_rate", [0.0, 0.1, 0.3])
def test_sparse_overlap_and_missingness_remain_finite(missing_rate: float) -> None:
    panel = simulate_sequence(
        TransportSpec(
            "multipref",
            n=250,
            seed=70,
            label_distribution="multipref_harmless",
            missing_rate=missing_rate,
        )
    )
    assert panel.peer.shape == (250,)
    assert np.isfinite(panel.peer).all()
    assert np.all(panel.peer_counts == 3)
    assert panel.unique_peer_identities > 3
    assert panel.peer_identity_switches > 0


def test_binary_reference_mapping_and_unequal_workloads() -> None:
    for n in (250, 307, 1795):
        panel = simulate_sequence(
            TransportSpec("webcrowd25k", n=n, seed=n, label_distribution="webcrowd25k")
        )
        assert set(np.unique(panel.reference)) <= {0.0, 1.0}
        assert len(panel.peer) == n
        assert 1 <= panel.peer_counts.min() <= panel.peer_counts.max() <= 6


def test_binary_reference_change_uses_the_published_collapse() -> None:
    panel = simulate_sequence(
        TransportSpec(
            "webcrowd25k",
            n=10_000,
            seed=123,
            change_shape="abrupt",
            delta_error=0.30,
            label_distribution="webcrowd25k",
        )
    )
    before = panel.reference[: panel.change_index].mean()
    after = panel.reference[panel.change_index :].mean()
    assert after - before > 0.20


def test_timestamp_tie_randomization_is_deterministic_by_seed() -> None:
    spec = TransportSpec(
        "webcrowd25k",
        n=250,
        seed=92,
        label_distribution="webcrowd25k",
        tie_rate=0.2,
        tie_rule="random_within_second",
    )
    first = simulate_sequence(spec)
    second = simulate_sequence(spec)
    np.testing.assert_array_equal(first.peer, second.peer)
    assert len(np.unique(first.tie_groups)) < 250

    alternative = simulate_sequence(
        TransportSpec(
            "webcrowd25k",
            n=250,
            seed=92,
            label_distribution="webcrowd25k",
            tie_rate=0.2,
            tie_rule="random_within_second",
            tie_resolution_seed=999,
        )
    )
    assert sorted(alternative.peer.tolist()) == sorted(first.peer.tolist())
    assert not np.array_equal(alternative.peer, first.peer)


def test_joint_family_preserves_unequal_workloads_and_shared_overlap() -> None:
    panel = simulate_stable_family(
        dataset="webcrowd25k",
        workloads=[40, 47, 63, 81],
        entry_exit_windows=[[0.0, 0.5], [0.1, 0.8], [0.3, 1.0], [0.0, 1.0]],
        seed=733,
        label_distribution="webcrowd25k",
        missing_rate=0.3,
    )
    assert tuple(map(len, panel.peer_sequences)) == (40, 47, 63, 81)
    assert tuple(map(len, panel.reference_sequences)) == (40, 47, 63, 81)
    assert panel.shared_item_proportion > 0.9
    assert set(np.unique(np.concatenate(panel.reference_sequences))) <= {0.0, 1.0}
    assert all(np.isfinite(values).all() for values in panel.peer_sequences)
