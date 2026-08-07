"""Tests for inferentially distinct resampling and order diagnostics."""

import numpy as np
import pandas as pd

from coderdrift.phase0.falsification import (
    block_permutation,
    circular_shift,
    restricted_within_stratum_permutation,
    reverse_sequence,
)
from coderdrift.phase0.resampling import item_cluster_bootstrap, moving_block_sample


def test_item_cluster_bootstrap_keeps_coder_item_bundles() -> None:
    frame = pd.DataFrame(
        {
            "item_id": ["i1", "i1", "i2", "i2"],
            "coder_id": ["a", "b", "a", "b"],
            "label": [0, 1, 1, 1],
        }
    )

    def minimum_cluster_size(sample: pd.DataFrame) -> float:
        return float(sample.groupby("item_id")["coder_id"].nunique().min())

    estimates = item_cluster_bootstrap(frame, minimum_cluster_size, replicates=20, seed=7)
    np.testing.assert_array_equal(estimates, np.full(20, 2.0))


def test_order_transforms_preserve_values_and_local_blocks_as_declared() -> None:
    values = np.arange(12, dtype=float)
    shifted = circular_shift(values, offset=3)
    np.testing.assert_array_equal(np.sort(shifted), values)
    np.testing.assert_array_equal(reverse_sequence(reverse_sequence(values)), values)
    permuted = restricted_within_stratum_permutation(values, np.repeat([0, 1], 6), seed=4)
    np.testing.assert_array_equal(np.sort(permuted[:6]), values[:6])
    np.testing.assert_array_equal(np.sort(permuted[6:]), values[6:])
    blocked = block_permutation(values, block_length=3, seed=2)
    assert all(
        np.diff(blocked[index : index + 3]).tolist() == [1.0, 1.0] for index in range(0, 12, 3)
    )


def test_moving_block_sample_is_deterministic() -> None:
    values = np.arange(20, dtype=float)
    first = moving_block_sample(values, block_length=4, rng=np.random.default_rng(9))
    second = moving_block_sample(values, block_length=4, rng=np.random.default_rng(9))
    np.testing.assert_array_equal(first, second)
