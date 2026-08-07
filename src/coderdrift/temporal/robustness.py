"""Prespecified falsification transformations; reversal is symmetry-only."""

from __future__ import annotations

import numpy as np

from coderdrift.phase0.resampling import moving_block_sample


def restricted_permutation(values: np.ndarray, strata: np.ndarray, *, seed: int) -> np.ndarray:
    sequence = np.asarray(values, dtype=float)
    strata_array = np.asarray(strata)
    if sequence.shape != strata_array.shape:
        raise ValueError("values and strata must have identical shapes")
    rng = np.random.default_rng(seed)
    output = sequence.copy()
    for stratum in np.unique(strata_array):
        indices = np.flatnonzero(strata_array == stratum)
        output[indices] = rng.permutation(output[indices])
    return output


def block_permutation(values: np.ndarray, *, block_length: int, seed: int) -> np.ndarray:
    sequence = np.asarray(values, dtype=float)
    if not 1 <= block_length <= len(sequence):
        raise ValueError("block_length must lie within the sequence")
    blocks = [
        sequence[start : start + block_length] for start in range(0, len(sequence), block_length)
    ]
    rng = np.random.default_rng(seed)
    return np.concatenate([blocks[index] for index in rng.permutation(len(blocks))])


def circular_shift(values: np.ndarray, *, offset: int) -> np.ndarray:
    sequence = np.asarray(values, dtype=float)
    if len(sequence) == 0:
        raise ValueError("values cannot be empty")
    return np.roll(sequence, offset % len(sequence))


def pseudo_time(values: np.ndarray, *, seed: int) -> np.ndarray:
    sequence = np.asarray(values, dtype=float)
    return np.random.default_rng(seed).permutation(sequence)


def reversal(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float)[::-1].copy()


def ordered_block_resample(values: np.ndarray, *, block_length: int, seed: int) -> np.ndarray:
    return moving_block_sample(
        np.asarray(values, dtype=float),
        block_length=block_length,
        rng=np.random.default_rng(seed),
        circular=True,
    )
