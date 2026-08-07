"""Temporal-order falsification and algorithmic-symmetry transformations."""

from __future__ import annotations

import numpy as np


def restricted_within_stratum_permutation(
    values: np.ndarray, strata: np.ndarray, *, seed: int
) -> np.ndarray:
    """Disrupt long-range order while preserving values inside predefined item strata."""
    sequence = np.asarray(values, dtype=float)
    strata_array = np.asarray(strata)
    if sequence.shape != strata_array.shape:
        raise ValueError("values and strata must have identical shapes")
    rng = np.random.default_rng(seed)
    output = sequence.copy()
    for stratum in np.unique(strata_array):
        indices = np.flatnonzero(strata_array == stratum)
        output[indices] = rng.permutation(sequence[indices])
    return output


def block_permutation(values: np.ndarray, *, block_length: int, seed: int) -> np.ndarray:
    """Permute intact non-overlapping blocks to disrupt long-range position."""
    sequence = np.asarray(values, dtype=float)
    if not 1 <= block_length <= len(sequence):
        raise ValueError("block_length must lie between one and sequence length")
    blocks = [
        sequence[start : start + block_length] for start in range(0, len(sequence), block_length)
    ]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[index] for index in order])


def circular_shift(values: np.ndarray, *, offset: int) -> np.ndarray:
    """Rotate a sequence without altering local adjacency."""
    sequence = np.asarray(values, dtype=float)
    if not sequence.size:
        raise ValueError("values cannot be empty")
    return np.roll(sequence, offset % len(sequence))


def pseudo_time(values: np.ndarray, *, seed: int) -> np.ndarray:
    """Assign independently generated pseudo-time by a complete permutation."""
    sequence = np.asarray(values, dtype=float)
    return np.random.default_rng(seed).permutation(sequence)


def reverse_sequence(values: np.ndarray) -> np.ndarray:
    """Reverse only for the time-symmetry diagnostic, not substantive falsification."""
    return np.asarray(values, dtype=float)[::-1].copy()
