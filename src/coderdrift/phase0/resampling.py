"""Separate static-cluster and ordered breakpoint resampling prototypes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from coderdrift.phase0.detection import DetectionConfig, detect_pelt


@dataclass(frozen=True)
class StabilityRegion:
    """Empirical breakpoint support summary; deliberately not called a confidence interval."""

    lower: float | None
    upper: float | None
    support_probability: float
    detected_locations: tuple[int, ...]


def item_cluster_bootstrap(
    frame: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    *,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Resample items and retain every coder row attached to each sampled item."""
    if "item_id" not in frame:
        raise ValueError("item_id is required for item-cluster bootstrap")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    groups = [group.copy() for _, group in frame.groupby("item_id", sort=False)]
    if not groups:
        raise ValueError("frame cannot be empty")
    rng = np.random.default_rng(seed)
    estimates = np.empty(replicates)
    for replicate in range(replicates):
        selected = rng.integers(0, len(groups), size=len(groups))
        sampled_parts: list[pd.DataFrame] = []
        for draw, group_index in enumerate(selected):
            cluster = groups[int(group_index)].copy()
            cluster["item_id"] = f"bootstrap-{draw}"
            sampled_parts.append(cluster)
        estimates[replicate] = statistic(pd.concat(sampled_parts, ignore_index=True))
    return estimates


def moving_block_sample(
    values: np.ndarray,
    *,
    block_length: int,
    rng: np.random.Generator,
    circular: bool = True,
) -> np.ndarray:
    """Reconstruct an ordered series from contiguous local blocks."""
    sequence = np.asarray(values, dtype=float)
    n = len(sequence)
    if not 1 <= block_length <= n:
        raise ValueError("block_length must lie between one and sequence length")
    blocks_needed = int(np.ceil(n / block_length))
    output: list[np.ndarray] = []
    maximum_start = n if circular else n - block_length + 1
    for _ in range(blocks_needed):
        start = int(rng.integers(0, maximum_start))
        indices = np.arange(start, start + block_length)
        if circular:
            indices %= n
        output.append(sequence[indices])
    return np.asarray(np.concatenate(output)[:n], dtype=float)


def segmentwise_block_bootstrap(
    values: np.ndarray,
    location: int,
    *,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample centered residual blocks within fitted ordered segments."""
    sequence = np.asarray(values, dtype=float)
    if not 1 <= location < len(sequence):
        raise ValueError("location must be an internal sequence index")
    pieces: list[np.ndarray] = []
    for segment in (sequence[:location], sequence[location:]):
        mean = float(segment.mean())
        residual = segment - mean
        local_block = min(block_length, len(segment))
        pieces.append(
            moving_block_sample(
                residual,
                block_length=local_block,
                rng=rng,
                circular=True,
            )
            + mean
        )
    return np.concatenate(pieces)


def naive_unordered_bootstrap(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deliberately invalid comparison that resamples isolated positions and destroys order."""
    sequence = np.asarray(values, dtype=float)
    return rng.choice(sequence, size=len(sequence), replace=True)


def breakpoint_stability_region(
    values: np.ndarray,
    config: DetectionConfig,
    *,
    replicates: int,
    seed: int,
    block_length: int,
    method: str = "segmentwise_block",
    interval_mass: float = 0.90,
) -> StabilityRegion:
    """Rerun the complete detector and summarize empirical ordered-location stability."""
    original = detect_pelt(values, config)
    if not original.alert or original.location is None:
        return StabilityRegion(None, None, 0.0, ())
    if not 0 < interval_mass < 1:
        raise ValueError("interval_mass must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    locations: list[int] = []
    for _ in range(replicates):
        if method == "segmentwise_block":
            sample = segmentwise_block_bootstrap(
                values,
                original.location,
                block_length=block_length,
                rng=rng,
            )
        elif method == "naive_unordered":
            sample = naive_unordered_bootstrap(values, rng)
        else:
            raise ValueError(f"Unsupported breakpoint resampling method: {method}")
        result = detect_pelt(sample, config)
        if result.alert and result.location is not None:
            locations.append(result.location)
    if not locations:
        return StabilityRegion(None, None, 0.0, ())
    alpha = 1 - interval_mass
    lower, upper = np.quantile(locations, [alpha / 2, 1 - alpha / 2])
    return StabilityRegion(
        float(lower),
        float(upper),
        len(locations) / replicates,
        tuple(locations),
    )
