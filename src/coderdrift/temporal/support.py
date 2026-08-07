"""Condition-bounded empirical change-location stability summaries."""

from __future__ import annotations

import math

import numpy as np

from coderdrift.phase0.detection import DetectionConfig
from coderdrift.phase0.resampling import StabilityRegion, breakpoint_stability_region


def bounded_cube_root(n: int) -> int:
    cube_root = 1
    while cube_root**3 < n:
        cube_root += 1
    return min(max(5, cube_root), max(5, n // 4))


def stability_region(
    values: np.ndarray,
    *,
    penalty_multiplier: float,
    practical_effect_threshold: float,
    replicates: int,
    seed: int,
) -> StabilityRegion:
    if replicates < 1 or not math.isfinite(float(replicates)):
        raise ValueError("replicates must be positive")
    return breakpoint_stability_region(
        values,
        DetectionConfig(penalty_multiplier, practical_effect_threshold),
        replicates=replicates,
        seed=seed,
        block_length=bounded_cube_root(len(values)),
        method="segmentwise_block",
        interval_mass=0.90,
    )
