"""Prespecified minimal PELT mean-shift detector with practical-effect filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import ruptures as rpt  # type: ignore[import-untyped]


@dataclass(frozen=True)
class DetectionConfig:
    """Frozen detector inputs selected only on development simulations."""

    penalty_multiplier: float
    effect_threshold: float

    def validate(self) -> None:
        if self.penalty_multiplier <= 0:
            raise ValueError("penalty_multiplier must be positive")
        if not 0 <= self.effect_threshold <= 1:
            raise ValueError("effect_threshold must lie in [0, 1]")


@dataclass(frozen=True)
class DetectionResult:
    """One-sequence PELT result after effect-size filtering."""

    alert: bool
    location: int | None
    effect: float | None
    direction: int
    raw_breakpoints: tuple[int, ...]
    minimum_segment: int
    effective_penalty: float
    jump: int


def minimum_segment_length(n: int) -> int:
    """Apply max(20, ceil(0.10*n)), capped to retain two possible segments."""
    if n < 40:
        raise ValueError("At least 40 observations are required for two 20-point segments")
    return min(max(20, math.ceil(0.10 * n)), n // 2)


def detect_pelt(values: np.ndarray, config: DetectionConfig) -> DetectionResult:
    """Run L2 PELT and retain the largest candidate meeting the practical threshold."""
    config.validate()
    sequence = np.asarray(values, dtype=float)
    if sequence.ndim != 1:
        raise ValueError("PELT input must be a one-dimensional scalar sequence")
    if not np.isfinite(sequence).all():
        raise ValueError("PELT input cannot contain missing or infinite values")
    minimum = minimum_segment_length(len(sequence))
    effective_penalty = config.penalty_multiplier * math.log(len(sequence))
    jump = max(1, len(sequence) // 50)
    breakpoints = (
        rpt.Pelt(model="l2", min_size=minimum, jump=jump)
        .fit(sequence)
        .predict(pen=effective_penalty)
    )
    internal = tuple(int(point) for point in breakpoints if point < len(sequence))
    boundaries = (0, *internal, len(sequence))
    candidates: list[tuple[float, int, float]] = []
    for index, point in enumerate(internal, start=1):
        left_start = boundaries[index - 1]
        right_end = boundaries[index + 1]
        before = float(sequence[left_start:point].mean())
        after = float(sequence[point:right_end].mean())
        effect = after - before
        if abs(effect) >= config.effect_threshold:
            candidates.append((abs(effect), point, effect))
    if not candidates:
        return DetectionResult(False, None, None, 0, internal, minimum, effective_penalty, jump)
    _, location, effect = max(candidates, key=lambda value: (value[0], -value[1]))
    return DetectionResult(
        True,
        location,
        effect,
        int(np.sign(effect)),
        internal,
        minimum,
        effective_penalty,
        jump,
    )
