"""Prespecified transparent temporal baselines."""

from __future__ import annotations

import numpy as np

from coderdrift.temporal.pelt import detect


def fixed_batch_decline(values: np.ndarray, threshold: float = 0.04) -> bool:
    sequence = np.asarray(values, dtype=float)
    midpoint = len(sequence) // 2
    return bool(sequence[midpoint:].mean() - sequence[:midpoint].mean() >= threshold)


def rolling_fixed_threshold(values: np.ndarray, threshold: float = 0.04, window: int = 50) -> bool:
    sequence = np.asarray(values, dtype=float)
    local_window = min(window, len(sequence) // 2)
    if local_window < 2:
        return False
    means = np.convolve(sequence, np.ones(local_window) / local_window, mode="valid")
    baseline = float(means[: max(1, local_window // 2)].mean())
    return bool(float(means.max()) - baseline >= threshold)


def uncalibrated_pelt(values: np.ndarray) -> bool:
    return detect(
        np.asarray(values, dtype=float),
        penalty_multiplier=0.05,
        practical_effect_threshold=0.0,
    ).alert


def global_agreement_only(values: np.ndarray) -> bool:
    """A global coefficient has no temporal alert or localization operation."""
    _ = values
    return False


def ura_style_static_coder_to_team(values: np.ndarray) -> bool:
    """Static coder-to-team diagnostics do not issue temporal alerts."""
    _ = values
    return False
