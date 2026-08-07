"""Corrected balanced complete-panel generators for the final confirmation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

BinaryScenario = Literal["stable", "target_change", "reference_change"]


@dataclass(frozen=True)
class BalancedPanel:
    """A five-coder complete panel and the detector-scale sequences it induces."""

    metrics: np.ndarray
    target_errors: np.ndarray
    reference_errors: np.ndarray | None
    change_index: int
    target_pre_error_probability: float
    target_post_error_probability: float
    reference_pre_error_probability: float | None
    reference_post_error_probability: float | None
    peer_depth: np.ndarray
    assignment_complete: bool

    @property
    def target_metric(self) -> np.ndarray:
        return np.asarray(self.metrics[0], dtype=float)


def observed_metric_delta(values: np.ndarray, change_index: int) -> float:
    """Return the realized post-minus-pre mean on the actual detector scale."""
    sequence = np.asarray(values, dtype=float)
    if sequence.ndim != 1 or not 1 <= change_index < len(sequence):
        raise ValueError("metric must be one-dimensional with an internal change index")
    if not np.isfinite(sequence).all():
        raise ValueError("metric must contain only finite values")
    return float(sequence[change_index:].mean() - sequence[:change_index].mean())


def _validate(
    n: int,
    latent_delta_error: float,
    target_pre_error: float,
    reference_pre_error: float | None = None,
) -> int:
    if n < 40:
        raise ValueError("n must be at least 40")
    if not 0 <= latent_delta_error <= 1:
        raise ValueError("latent_delta_error must lie in [0, 1]")
    if not 0 <= target_pre_error <= 1:
        raise ValueError("target_pre_error must lie in [0, 1]")
    if target_pre_error + latent_delta_error > 1:
        raise ValueError("requested target error change exceeds the probability bound")
    if reference_pre_error is not None and not 0 <= reference_pre_error <= 1:
        raise ValueError("reference_pre_error must lie in [0, 1]")
    return round(n * 0.5)


def _adjacent_labels(
    truth: np.ndarray,
    errors: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    directions = rng.choice(np.asarray([-1, 1], dtype=int), size=len(truth))
    directions = np.where(truth == 0, 1, directions)
    directions = np.where(truth == 3, -1, directions)
    return np.where(errors, truth + directions, truth).astype(int)


def simulate_balanced_peer_panel(
    *,
    n: int,
    seed: int,
    latent_delta_error: float,
    target_pre_error: float = 0.10,
    peer_error: float = 0.10,
) -> BalancedPanel:
    """Generate five ordinal coders with only coder zero changing at the midpoint."""
    change_index = _validate(n, latent_delta_error, target_pre_error)
    if not 0 <= peer_error <= 1:
        raise ValueError("peer_error must lie in [0, 1]")
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 4, size=n)
    probabilities = np.full((5, n), peer_error, dtype=float)
    probabilities[0, :change_index] = target_pre_error
    probabilities[0, change_index:] = target_pre_error + latent_delta_error
    error_draws = rng.random((5, n)) < probabilities
    labels = np.vstack([_adjacent_labels(truth, error_draws[coder], rng) for coder in range(5)])
    metrics = np.empty((5, n), dtype=float)
    for coder in range(5):
        peers = np.delete(labels, coder, axis=0)
        metrics[coder] = np.abs(peers - labels[coder]).mean(axis=0) / 3.0
    return BalancedPanel(
        metrics=metrics,
        target_errors=np.asarray(error_draws[0], dtype=bool),
        reference_errors=None,
        change_index=change_index,
        target_pre_error_probability=target_pre_error,
        target_post_error_probability=target_pre_error + latent_delta_error,
        reference_pre_error_probability=None,
        reference_post_error_probability=None,
        peer_depth=np.full(n, 4, dtype=int),
        assignment_complete=True,
    )


def simulate_corrected_binary_reference_panel(
    *,
    n: int,
    seed: int,
    latent_delta_error: float,
    scenario: BinaryScenario = "target_change",
    target_pre_error: float = 0.10,
    stable_coder_error: float = 0.10,
    reference_pre_error: float = 0.05,
) -> BalancedPanel:
    """Generate direct binary coder/reference decisions with separated error processes.

    Unlike the historical Phase 0B balanced generator, no ordinal label is created or
    collapsed. The binary disagreement sequences returned in ``metrics`` are exactly
    the detector inputs.
    """
    change_index = _validate(n, latent_delta_error, target_pre_error, reference_pre_error)
    if not 0 <= stable_coder_error <= 1:
        raise ValueError("stable_coder_error must lie in [0, 1]")
    if scenario == "reference_change" and reference_pre_error + latent_delta_error > 1:
        raise ValueError("requested reference error change exceeds the probability bound")
    rng = np.random.default_rng(seed)
    truth = rng.integers(0, 2, size=n)
    coder_probabilities = np.full((5, n), stable_coder_error, dtype=float)
    coder_probabilities[0] = target_pre_error
    if scenario == "target_change":
        coder_probabilities[0, change_index:] += latent_delta_error
    coder_errors = rng.random((5, n)) < coder_probabilities
    coder_decisions = np.logical_xor(truth[np.newaxis, :], coder_errors).astype(int)

    reference_probabilities = np.full(n, reference_pre_error, dtype=float)
    if scenario == "reference_change":
        reference_probabilities[change_index:] += latent_delta_error
    reference_errors = rng.random(n) < reference_probabilities
    reference_decisions = np.logical_xor(truth, reference_errors).astype(int)
    metrics = (coder_decisions != reference_decisions[np.newaxis, :]).astype(float)
    target_post = (
        target_pre_error + latent_delta_error if scenario == "target_change" else target_pre_error
    )
    reference_post = (
        reference_pre_error + latent_delta_error
        if scenario == "reference_change"
        else reference_pre_error
    )
    return BalancedPanel(
        metrics=metrics,
        target_errors=np.asarray(coder_errors[0], dtype=bool),
        reference_errors=np.asarray(reference_errors, dtype=bool),
        change_index=change_index,
        target_pre_error_probability=target_pre_error,
        target_post_error_probability=target_post,
        reference_pre_error_probability=reference_pre_error,
        reference_post_error_probability=reference_post,
        peer_depth=np.full(n, 4, dtype=int),
        assignment_complete=True,
    )
