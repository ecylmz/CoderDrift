"""Explicit sequence, analysis-family, and dataset-union summaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MultiplicitySummary:
    trials: int
    probability_any: float
    mean_count: float
    p95_count: float
    maximum_count: int


def summarize_alert_matrix(alerts: np.ndarray) -> MultiplicitySummary:
    matrix = np.asarray(alerts, dtype=bool)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("alerts must be a non-empty study-by-sequence matrix")
    counts = matrix.sum(axis=1)
    return MultiplicitySummary(
        trials=len(counts),
        probability_any=float(np.mean(counts > 0)),
        mean_count=float(np.mean(counts)),
        p95_count=float(np.quantile(counts, 0.95)),
        maximum_count=int(counts.max()),
    )


def dataset_union(peer_family_alert: np.ndarray, reference_family_alert: np.ndarray) -> np.ndarray:
    peer = np.asarray(peer_family_alert, dtype=bool)
    reference = np.asarray(reference_family_alert, dtype=bool)
    if peer.shape != reference.shape:
        raise ValueError("paired family-alert vectors must have identical shapes")
    return np.asarray(peer | reference, dtype=bool)
