"""Monte Carlo uncertainty summaries used by the Phase 0B gates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, binomtest  # type: ignore[import-untyped]


@dataclass(frozen=True)
class BinomialBounds:
    successes: int
    trials: int
    estimate: float
    two_sided_lower_95: float
    two_sided_upper_95: float
    one_sided_upper_95: float


def binomial_bounds(successes: int, trials: int) -> BinomialBounds:
    """Return exact two-sided and one-sided Clopper-Pearson bounds."""
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("successes and trials must define a non-empty binomial sample")
    interval = binomtest(successes, trials).proportion_ci(confidence_level=0.95, method="exact")
    upper = 1.0 if successes == trials else float(beta.ppf(0.95, successes + 1, trials - successes))
    return BinomialBounds(
        successes=successes,
        trials=trials,
        estimate=successes / trials,
        two_sided_lower_95=float(interval.low),
        two_sided_upper_95=float(interval.high),
        one_sided_upper_95=upper,
    )


def count_summary(counts: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(counts, dtype=int)
    if values.ndim != 1 or not values.size or (values < 0).any():
        raise ValueError("counts must be a non-empty vector of non-negative integers")
    return {
        "mean_false_alert_count": float(values.mean()),
        "p95_false_alert_count": float(np.quantile(values, 0.95)),
        "maximum_false_alert_count": int(values.max()),
    }


def dataset_union(peer_family_alert: np.ndarray, reference_family_alert: np.ndarray) -> np.ndarray:
    """Calculate paired dataset-level union events without an independence assumption."""
    peer = np.asarray(peer_family_alert, dtype=bool)
    reference = np.asarray(reference_family_alert, dtype=bool)
    if peer.shape != reference.shape or peer.ndim != 1:
        raise ValueError("peer and reference family events must be same-length vectors")
    return np.asarray(peer | reference, dtype=bool)
