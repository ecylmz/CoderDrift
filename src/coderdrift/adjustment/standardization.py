"""Transparent standardization over common pre-annotation strata."""

from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_standardization(
    values: np.ndarray,
    strata: np.ndarray,
    periods: np.ndarray,
) -> pd.DataFrame:
    sequence = np.asarray(values, dtype=float)
    stratum_values = np.asarray(strata)
    period_values = np.asarray(periods)
    if not (sequence.shape == stratum_values.shape == period_values.shape):
        raise ValueError("values, strata, and periods must have identical shapes")
    frame = pd.DataFrame({"value": sequence, "stratum": stratum_values, "period": period_values})
    support = frame.groupby("stratum")["period"].nunique()
    common = support[support == frame["period"].nunique()].index
    retained = frame.loc[frame["stratum"].isin(common)].copy()
    if retained.empty:
        raise ValueError("no common pre-annotation strata across periods")
    weights = retained["stratum"].value_counts(normalize=True)
    means = retained.groupby(["period", "stratum"])["value"].mean()
    records = []
    for period in sorted(retained["period"].unique(), key=str):
        standardized = sum(
            float(means.loc[(period, stratum)]) * weights[stratum] for stratum in common
        )
        records.append(
            {
                "period": period,
                "standardized_mean": standardized,
                "common_strata": len(common),
                "retained_observations": len(retained.loc[retained["period"] == period]),
                "interpretation": "secondary sensitivity; does not identify a cause",
            }
        )
    return pd.DataFrame.from_records(records)
