"""Non-overlapping batch and rolling profiles."""

from __future__ import annotations

import pandas as pd


def temporal_profiles(
    values: pd.DataFrame,
    *,
    value_column: str,
    batch_size: int,
    rolling_window: int,
    rolling_step: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    batches: list[dict[str, object]] = []
    windows: list[dict[str, object]] = []
    for (dimension, coder_id), group in values.groupby(["dimension", "coder_id"], sort=True):
        ordered = group.sort_values("sequence")
        sequence = ordered[value_column].to_numpy(dtype=float)
        for start in range(0, len(sequence), batch_size):
            segment = sequence[start : start + batch_size]
            if len(segment) == 0:
                continue
            batches.append(
                {
                    "dimension": dimension,
                    "coder_id": coder_id,
                    "start": start + 1,
                    "end": start + len(segment),
                    "n": len(segment),
                    "mean": float(segment.mean()),
                }
            )
        if len(sequence) >= rolling_window:
            for start in range(0, len(sequence) - rolling_window + 1, rolling_step):
                segment = sequence[start : start + rolling_window]
                windows.append(
                    {
                        "dimension": dimension,
                        "coder_id": coder_id,
                        "start": start + 1,
                        "end": start + rolling_window,
                        "midpoint": start + (rolling_window + 1) / 2,
                        "n": rolling_window,
                        "mean": float(segment.mean()),
                    }
                )
    return pd.DataFrame.from_records(batches), pd.DataFrame.from_records(windows)
