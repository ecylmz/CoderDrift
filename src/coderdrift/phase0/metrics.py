"""Minimal leave-one-out peer and external-reference distance metrics."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from coderdrift.phase0.schema import SchemaError


def normalized_ordinal_distance(
    left: np.ndarray, right: np.ndarray, *, categories: int
) -> np.ndarray:
    """Return elementwise ordinal distance normalized to [0, 1]."""
    if categories < 2:
        raise ValueError("categories must be at least two")
    left_array = np.asarray(left)
    right_array = np.asarray(right)
    if left_array.shape != right_array.shape:
        raise ValueError("left and right arrays must have identical shapes")
    result = np.abs(left_array.astype(float) - right_array.astype(float)) / (categories - 1)
    return np.asarray(result, dtype=float)


def peer_discordance_array(labels: np.ndarray, coder_index: int, *, categories: int) -> np.ndarray:
    """Compute one coder's leave-one-out mean ordinal distance to available peers."""
    matrix = np.asarray(labels)
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("labels must be an n-by-at-least-two coder matrix")
    if coder_index < 0 or coder_index >= matrix.shape[1]:
        raise IndexError("coder_index is out of bounds")
    if categories < 2 or matrix.min() < 0 or matrix.max() >= categories:
        raise ValueError("labels fall outside the declared category range")
    peers = np.delete(matrix, coder_index, axis=1)
    target = matrix[:, coder_index, np.newaxis]
    return np.asarray(np.abs(target - peers).mean(axis=1) / (categories - 1), dtype=float)


def reference_error_array(
    labels: np.ndarray, reference: np.ndarray, coder_index: int, *, categories: int
) -> np.ndarray:
    """Compute normalized ordinal error against a separately supplied reference."""
    matrix = np.asarray(labels)
    reference_array = np.asarray(reference)
    if matrix.ndim != 2 or reference_array.shape != (matrix.shape[0],):
        raise ValueError("reference must contain exactly one label for each item")
    if coder_index < 0 or coder_index >= matrix.shape[1]:
        raise IndexError("coder_index is out of bounds")
    if (
        categories < 2
        or matrix.min() < 0
        or reference_array.min() < 0
        or matrix.max() >= categories
        or reference_array.max() >= categories
    ):
        raise ValueError("labels or reference fall outside the declared category range")
    return normalized_ordinal_distance(
        matrix[:, coder_index], reference_array, categories=categories
    )


def peer_discordance_long(frame: pd.DataFrame, label_order: tuple[str | int, ...]) -> pd.DataFrame:
    """Compute canonical leave-one-out coder-to-peer discordance in long form."""
    required = {"item_id", "coder_id", "label", "sequence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")
    if frame.duplicated(["item_id", "coder_id"]).any():
        raise SchemaError("Duplicate coder-item decisions are ambiguous")
    ranks = {label: rank for rank, label in enumerate(label_order)}
    undeclared = sorted(set(frame["label"]) - set(ranks), key=str)
    if undeclared:
        raise SchemaError(f"Labels absent from label_order: {undeclared}")
    result = frame[["item_id", "coder_id", "sequence"]].copy()
    result["rank"] = frame["label"].map(ranks).astype(float)
    peer_counts = frame.groupby("item_id")["coder_id"].transform("nunique")
    if (peer_counts < 2).any():
        raise SchemaError("Every retained item needs at least one peer")
    by_item = {
        item_id: group[["coder_id", "label"]]
        for item_id, group in frame.groupby("item_id", sort=False)
    }
    distances: list[float] = []
    scale = len(label_order) - 1
    if scale <= 0:
        raise SchemaError("label_order must contain at least two labels")
    for row in frame.itertuples(index=False):
        peers = by_item[row.item_id]
        peer_labels = peers.loc[peers["coder_id"] != row.coder_id, "label"]
        if peer_labels.empty:
            raise SchemaError(f"Item {row.item_id!r} has no leave-one-out peer")
        target_rank = ranks[cast(str | int, row.label)]
        peer_ranks = peer_labels.map(ranks).to_numpy(dtype=float)
        distances.append(float(np.abs(peer_ranks - target_rank).mean() / scale))
    result["peer_discordance"] = distances
    return result.drop(columns="rank")


def reference_error_long(frame: pd.DataFrame, label_order: tuple[str | int, ...]) -> pd.DataFrame:
    """Compute canonical normalized error without substituting peer consensus for reference."""
    if "gold_label" not in frame:
        raise SchemaError("gold_label is required for reference-relative error")
    inconsistent = frame.groupby("item_id")["gold_label"].nunique(dropna=False)
    if (inconsistent != 1).any():
        raise SchemaError("External reference is missing or inconsistent within item")
    ranks = {label: rank for rank, label in enumerate(label_order)}
    undeclared = sorted((set(frame["label"]) | set(frame["gold_label"])) - set(ranks), key=str)
    if undeclared:
        raise SchemaError(f"Labels absent from label_order: {undeclared}")
    scale = len(label_order) - 1
    if scale <= 0:
        raise SchemaError("label_order must contain at least two labels")
    output = frame[["item_id", "coder_id", "sequence"]].copy()
    output["reference_error"] = (
        frame["label"].map(ranks).sub(frame["gold_label"].map(ranks)).abs() / scale
    )
    return output


def case_mix_residualized(values: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Remove pooled low-cardinality pre-annotation stratum means for sensitivity analysis."""
    sequence = np.asarray(values, dtype=float)
    strata_array = np.asarray(strata)
    if sequence.shape != strata_array.shape:
        raise ValueError("values and strata must have identical shapes")
    if np.isnan(sequence).any():
        raise ValueError("values cannot contain missing observations")
    adjusted = sequence.copy()
    grand_mean = float(sequence.mean())
    for stratum in np.unique(strata_array):
        mask = strata_array == stratum
        if not mask.any():
            continue
        adjusted[mask] = sequence[mask] - float(sequence[mask].mean()) + grand_mean
    return adjusted
