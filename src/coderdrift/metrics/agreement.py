"""Transparent agreement coefficients for nominal and ordinal annotations."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


def _ranked_pairs(
    frame: pd.DataFrame, label_order: tuple[str | int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    ranks = {label: index for index, label in enumerate(label_order)}
    undeclared = set(frame["label"]) - set(ranks)
    if undeclared:
        raise ValueError(f"labels absent from declared scale: {sorted(undeclared, key=str)}")
    left: list[int] = []
    right: list[int] = []
    for _, group in frame.groupby(["dimension", "item_id"], sort=False):
        values = [ranks[value] for value in group["label"]]
        for first, second in combinations(values, 2):
            left.append(first)
            right.append(second)
    return np.asarray(left, dtype=int), np.asarray(right, dtype=int)


def percent_agreement(frame: pd.DataFrame, label_order: tuple[str | int, ...]) -> float:
    left, right = _ranked_pairs(frame, label_order)
    return float(np.mean(left == right)) if len(left) else float("nan")


def gwet_ac1(frame: pd.DataFrame, label_order: tuple[str | int, ...]) -> float:
    """Gwet AC1 using pairwise observed agreement and pooled category marginals."""
    observed = percent_agreement(frame, label_order)
    if not np.isfinite(observed):
        return float("nan")
    counts = frame["label"].value_counts().reindex(label_order, fill_value=0).to_numpy(float)
    probabilities = counts / counts.sum()
    categories = len(label_order)
    if categories < 2:
        return float("nan")
    chance = float(np.sum(probabilities * (1 - probabilities)) / (categories - 1))
    return _coefficient(observed, chance)


def gwet_ac2(frame: pd.DataFrame, label_order: tuple[str | int, ...]) -> float:
    """Linearly weighted Gwet AC2 for an explicitly ordered scale."""
    left, right = _ranked_pairs(frame, label_order)
    categories = len(label_order)
    if not len(left) or categories < 2:
        return float("nan")
    weights = 1 - np.abs(np.subtract.outer(np.arange(categories), np.arange(categories))) / (
        categories - 1
    )
    observed = float(np.mean(weights[left, right]))
    counts = frame["label"].value_counts().reindex(label_order, fill_value=0).to_numpy(float)
    probabilities = counts / counts.sum()
    # Gwet's chance construction distributes an alternative rating across the
    # remaining categories; the weighted form reduces to AC1 with identity weights.
    chance = float(
        sum(
            probabilities[i]
            * sum(weights[i, j] * (1 - probabilities[j]) for j in range(categories))
            / (categories - 1)
            for i in range(categories)
        )
    )
    return _coefficient(observed, chance)


def krippendorff_alpha(
    frame: pd.DataFrame,
    label_order: tuple[str | int, ...],
    *,
    ordinal: bool,
) -> float:
    """Krippendorff alpha from pooled pairable values and declared distances."""
    left, right = _ranked_pairs(frame, label_order)
    if not len(left):
        return float("nan")
    categories = len(label_order)
    if ordinal:
        distance = (left - right).astype(float) ** 2 / max(1, (categories - 1) ** 2)
    else:
        distance = (left != right).astype(float)
    observed_disagreement = float(distance.mean())
    ranks = {label: index for index, label in enumerate(label_order)}
    pooled = frame["label"].map(ranks).to_numpy(dtype=int)
    if len(pooled) < 2:
        return float("nan")
    counts = np.bincount(pooled, minlength=categories).astype(float)
    probabilities = counts / counts.sum()
    if ordinal:
        matrix = np.subtract.outer(np.arange(categories), np.arange(categories)).astype(float)
        matrix = matrix**2 / max(1, (categories - 1) ** 2)
    else:
        matrix = 1 - np.eye(categories)
    expected_disagreement = float(probabilities @ matrix @ probabilities)
    if expected_disagreement == 0:
        return 1.0 if observed_disagreement == 0 else float("nan")
    return 1 - observed_disagreement / expected_disagreement


def mean_pairwise_weighted_kappa(frame: pd.DataFrame, label_order: tuple[str | int, ...]) -> float:
    """Mean linear-weighted Cohen kappa over coder pairs with shared items."""
    ranks = {value: index for index, value in enumerate(label_order)}
    categories = len(label_order)
    weights = 1 - np.abs(np.subtract.outer(np.arange(categories), np.arange(categories))) / max(
        1, categories - 1
    )
    pair_counts: dict[tuple[str, str], np.ndarray] = {}
    for _, group in frame.groupby(["dimension", "item_id"], sort=False):
        decisions = sorted(
            zip(group["coder_id"].astype(str), group["label"].map(ranks), strict=True)
        )
        for (first, left), (second, right) in combinations(decisions, 2):
            key = (first, second)
            if key not in pair_counts:
                pair_counts[key] = np.zeros((categories, categories), dtype=int)
            pair_counts[key][int(left), int(right)] += 1
    kappas: list[float] = []
    for contingency in pair_counts.values():
        total = int(contingency.sum())
        observed = float((contingency * weights).sum() / total)
        px = contingency.sum(axis=1) / total
        py = contingency.sum(axis=0) / total
        expected = float(px @ weights @ py)
        kappas.append(_coefficient(observed, expected))
    finite = [value for value in kappas if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def agreement(
    frame: pd.DataFrame,
    *,
    label_order: tuple[str | int, ...],
    label_type: str,
) -> dict[str, Any]:
    """Return the prespecified static coefficient set without imputing undefined values."""
    ordinal = label_type == "ordinal"
    result: dict[str, Any] = {
        "rows": len(frame),
        "items": int(frame["item_id"].nunique()),
        "coders": int(frame["coder_id"].nunique()),
        "percent_agreement": percent_agreement(frame, label_order),
        "krippendorff_alpha": krippendorff_alpha(frame, label_order, ordinal=ordinal),
    }
    if ordinal:
        result["gwet_ac2"] = gwet_ac2(frame, label_order)
        result["mean_pairwise_weighted_kappa"] = mean_pairwise_weighted_kappa(frame, label_order)
    else:
        result["gwet_ac1"] = gwet_ac1(frame, label_order)
    return result


def _coefficient(observed: float, expected: float) -> float:
    denominator = 1 - expected
    if np.isclose(denominator, 0):
        return 1.0 if np.isclose(observed, 1) else float("nan")
    return (observed - expected) / denominator
