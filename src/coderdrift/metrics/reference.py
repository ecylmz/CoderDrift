"""Diagnostics against a declared, fallible external reference."""

from __future__ import annotations

import pandas as pd


def reference_error(
    frame: pd.DataFrame,
    *,
    label_order: tuple[str | int, ...],
    label_type: str = "ordinal",
    reference_column: str = "gold_label",
) -> pd.DataFrame:
    if reference_column not in frame:
        raise ValueError(f"external reference column {reference_column!r} is absent")
    ranks = {value: index for index, value in enumerate(label_order)}
    undeclared = (set(frame["label"]) | set(frame[reference_column])) - set(ranks)
    if undeclared:
        raise ValueError(f"labels absent from declared scale: {sorted(undeclared, key=str)}")
    if label_type not in {"nominal", "ordinal"}:
        raise ValueError("label_type must be nominal or ordinal")
    scale = len(label_order) - 1
    if scale < 1:
        raise ValueError("at least two labels are required")
    output = frame[["dimension", "item_id", "coder_id", "sequence"]].copy()
    label_ranks = frame["label"].map(ranks)
    reference_ranks = frame[reference_column].map(ranks)
    output["reference_error"] = (
        label_ranks.ne(reference_ranks).astype(float)
        if label_type == "nominal"
        else label_ranks.sub(reference_ranks).abs() / scale
    )
    return output.sort_values(["dimension", "coder_id", "sequence"]).reset_index(drop=True)
