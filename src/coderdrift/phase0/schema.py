"""Strict canonical long-form validation for the Phase 0 prototype."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class SchemaError(ValueError):
    """Raised for a non-recoverable canonical-schema violation."""


@dataclass(frozen=True)
class SchemaSummary:
    """Small validated-schema summary used by the prototype."""

    rows: int
    items: int
    coders: int
    minimum_overlap: int
    label_type: str


def validate_long_form(
    frame: pd.DataFrame,
    *,
    label_type: str,
    label_order: tuple[str | int, ...] | None = None,
    permit_repeats: bool = False,
) -> SchemaSummary:
    """Validate the minimal nominal/ordinal annotation contract without silent drops."""
    required = {"item_id", "coder_id", "label", "sequence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SchemaError(f"Missing required columns: {missing}")
    if label_type not in {"nominal", "ordinal"}:
        raise SchemaError("label_type must be 'nominal' or 'ordinal'")
    if label_type == "ordinal" and not label_order:
        raise SchemaError("Ordinal labels require an explicit non-empty label_order")
    for column in required:
        if frame[column].isna().any():
            raise SchemaError(f"Required column {column!r} contains missing values")
    if frame.empty:
        raise SchemaError("Annotation data cannot be empty")

    if not permit_repeats and frame.duplicated(["item_id", "coder_id"]).any():
        raise SchemaError("Duplicate coder-item decisions require a declared repeat structure")
    sequence_numeric = pd.to_numeric(frame["sequence"], errors="coerce")
    if sequence_numeric.isna().any() or (sequence_numeric <= 0).any():
        raise SchemaError("sequence must contain positive integers")
    if not np.equal(sequence_numeric, np.floor(sequence_numeric)).all():
        raise SchemaError("sequence must contain positive integers")
    if frame.duplicated(["coder_id", "sequence"]).any():
        raise SchemaError("sequence values must be unique within coder")
    for _, coder_rows in frame.groupby("coder_id", sort=False):
        ordered = coder_rows.sort_values("sequence")["sequence"].to_numpy(dtype=int)
        if np.any(np.diff(ordered) <= 0):
            raise SchemaError("sequence must be strictly increasing within coder")

    if label_order is not None:
        undeclared = sorted(set(frame["label"]) - set(label_order), key=str)
        if undeclared:
            raise SchemaError(f"Labels absent from label_order: {undeclared}")
        if len(set(label_order)) != len(label_order):
            raise SchemaError("label_order cannot contain duplicates")

    overlap = frame.groupby("item_id")["coder_id"].nunique()
    minimum_overlap = int(overlap.min())
    if minimum_overlap < 2:
        raise SchemaError("Peer analysis requires at least two coders on every retained item")
    if "annotation_time" in frame:
        parsed = pd.to_datetime(frame["annotation_time"], errors="coerce", utc=True)
        if parsed.isna().any():
            raise SchemaError("annotation_time contains impossible or unsupported timestamps")
    return SchemaSummary(
        rows=len(frame),
        items=int(frame["item_id"].nunique()),
        coders=int(frame["coder_id"].nunique()),
        minimum_overlap=minimum_overlap,
        label_type=label_type,
    )
