"""Canonical long-form annotation dataset and strict validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from coderdrift.config import AuditConfig


class SchemaError(ValueError):
    """A canonical input contract violation with no safe implicit repair."""


@dataclass(frozen=True)
class DatasetSummary:
    rows: int
    items: int
    coders: int
    dimensions: int
    label_type: str
    minimum_item_overlap: int
    maximum_item_overlap: int
    missing_labels: int


@dataclass(frozen=True)
class AnnotationDataset:
    """Validated annotations in canonical long form."""

    frame: pd.DataFrame
    config: AuditConfig
    summary: DatasetSummary

    @classmethod
    def load(cls, config: AuditConfig) -> AnnotationDataset:
        suffix = config.data.suffix.lower()
        if suffix == ".csv":
            frame = pd.read_csv(config.data)
        elif suffix in {".parquet", ".pq"}:
            frame = pd.read_parquet(config.data)
        else:
            raise SchemaError(f"unsupported input format: {suffix}; use CSV or Parquet")
        return cls.from_frame(frame, config)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, config: AuditConfig) -> AnnotationDataset:
        validated = _validate_and_order(frame.copy(), config)
        overlap = validated.groupby(["dimension", "item_id"])["coder_id"].nunique()
        summary = DatasetSummary(
            rows=len(validated),
            items=int(validated["item_id"].nunique()),
            coders=int(validated["coder_id"].nunique()),
            dimensions=int(validated["dimension"].nunique()),
            label_type=config.label_type,
            minimum_item_overlap=int(overlap.min()),
            maximum_item_overlap=int(overlap.max()),
            missing_labels=int(validated["label"].isna().sum()),
        )
        return cls(validated, config, summary)

    def sequence_lengths(self) -> pd.Series:
        return self.frame.groupby(["dimension", "coder_id"], sort=True).size()


def _validate_and_order(frame: pd.DataFrame, config: AuditConfig) -> pd.DataFrame:
    required = {"item_id", "coder_id", "label"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SchemaError(f"missing required columns: {missing}")
    if frame.empty:
        raise SchemaError("annotation data cannot be empty")
    if "dimension" not in frame:
        frame["dimension"] = config.dimension
    for column in ["item_id", "coder_id", "label", "dimension"]:
        if frame[column].isna().any():
            raise SchemaError(f"required column {column!r} contains missing values")
    duplicate_key = ["dimension", "item_id", "coder_id"]
    if frame.duplicated(duplicate_key).any():
        raise SchemaError(
            "duplicate coder-item-dimension decisions require an explicit repeat model"
        )
    if config.label_order is not None:
        undeclared = sorted(set(frame["label"]) - set(config.label_order), key=str)
        if undeclared:
            raise SchemaError(f"labels absent from label_order: {undeclared}")
    if config.ordering not in frame:
        raise SchemaError(f"declared ordering column {config.ordering!r} is absent")
    if config.ordering == "annotation_time":
        parsed = pd.to_datetime(frame["annotation_time"], errors="coerce", utc=True)
        if parsed.isna().any():
            raise SchemaError("annotation_time contains unparseable timestamps")
        frame["annotation_time"] = parsed
    elif config.ordering == "sequence":
        sequence = pd.to_numeric(frame["sequence"], errors="coerce")
        if sequence.isna().any() or (sequence <= 0).any():
            raise SchemaError("sequence must contain positive integers")
        if not np.equal(sequence, np.floor(sequence)).all():
            raise SchemaError("sequence must contain positive integers")
        frame["sequence"] = sequence.astype(int)
    keys = ["dimension", "coder_id", config.ordering]
    if frame.duplicated(keys).any():
        raise SchemaError(f"{config.ordering} values must be unique within coder and dimension")
    frame = frame.sort_values([*keys, "item_id"], kind="mergesort").reset_index(drop=True)
    frame["sequence"] = frame.groupby(["dimension", "coder_id"]).cumcount() + 1
    if config.evidence_channel in {"reference", "binary_reference"}:
        assert config.reference is not None
        reference_column = config.reference.column
        if reference_column not in frame:
            raise SchemaError(f"external reference column {reference_column!r} is absent")
        if frame[reference_column].isna().any():
            raise SchemaError("external reference contains missing values")
        inconsistent = frame.groupby(["dimension", "item_id"])[reference_column].nunique()
        if (inconsistent != 1).any():
            raise SchemaError("external reference is inconsistent within item")
    if config.case_mix_variable is not None:
        if config.case_mix_variable not in frame:
            raise SchemaError(f"case-mix variable {config.case_mix_variable!r} is absent")
        prohibited = {"label", "confidence", "duration_seconds", "adjudication", "error"}
        if config.case_mix_variable in prohibited:
            raise SchemaError("post-annotation variables cannot be primary adjustment variables")
    return frame
