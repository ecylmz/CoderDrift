"""Validated user configuration for audits and calibration runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AnalysisMode = Literal["descriptive", "exploratory", "primary"]
EvidenceChannel = Literal["peer", "reference", "binary_reference"]
LabelType = Literal["nominal", "ordinal"]


class ReferenceConfig(BaseModel):
    """Declaration for a fallible external reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: str = "gold_label"
    provenance: str
    annotators_saw_reference: bool
    independent: bool
    expected_fallibility: str
    mapping: dict[str, str | int] | None = None
    reference_change_sensitivity: bool = True


class AuditConfig(BaseModel):
    """Complete deterministic configuration for one audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data: Path
    dataset_role: str = "generic"
    label_type: LabelType
    label_order: tuple[str | int, ...] | None = None
    ordering: Literal["sequence", "annotation_time", "batch_id"] = "sequence"
    dimension: str = "overall"
    requested_mode: AnalysisMode = "descriptive"
    evidence_channel: EvidenceChannel = "peer"
    profile_id: str | None = None
    family_definition: str | None = None
    family_size: int | None = Field(default=None, ge=1)
    output_dir: Path = Path("runs/audit")
    batch_size: int = Field(default=50, ge=10)
    rolling_window: int = Field(default=50, ge=20)
    rolling_step: int = Field(default=10, ge=1)
    support_replicates: int = Field(default=250, ge=10)
    random_seed: int = Field(default=20260807, ge=0)
    case_mix_variable: str | None = None
    reference: ReferenceConfig | None = None
    dataset_revision: str | None = None

    @model_validator(mode="after")
    def validate_semantics(self) -> AuditConfig:
        if self.label_type == "ordinal" and not self.label_order:
            raise ValueError("ordinal labels require an explicit label_order")
        if self.label_order is not None and len(set(self.label_order)) != len(self.label_order):
            raise ValueError("label_order cannot contain duplicates")
        if self.requested_mode == "primary" and self.profile_id is None:
            raise ValueError("primary mode requires a locked calibration profile")
        if self.evidence_channel in {"reference", "binary_reference"} and self.reference is None:
            raise ValueError("reference evidence requires a complete reference declaration")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> AuditConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("audit configuration must be a YAML mapping")
        config = cls.model_validate(payload)
        if not config.data.is_absolute():
            config = config.model_copy(update={"data": Path(path).parent / config.data})
        return config

    def canonical_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)


class CalibrationConfig(BaseModel):
    """Prospectively declared simulation calibration configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str
    profile_version: str
    dataset_role: str
    label_type: LabelType
    label_order: tuple[str | int, ...] | None = None
    evidence_channel: EvidenceChannel
    metric: str
    assignment_design: str = "generic ordered independent sequence"
    primary_dimension: str = "overall"
    minimum_sequence_length: int = Field(ge=40)
    family_size: int = Field(ge=1)
    penalty_candidates: tuple[float, ...]
    practical_effect_threshold: float = Field(ge=0, le=1)
    support_threshold: float = Field(ge=0, le=1)
    development_replicates: int = Field(default=200, ge=50)
    locked_replicates: int = Field(default=500, ge=100)
    baseline_probability: float = Field(default=0.15, ge=0, le=1)
    observed_effects: tuple[float, ...] = (0.12, 0.22)
    family_false_alert_target: float = Field(default=0.10, gt=0, lt=1)
    sequence_false_alert_target: float = Field(default=0.05, gt=0, lt=1)
    development_seed_namespace: int = Field(ge=0)
    locked_seed_namespace: int = Field(ge=0)
    output_dir: Path

    @model_validator(mode="after")
    def validate_namespaces(self) -> CalibrationConfig:
        if self.development_seed_namespace == self.locked_seed_namespace:
            raise ValueError("development and locked seed namespaces must be disjoint")
        if not self.penalty_candidates or any(value <= 0 for value in self.penalty_candidates):
            raise ValueError("penalty_candidates must contain positive values")
        if self.label_type == "ordinal" and not self.label_order:
            raise ValueError("ordinal calibration requires label_order")
        if not self.observed_effects or any(value <= 0 for value in self.observed_effects):
            raise ValueError("observed_effects must contain positive values")
        if any(self.baseline_probability + value > 1 for value in self.observed_effects):
            raise ValueError("baseline_probability plus each observed effect must not exceed one")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> CalibrationConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("calibration configuration must be a YAML mapping")
        return cls.model_validate(payload)
