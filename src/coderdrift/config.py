"""Validated user configuration for audits and calibration runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

AnalysisMode = Literal["descriptive", "exploratory", "primary"]
EvidenceChannel = Literal["peer", "reference", "binary_reference"]
LabelType = Literal["nominal", "ordinal"]


class AssignmentSimulationConfig(BaseModel):
    """Assignment and overlap process used by a prospective simulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure: Literal["fixed_overlap", "rotating_overlap", "changing_overlap"]
    mean_peer_count: int = Field(ge=1)
    peer_pool_size: int = Field(ge=2)
    overlap_probability: float = Field(gt=0, le=1)
    late_overlap_probability: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def validate_assignment(self) -> AssignmentSimulationConfig:
        if self.peer_pool_size < self.mean_peer_count:
            raise ValueError("peer_pool_size must be at least mean_peer_count")
        if (
            self.structure == "changing_overlap"
            and self.overlap_probability == self.late_overlap_probability
        ):
            raise ValueError("changing_overlap requires different early and late overlap")
        return self


class MissingnessSimulationConfig(BaseModel):
    """Evidence-availability process used by a prospective simulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure: Literal["none", "mcar", "increasing"]
    probability: float = Field(ge=0, lt=1)
    late_probability: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def validate_missingness(self) -> MissingnessSimulationConfig:
        if self.structure == "none" and (self.probability != 0 or self.late_probability != 0):
            raise ValueError("none missingness requires zero probabilities")
        if self.structure == "increasing" and self.late_probability <= self.probability:
            raise ValueError("increasing missingness requires a larger late probability")
        return self


class HeterogeneitySimulationConfig(BaseModel):
    """Prespecified item and coder heterogeneity on the latent error scale."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_difficulty_sd: float = Field(ge=0, le=0.4)
    target_coder_sd: float = Field(ge=0, le=0.4)
    peer_coder_sd: float = Field(ge=0, le=0.4)


class DependenceSimulationConfig(BaseModel):
    """Local dependence process for annotation errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    structure: Literal["independent", "ar1", "local_block"]
    rho: float = Field(ge=0, lt=0.95)
    block_length: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_dependence(self) -> DependenceSimulationConfig:
        if self.structure == "independent" and self.rho != 0:
            raise ValueError("independent dependence requires rho=0")
        return self


class CompositionSimulationConfig(BaseModel):
    """Item- and peer-composition behavior over the ordered sequence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_composition: Literal["stable", "changing"]
    coder_composition: Literal["stable", "changing"]
    late_label_probabilities: tuple[float, ...] | None = None
    late_peer_error_shift: float = Field(default=0.0, ge=-0.4, le=0.4)


class ReferenceSimulationConfig(BaseModel):
    """Fallible-reference process, when a reference channel is declared."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    baseline_error_probability: float = Field(ge=0, lt=1)
    heterogeneity_sd: float = Field(ge=0, le=0.4)


class SimulationDesignConfig(BaseModel):
    """Complete null data-generating design for prospective calibration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence_lengths: tuple[int, ...]
    baseline_error_probability: float = Field(ge=0, lt=1)
    label_probabilities: tuple[float, ...]
    assignment: AssignmentSimulationConfig
    missingness: MissingnessSimulationConfig
    heterogeneity: HeterogeneitySimulationConfig
    dependence: DependenceSimulationConfig
    composition: CompositionSimulationConfig
    reference: ReferenceSimulationConfig | None = None

    @model_validator(mode="after")
    def validate_design(self) -> SimulationDesignConfig:
        if not self.sequence_lengths or any(value < 40 for value in self.sequence_lengths):
            raise ValueError("sequence_lengths must contain values of at least 40")
        if len(set(self.sequence_lengths)) != len(self.sequence_lengths):
            raise ValueError("sequence_lengths cannot contain duplicates")
        if len(self.label_probabilities) < 2 or any(
            value <= 0 for value in self.label_probabilities
        ):
            raise ValueError("label_probabilities must contain at least two positive values")
        if abs(sum(self.label_probabilities) - 1.0) > 1e-8:
            raise ValueError("label_probabilities must sum to one")
        late = self.composition.late_label_probabilities
        if self.composition.item_composition == "changing":
            if late is None or len(late) != len(self.label_probabilities):
                raise ValueError(
                    "changing item composition requires matching late_label_probabilities"
                )
            if any(value <= 0 for value in late) or abs(sum(late) - 1.0) > 1e-8:
                raise ValueError("late_label_probabilities must be positive and sum to one")
            if late == self.label_probabilities:
                raise ValueError("changing item composition requires a changed distribution")
        elif late is not None:
            raise ValueError("stable item composition cannot declare late_label_probabilities")
        if (
            self.composition.coder_composition == "changing"
            and self.composition.late_peer_error_shift == 0
        ):
            raise ValueError("changing coder composition requires late_peer_error_shift")
        return self


class CalibrationScenarioConfig(BaseModel):
    """One prespecified validation alternative or stable control."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = Field(min_length=1)
    sequence_length: int = Field(ge=40)
    change_shape: Literal["stable", "abrupt", "gradual", "multiple"]
    change_locations: tuple[float, ...] = ()
    effect_size: float = Field(default=0.0, ge=0, le=0.6)

    @model_validator(mode="after")
    def validate_scenario(self) -> CalibrationScenarioConfig:
        if any(not 0.1 <= value <= 0.9 for value in self.change_locations):
            raise ValueError("change locations must lie in [0.1, 0.9]")
        if tuple(sorted(self.change_locations)) != self.change_locations:
            raise ValueError("change locations must be strictly ordered")
        if len(set(self.change_locations)) != len(self.change_locations):
            raise ValueError("change locations cannot contain duplicates")
        if self.change_shape == "stable":
            if self.change_locations or self.effect_size != 0:
                raise ValueError("stable scenarios cannot declare changes or effects")
        elif self.change_shape in {"abrupt", "gradual"}:
            if len(self.change_locations) != 1 or self.effect_size <= 0:
                raise ValueError("abrupt and gradual scenarios require one location and effect")
        elif len(self.change_locations) < 2 or self.effect_size <= 0:
            raise ValueError("multiple scenarios require at least two locations and an effect")
        return self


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
    simulation_design: SimulationDesignConfig | None = None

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
    baseline_probability: float | None = Field(default=None, ge=0, le=1)
    observed_effects: tuple[float, ...] | None = None
    family_false_alert_target: float = Field(default=0.10, gt=0, lt=1)
    sequence_false_alert_target: float = Field(default=0.05, gt=0, lt=1)
    development_seed_namespace: int = Field(ge=0)
    locked_seed_namespace: int = Field(ge=0)
    output_dir: Path
    simulation_design: SimulationDesignConfig | None = None
    validation_scenarios: tuple[CalibrationScenarioConfig, ...] | None = None
    minimum_recall: float = Field(default=0.80, gt=0, le=1)
    support_replicates: int = Field(default=50, ge=10)
    register_profile: bool = False

    @model_validator(mode="after")
    def validate_namespaces(self) -> CalibrationConfig:
        if self.development_seed_namespace == self.locked_seed_namespace:
            raise ValueError("development and locked seed namespaces must be disjoint")
        if not self.penalty_candidates or any(value <= 0 for value in self.penalty_candidates):
            raise ValueError("penalty_candidates must contain positive values")
        if self.label_type == "ordinal" and not self.label_order:
            raise ValueError("ordinal calibration requires label_order")
        explicit_design = self.simulation_design is not None
        explicit_scenarios = self.validation_scenarios is not None
        if explicit_design != explicit_scenarios:
            raise ValueError(
                "simulation_design and validation_scenarios must be declared together"
            )
        if explicit_design and (
            self.baseline_probability is not None or self.observed_effects is not None
        ):
            raise ValueError(
                "explicit designs cannot also declare legacy baseline_probability or "
                "observed_effects"
            )
        legacy_baseline = (
            0.15 if self.baseline_probability is None else self.baseline_probability
        )
        legacy_effects = self.observed_effects or (0.12, 0.22)
        if not explicit_design:
            if any(value <= 0 for value in legacy_effects):
                raise ValueError("observed_effects must contain positive values")
            if any(legacy_baseline + value > 1 for value in legacy_effects):
                raise ValueError(
                    "baseline_probability plus each observed effect must not exceed one"
                )
        design = self.resolved_design
        expected_categories = len(self.label_order) if self.label_order is not None else 2
        if len(design.label_probabilities) != expected_categories:
            raise ValueError("simulation label probabilities must match the declared label scale")
        if min(design.sequence_lengths) < self.minimum_sequence_length:
            raise ValueError("simulated sequence lengths cannot be below the profile minimum")
        if self.evidence_channel in {"reference", "binary_reference"} and design.reference is None:
            raise ValueError("reference calibration requires a fallible-reference simulation")
        scenarios = self.resolved_scenarios
        if len({scenario.scenario_id for scenario in scenarios}) != len(scenarios):
            raise ValueError("validation scenario IDs must be unique")
        declared_lengths = set(design.sequence_lengths)
        if any(scenario.sequence_length not in declared_lengths for scenario in scenarios):
            raise ValueError("every validation scenario length must be declared by the design")
        if not any(scenario.change_shape == "stable" for scenario in scenarios):
            raise ValueError("validation scenarios require at least one stable null control")
        if not any(scenario.change_shape != "stable" for scenario in scenarios):
            raise ValueError("validation scenarios require at least one change alternative")
        return self

    @property
    def resolved_design(self) -> SimulationDesignConfig:
        """Return the explicit design or the backwards-compatible legacy design."""
        if self.simulation_design is not None:
            return self.simulation_design
        categories = len(self.label_order) if self.label_order is not None else 2
        probabilities = tuple(1.0 / categories for _ in range(categories))
        baseline = 0.15 if self.baseline_probability is None else self.baseline_probability
        return SimulationDesignConfig(
            sequence_lengths=(self.minimum_sequence_length,),
            baseline_error_probability=baseline,
            label_probabilities=probabilities,
            assignment=AssignmentSimulationConfig(
                structure="fixed_overlap",
                mean_peer_count=3,
                peer_pool_size=max(4, self.family_size),
                overlap_probability=1.0,
                late_overlap_probability=1.0,
            ),
            missingness=MissingnessSimulationConfig(
                structure="none", probability=0.0, late_probability=0.0
            ),
            heterogeneity=HeterogeneitySimulationConfig(
                item_difficulty_sd=0.0, target_coder_sd=0.0, peer_coder_sd=0.0
            ),
            dependence=DependenceSimulationConfig(
                structure="independent", rho=0.0, block_length=1
            ),
            composition=CompositionSimulationConfig(
                item_composition="stable", coder_composition="stable"
            ),
            reference=(
                ReferenceSimulationConfig(
                    baseline_error_probability=0.05, heterogeneity_sd=0.0
                )
                if self.evidence_channel in {"reference", "binary_reference"}
                else None
            ),
        )

    @property
    def resolved_scenarios(self) -> tuple[CalibrationScenarioConfig, ...]:
        """Return explicit scenarios or reproduce the former midpoint alternatives."""
        if self.validation_scenarios is not None:
            return self.validation_scenarios
        scenarios = [
            CalibrationScenarioConfig(
                scenario_id="stable", sequence_length=self.minimum_sequence_length,
                change_shape="stable"
            )
        ]
        effects = self.observed_effects or (0.12, 0.22)
        scenarios.extend(
            CalibrationScenarioConfig(
                scenario_id=f"abrupt_midpoint_{effect:.3f}",
                sequence_length=self.minimum_sequence_length,
                change_shape="abrupt",
                change_locations=(0.5,),
                effect_size=effect,
            )
            for effect in effects
        )
        return tuple(scenarios)

    @classmethod
    def from_yaml(cls, path: str | Path) -> CalibrationConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("calibration configuration must be a YAML mapping")
        return cls.model_validate(payload)
