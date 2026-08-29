"""Immutable, hash-addressed design-aware calibration profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PROFILE_ROOT = Path(__file__).resolve().parents[3] / "profiles"
PROFILE_SCOPE_ROOT = PROFILE_ROOT / "metadata"
LEGACY_SCOPE_FIELDS = {
    "calibrated_null_dgp",
    "validated_change_shapes",
    "validated_change_location_domain",
    "validated_effect_sizes",
    "dependence_assumptions",
    "overlap_missingness_assumptions",
    "heterogeneity_assumptions",
    "family_definition_metadata",
    "sequence_length_domain",
    "known_unsupported_conditions",
    "artifact_provenance",
}


class CalibrationProfile(BaseModel):
    """Locked primary policy for one dataset role and evidence channel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str
    profile_version: str
    dataset_role: str
    label_type: Literal["nominal", "ordinal"]
    label_order: tuple[str | int, ...] | None
    evidence_channel: Literal["peer", "reference", "binary_reference"]
    metric: str
    assignment_design: str
    reference_mapping: dict[str, str | int] | None
    primary_dimension: str
    minimum_sequence_length: int = Field(ge=40)
    family_definition: str
    family_size: int = Field(ge=1)
    dataset_union_definition: str | None
    pelt_cost: Literal["l2"]
    penalty_multiplier: float = Field(gt=0)
    practical_effect_threshold: float = Field(ge=0, le=1)
    minimum_segment_rule: str
    candidate_jump_rule: str
    support_method: str
    support_threshold: float = Field(ge=0, le=1)
    block_length_rule: str
    inner_replicates: int = Field(ge=1)
    development_seed_namespace: int
    locked_seed_namespace: int
    validated_effect_domain: str
    validated_change_shape: str
    validated_location_domain: str
    sequence_false_alert_bound: float
    family_false_alert_bound: float
    dataset_union_false_alert_bound: float | None
    validation_artifact_hashes: dict[str, str]
    known_limitations: tuple[str, ...]
    calibrated_null_dgp: dict[str, Any] | None = None
    validated_change_shapes: tuple[str, ...] | None = None
    validated_change_location_domain: tuple[float, ...] | None = None
    validated_effect_sizes: tuple[float, ...] | None = None
    dependence_assumptions: str | None = None
    overlap_missingness_assumptions: str | None = None
    heterogeneity_assumptions: str | None = None
    family_definition_metadata: dict[str, Any] | None = None
    sequence_length_domain: tuple[int, ...] | None = None
    known_unsupported_conditions: tuple[str, ...] | None = None
    artifact_provenance: dict[str, Any] | None = None

    def canonical_bytes(self) -> bytes:
        payload = self.model_dump(mode="json")
        if self.profile_id in {
            "multipref_overall_peer",
            "webcrowd_binary_reference",
            "webcrowd_peer_n500",
        }:
            # Scope sidecars enrich user-facing metadata without changing the
            # immutable scientific identity of the three v1.0 built-ins.
            payload = {
                key: value for key, value in payload.items() if key not in LEGACY_SCOPE_FIELDS
            }
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def list_profiles(root: Path = PROFILE_ROOT) -> list[str]:
    return sorted(path.stem for path in root.glob("*.json"))


def load_profile(profile_id: str, root: Path = PROFILE_ROOT) -> CalibrationProfile:
    path = root / f"{profile_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"unknown calibration profile: {profile_id}")
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    profile = CalibrationProfile.model_validate(payload)
    if profile.profile_id != profile_id:
        raise ValueError("profile filename and profile_id disagree")
    scope_path = root / "metadata" / f"{profile_id}.json"
    if scope_path.is_file():
        scope: Any = json.loads(scope_path.read_text(encoding="utf-8"))
        if not isinstance(scope, dict):
            raise ValueError("profile scope metadata must be a JSON mapping")
        unexpected = sorted(set(scope) - LEGACY_SCOPE_FIELDS)
        if unexpected:
            raise ValueError(f"unsupported profile scope metadata fields: {unexpected}")
        profile = CalibrationProfile.model_validate({**profile.model_dump(), **scope})
    return profile


def write_locked_profile(profile: CalibrationProfile, path: Path) -> Path:
    """Write once; an existing path may match exactly but cannot be changed."""
    payload = json.dumps(profile.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    if path.exists():
        existing = CalibrationProfile.model_validate_json(path.read_text(encoding="utf-8"))
        if existing.sha256 != profile.sha256:
            raise FileExistsError("locked profile exists with different content")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path
