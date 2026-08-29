"""Fail-closed analysis-mode eligibility and profile compatibility."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from coderdrift.calibration.profile import CalibrationProfile
from coderdrift.config import AuditConfig

BUILTIN_PROFILE_IDS = {
    "multipref_overall_peer",
    "webcrowd_binary_reference",
    "webcrowd_peer_n500",
}


@dataclass(frozen=True)
class EligibilityResult:
    coder_id: str
    dimension: str
    evidence_channel: str
    sequence_length: int
    requested_mode: str
    permitted_mode: str
    matched_profile: str | None
    profile_compatible: bool
    primary_minimum: int | None
    family_member: bool
    downgrade_reason: str

    def as_record(self) -> dict[str, object]:
        return asdict(self)


def descriptive_tier(n: int) -> str:
    if n < 50:
        return "static"
    if n < 100:
        return "descriptive"
    return "exploratory"


def evaluate_eligibility(
    *,
    coder_id: str,
    n: int,
    config: AuditConfig,
    profile: CalibrationProfile | None,
    family_member: bool = True,
) -> EligibilityResult:
    reasons: list[str] = []
    compatible = profile is not None
    if profile is None:
        reasons.append("no compatible locked profile")
    else:
        checks = {
            "dataset role": config.dataset_role == profile.dataset_role,
            "label type": config.label_type == profile.label_type,
            "evidence channel": config.evidence_channel == profile.evidence_channel,
            "primary dimension": config.dimension == profile.primary_dimension,
            "family size": config.family_size in {None, profile.family_size},
            "family membership": family_member,
            "minimum sequence length": n >= profile.minimum_sequence_length,
        }
        if profile.profile_id not in BUILTIN_PROFILE_IDS:
            checks["declared simulation design"] = (
                config.simulation_design is not None
                and profile.calibrated_null_dgp
                == config.simulation_design.model_dump(mode="json")
            )
        for name, passed in checks.items():
            if not passed:
                reasons.append(f"incompatible {name}")
        compatible = all(checks.values())
    if config.requested_mode == "primary" and compatible:
        permitted = "primary"
    elif config.requested_mode == "primary":
        permitted = descriptive_tier(n)
    elif config.requested_mode == "exploratory":
        permitted = descriptive_tier(n)
    else:
        permitted = "static" if n < 50 else "descriptive"
    return EligibilityResult(
        coder_id=str(coder_id),
        dimension=config.dimension,
        evidence_channel=config.evidence_channel,
        sequence_length=n,
        requested_mode=config.requested_mode,
        permitted_mode=permitted,
        matched_profile=profile.profile_id if profile else None,
        profile_compatible=compatible,
        primary_minimum=profile.minimum_sequence_length if profile else None,
        family_member=family_member,
        downgrade_reason="; ".join(reasons),
    )
