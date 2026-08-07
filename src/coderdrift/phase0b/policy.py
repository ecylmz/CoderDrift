"""Complete primary-alert policy and order-preserving stability qualification."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from coderdrift.phase0.detection import DetectionConfig, DetectionResult, detect_pelt
from coderdrift.phase0.resampling import breakpoint_stability_region

Channel = Literal["peer", "reference"]
DatasetName = Literal["multipref", "webcrowd25k"]
BlockRule = Literal["fixed_10", "cube_root_bounded", "square_root_bounded"]
SEED_NAMESPACE_WIDTH = 1_000_000_000_000_000_000


def validate_disjoint_seed_namespaces(bases: dict[str, int]) -> dict[str, int]:
    if not bases or any(value < 0 for value in bases.values()):
        raise ValueError("seed bases must be a non-empty mapping of non-negative integers")
    namespaces = {name: value // SEED_NAMESPACE_WIDTH for name, value in bases.items()}
    if len(set(namespaces.values())) != len(namespaces):
        raise ValueError(f"seed namespaces must be disjoint: {namespaces}")
    return namespaces


@dataclass(frozen=True)
class ChannelPolicy:
    penalty_multiplier: float
    practical_effect_threshold: float

    def detector(self) -> DetectionConfig:
        return DetectionConfig(self.penalty_multiplier, self.practical_effect_threshold)


@dataclass(frozen=True)
class PrimaryPolicy:
    minimum_sequence_length: int
    minimum_segment_rule: str
    candidate_jump_rule: str
    stability_support_threshold: float
    stability_replicates: int
    stability_interval_mass: float
    block_length_rule: BlockRule
    multipref_peer: ChannelPolicy
    webcrowd25k_peer: ChannelPolicy
    webcrowd25k_reference: ChannelPolicy
    primary_dimension: str
    multipref_family_size: int
    webcrowd25k_family_size: int
    family_stress_sizes: tuple[int, ...]
    multipref_family_definition: str
    webcrowd25k_peer_family_definition: str
    webcrowd25k_reference_family_definition: str
    dataset_union_policy: str
    secondary_analysis_policy: str

    def validate(self) -> None:
        if self.minimum_sequence_length < 250:
            raise ValueError("minimum_sequence_length cannot be below 250")
        if self.minimum_segment_rule != "max_20_ceil_0.10n":
            raise ValueError("unsupported minimum_segment_rule")
        if self.candidate_jump_rule != "max_1_floor_n_over_50":
            raise ValueError("unsupported candidate_jump_rule")
        if not 0 < self.stability_support_threshold <= 1:
            raise ValueError("stability_support_threshold must lie in (0, 1]")
        if self.stability_replicates < 1:
            raise ValueError("stability_replicates must be positive")
        if not 0 < self.stability_interval_mass < 1:
            raise ValueError("stability_interval_mass must lie in (0, 1)")
        if self.block_length_rule not in {
            "fixed_10",
            "cube_root_bounded",
            "square_root_bounded",
        }:
            raise ValueError("unsupported block_length_rule")
        if self.primary_dimension != "overall":
            raise ValueError("MultiPref primary_dimension must be overall")
        if self.multipref_family_size != 64 or self.webcrowd25k_family_size != 28:
            raise ValueError("actual primary family sizes must be 64 and 28")
        if tuple(sorted(self.family_stress_sizes)) != (28, 50, 64):
            raise ValueError("family_stress_sizes must contain 28, 50, and 64")
        for channel in (
            self.multipref_peer,
            self.webcrowd25k_peer,
            self.webcrowd25k_reference,
        ):
            channel.detector().validate()
        required_text = (
            self.multipref_family_definition,
            self.webcrowd25k_peer_family_definition,
            self.webcrowd25k_reference_family_definition,
            self.dataset_union_policy,
            self.secondary_analysis_policy,
        )
        if any(not value.strip() for value in required_text):
            raise ValueError("all family, union, and secondary policy fields are required")

    def channel_policy(self, dataset: DatasetName, channel: Channel) -> ChannelPolicy:
        if dataset == "multipref" and channel == "peer":
            return self.multipref_peer
        if dataset == "webcrowd25k" and channel == "peer":
            return self.webcrowd25k_peer
        if dataset == "webcrowd25k" and channel == "reference":
            return self.webcrowd25k_reference
        raise ValueError(f"unsupported primary dataset/channel: {dataset}/{channel}")


@dataclass(frozen=True)
class PrimaryAlertResult:
    eligible: bool
    raw: DetectionResult | None
    support_probability: float
    stability_lower: float | None
    stability_upper: float | None
    final_alert: bool
    block_length: int | None


def block_length_for(n: int, minimum_segment: int, rule: BlockRule) -> int:
    if n < 40 or minimum_segment < 20:
        raise ValueError("n and minimum_segment are inconsistent with the detector")
    if rule == "fixed_10":
        candidate = 10
    elif rule == "cube_root_bounded":
        candidate = round(n ** (1 / 3))
    elif rule == "square_root_bounded":
        candidate = round(math.sqrt(n))
    else:
        raise ValueError(f"unsupported block-length rule: {rule}")
    return max(5, min(candidate, max(5, minimum_segment // 2)))


def apply_primary_policy(
    values: np.ndarray,
    policy: PrimaryPolicy,
    *,
    dataset: DatasetName,
    channel: Channel,
    support_seed: int,
    stability_replicates: int | None = None,
) -> PrimaryAlertResult:
    policy.validate()
    sequence = np.asarray(values, dtype=float)
    if sequence.ndim != 1 or not np.isfinite(sequence).all():
        raise ValueError("primary sequence must be finite and one-dimensional")
    if len(sequence) < policy.minimum_sequence_length:
        return PrimaryAlertResult(False, None, 0.0, None, None, False, None)
    config = policy.channel_policy(dataset, channel).detector()
    raw = detect_pelt(sequence, config)
    if not raw.alert or raw.location is None:
        return PrimaryAlertResult(True, raw, 0.0, None, None, False, None)
    block = block_length_for(len(sequence), raw.minimum_segment, policy.block_length_rule)
    region = breakpoint_stability_region(
        sequence,
        config,
        replicates=(stability_replicates or policy.stability_replicates),
        seed=support_seed,
        block_length=block,
        method="segmentwise_block",
        interval_mass=policy.stability_interval_mass,
    )
    final = region.support_probability >= policy.stability_support_threshold
    return PrimaryAlertResult(
        True,
        raw,
        region.support_probability,
        region.lower,
        region.upper,
        final,
        block,
    )


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def load_policy(path: Path) -> PrimaryPolicy:
    payload = _require_mapping(json.loads(path.read_text(encoding="utf-8")), "policy")
    required = {
        "minimum_sequence_length",
        "minimum_segment_rule",
        "candidate_jump_rule",
        "stability_support_threshold",
        "stability_replicates",
        "stability_interval_mass",
        "block_length_rule",
        "channels",
        "primary_dimension",
        "multipref_family_size",
        "webcrowd25k_family_size",
        "family_stress_sizes",
        "multipref_family_definition",
        "webcrowd25k_peer_family_definition",
        "webcrowd25k_reference_family_definition",
        "dataset_union_policy",
        "secondary_analysis_policy",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"primary policy missing required fields: {missing}")
    channels = _require_mapping(payload["channels"], "channels")
    channel_required = {"multipref_peer", "webcrowd25k_peer", "webcrowd25k_reference"}
    missing_channels = sorted(channel_required - channels.keys())
    if missing_channels:
        raise ValueError(f"primary policy missing channels: {missing_channels}")

    def parse_channel(name: str) -> ChannelPolicy:
        values = _require_mapping(channels[name], name)
        if {"penalty_multiplier", "practical_effect_threshold"} - values.keys():
            raise ValueError(f"channel policy {name} is incomplete")
        return ChannelPolicy(
            penalty_multiplier=float(values["penalty_multiplier"]),
            practical_effect_threshold=float(values["practical_effect_threshold"]),
        )

    policy = PrimaryPolicy(
        minimum_sequence_length=int(payload["minimum_sequence_length"]),
        minimum_segment_rule=str(payload["minimum_segment_rule"]),
        candidate_jump_rule=str(payload["candidate_jump_rule"]),
        stability_support_threshold=float(payload["stability_support_threshold"]),
        stability_replicates=int(payload["stability_replicates"]),
        stability_interval_mass=float(payload["stability_interval_mass"]),
        block_length_rule=payload["block_length_rule"],
        multipref_peer=parse_channel("multipref_peer"),
        webcrowd25k_peer=parse_channel("webcrowd25k_peer"),
        webcrowd25k_reference=parse_channel("webcrowd25k_reference"),
        primary_dimension=str(payload["primary_dimension"]),
        multipref_family_size=int(payload["multipref_family_size"]),
        webcrowd25k_family_size=int(payload["webcrowd25k_family_size"]),
        family_stress_sizes=tuple(int(value) for value in payload["family_stress_sizes"]),
        multipref_family_definition=str(payload["multipref_family_definition"]),
        webcrowd25k_peer_family_definition=str(payload["webcrowd25k_peer_family_definition"]),
        webcrowd25k_reference_family_definition=str(
            payload["webcrowd25k_reference_family_definition"]
        ),
        dataset_union_policy=str(payload["dataset_union_policy"]),
        secondary_analysis_policy=str(payload["secondary_analysis_policy"]),
    )
    policy.validate()
    return policy
