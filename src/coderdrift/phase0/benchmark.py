"""Shared deterministic benchmark utilities for the Phase 0 decision."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import binomtest  # type: ignore[import-untyped]

from coderdrift.phase0.detection import DetectionConfig, DetectionResult, detect_pelt
from coderdrift.phase0.metrics import (
    case_mix_residualized,
    peer_discordance_array,
    reference_error_array,
)
from coderdrift.phase0.simulation import SimulatedPanel

EvidenceChannel = Literal["peer", "reference"]


@dataclass(frozen=True)
class BinomialEstimate:
    """Binomial proportion with an exact two-sided 95% interval."""

    successes: int
    trials: int
    estimate: float
    lower_95: float
    upper_95: float


def binomial_estimate(successes: int, trials: int) -> BinomialEstimate:
    """Return a non-asymptotic Monte Carlo uncertainty summary."""
    if not 0 <= successes <= trials or trials < 1:
        raise ValueError("successes and trials must define a non-empty binomial sample")
    interval = binomtest(successes, trials).proportion_ci(confidence_level=0.95, method="exact")
    return BinomialEstimate(
        successes=successes,
        trials=trials,
        estimate=successes / trials,
        lower_95=float(interval.low),
        upper_95=float(interval.high),
    )


def scalar_sequence(
    panel: SimulatedPanel,
    coder_index: int,
    channel: EvidenceChannel,
    *,
    case_mix_adjusted: bool = False,
) -> np.ndarray:
    """Construct the prespecified bounded scalar detector input."""
    if channel == "peer":
        values = peer_discordance_array(panel.labels, coder_index, categories=panel.categories)
    elif channel == "reference":
        values = reference_error_array(
            panel.labels, panel.reference, coder_index, categories=panel.categories
        )
    else:
        raise ValueError(f"Unsupported evidence channel: {channel}")
    if case_mix_adjusted:
        return case_mix_residualized(values, panel.difficulty_predefined)
    return values


def detect_panel(
    panel: SimulatedPanel,
    config: DetectionConfig,
    channel: EvidenceChannel,
    *,
    case_mix_adjusted: bool = False,
) -> tuple[DetectionResult, ...]:
    """Apply one frozen detector independently to every coder sequence."""
    return tuple(
        detect_pelt(
            scalar_sequence(
                panel,
                coder,
                channel,
                case_mix_adjusted=case_mix_adjusted,
            ),
            config,
        )
        for coder in range(panel.labels.shape[1])
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically for immutable configuration hashes."""
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def write_json(path: Path, value: Any) -> None:
    """Write deterministic machine-readable output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(value))


def sha256_path(path: Path) -> str:
    """Hash a file without normalizing its bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_as_dict(config: DetectionConfig) -> dict[str, float]:
    """Expose the frozen detector fields for result manifests."""
    return {key: float(value) for key, value in asdict(config).items()}
