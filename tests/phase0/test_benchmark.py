"""Tests for benchmark summaries and declared-scale sequence construction."""

import json

import numpy as np
import pytest

from coderdrift.phase0.benchmark import (
    binomial_estimate,
    canonical_json_bytes,
    config_as_dict,
    detect_panel,
    scalar_sequence,
    sha256_path,
    write_json,
)
from coderdrift.phase0.detection import DetectionConfig
from coderdrift.phase0.simulation import SimulationSpec, simulate_panel


def test_binomial_and_deterministic_json_helpers(tmp_path: pytest.TempPathFactory) -> None:
    estimate = binomial_estimate(5, 10)
    assert estimate.estimate == 0.5
    assert estimate.lower_95 < estimate.estimate < estimate.upper_95
    with pytest.raises(ValueError, match="binomial"):
        binomial_estimate(2, 1)
    payload = {"z": 1, "a": 2}
    path = tmp_path / "value.json"  # type: ignore[operator]
    write_json(path, payload)
    assert path.read_bytes() == canonical_json_bytes(payload)
    assert json.loads(path.read_text()) == payload
    assert len(sha256_path(path)) == 64


def test_scalar_channels_adjustment_and_panel_detection() -> None:
    panel = simulate_panel(SimulationSpec("S1", n=50, seed=91, categories=5))
    peer = scalar_sequence(panel, 0, "peer")
    reference = scalar_sequence(panel, 0, "reference")
    adjusted = scalar_sequence(panel, 0, "peer", case_mix_adjusted=True)
    assert peer.shape == reference.shape == adjusted.shape == (50,)
    assert np.max(peer) <= 1
    config = DetectionConfig(0.02, 0.04)
    assert len(detect_panel(panel, config, "peer")) == 5
    assert config_as_dict(config) == {
        "penalty_multiplier": 0.02,
        "effect_threshold": 0.04,
    }
    with pytest.raises(ValueError, match="Unsupported evidence"):
        scalar_sequence(panel, 0, "bad")  # type: ignore[arg-type]
