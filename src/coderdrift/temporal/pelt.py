"""Production wrapper around the frozen Phase 0 PELT semantics."""

from __future__ import annotations

import numpy as np

from coderdrift.phase0.detection import DetectionConfig, DetectionResult, detect_pelt


def detect(
    values: np.ndarray, *, penalty_multiplier: float, practical_effect_threshold: float
) -> DetectionResult:
    return detect_pelt(
        values,
        DetectionConfig(penalty_multiplier, practical_effect_threshold),
    )
