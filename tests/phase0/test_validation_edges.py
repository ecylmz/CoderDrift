"""Fail-loud and edge-condition coverage for the retained Phase 0 core."""

import numpy as np
import pandas as pd
import pytest

from coderdrift.phase0.detection import DetectionConfig, detect_pelt, minimum_segment_length
from coderdrift.phase0.falsification import (
    block_permutation,
    circular_shift,
    pseudo_time,
    restricted_within_stratum_permutation,
)
from coderdrift.phase0.metrics import (
    case_mix_residualized,
    normalized_ordinal_distance,
    peer_discordance_array,
    peer_discordance_long,
    reference_error_array,
    reference_error_long,
)
from coderdrift.phase0.resampling import (
    breakpoint_stability_region,
    item_cluster_bootstrap,
    moving_block_sample,
    segmentwise_block_bootstrap,
)
from coderdrift.phase0.schema import SchemaError, validate_long_form
from coderdrift.phase0.simulation import SimulationSpec, simulate_panel


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["i1", "i1", "i2", "i2"],
            "coder_id": ["a", "b", "a", "b"],
            "label": [0, 1, 1, 1],
            "gold_label": [0, 0, 1, 1],
            "sequence": [1, 1, 2, 2],
            "annotation_time": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
        }
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: frame.assign(label_type="bad"), "label_type"),
        (lambda frame: frame.assign(label=[0, 1, 1, None]), "contains missing"),
        (lambda frame: frame.assign(sequence=[1, 1, 0, 2]), "positive integers"),
        (lambda frame: frame.assign(sequence=[1, 1, 1.5, 2]), "positive integers"),
        (lambda frame: frame.assign(sequence=[1, 1, 1, 1]), "unique within coder"),
        (lambda frame: frame.assign(annotation_time=[10**30] * 4), "timestamps"),
    ],
)
def test_schema_failure_modes(mutation: object, message: str) -> None:
    frame = mutation(valid_frame())  # type: ignore[operator]
    label_type = "bad" if "label_type" in frame else "ordinal"
    with pytest.raises(SchemaError, match=message):
        validate_long_form(frame, label_type=label_type, label_order=(0, 1))


def test_schema_additional_contract_failures() -> None:
    with pytest.raises(SchemaError, match="empty"):
        validate_long_form(valid_frame().iloc[:0], label_type="nominal")
    with pytest.raises(SchemaError, match="Labels absent"):
        validate_long_form(valid_frame(), label_type="ordinal", label_order=(0,))
    with pytest.raises(SchemaError, match="duplicates"):
        validate_long_form(valid_frame(), label_type="ordinal", label_order=(0, 1, 1))
    no_overlap = valid_frame().assign(item_id=["i1", "i2", "i3", "i4"])
    with pytest.raises(SchemaError, match="at least two coders"):
        validate_long_form(no_overlap, label_type="ordinal", label_order=(0, 1))


def test_metric_failure_modes_and_reference_long() -> None:
    with pytest.raises(ValueError, match="at least two"):
        normalized_ordinal_distance(np.array([0]), np.array([0]), categories=1)
    with pytest.raises(ValueError, match="identical shapes"):
        normalized_ordinal_distance(np.array([0]), np.array([0, 1]), categories=2)
    with pytest.raises(ValueError, match="at-least-two"):
        peer_discordance_array(np.array([0, 1]), 0, categories=2)
    with pytest.raises(IndexError, match="bounds"):
        peer_discordance_array(np.ones((2, 2)), 3, categories=2)
    with pytest.raises(ValueError, match="category range"):
        peer_discordance_array(np.array([[0, 2], [1, 1]]), 0, categories=2)
    labels = np.array([[0, 1], [1, 1]])
    with pytest.raises(ValueError, match="exactly one"):
        reference_error_array(labels, np.array([0]), 0, categories=2)
    with pytest.raises(IndexError, match="bounds"):
        reference_error_array(labels, np.array([0, 1]), 4, categories=2)
    with pytest.raises(ValueError, match="category range"):
        reference_error_array(labels, np.array([0, 2]), 0, categories=2)
    output = reference_error_long(valid_frame(), (0, 1))
    assert output["reference_error"].tolist() == [0.0, 1.0, 0.0, 0.0]


def test_long_metric_failures_and_case_mix() -> None:
    frame = valid_frame()
    with pytest.raises(SchemaError, match="Missing required"):
        peer_discordance_long(frame.drop(columns="sequence"), (0, 1))
    with pytest.raises(SchemaError, match="ambiguous"):
        peer_discordance_long(pd.concat([frame, frame.iloc[[0]]]), (0, 1))
    with pytest.raises(SchemaError, match="Labels absent"):
        peer_discordance_long(frame, (0,))
    with pytest.raises(SchemaError, match="gold_label"):
        reference_error_long(frame.drop(columns="gold_label"), (0, 1))
    inconsistent = frame.copy()
    inconsistent.loc[1, "gold_label"] = 1
    with pytest.raises(SchemaError, match="inconsistent"):
        reference_error_long(inconsistent, (0, 1))
    with pytest.raises(SchemaError, match="Labels absent"):
        reference_error_long(frame, (0,))
    values = np.array([0.0, 2.0, 10.0, 12.0])
    adjusted = case_mix_residualized(values, np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(adjusted, [5.0, 7.0, 5.0, 7.0])
    with pytest.raises(ValueError, match="identical shapes"):
        case_mix_residualized(values, np.array([0]))
    with pytest.raises(ValueError, match="missing"):
        case_mix_residualized(np.array([np.nan]), np.array([0]))


def test_detection_validation_and_no_alert() -> None:
    for config in (DetectionConfig(0, 0.1), DetectionConfig(1, 2)):
        with pytest.raises(ValueError):
            config.validate()
    with pytest.raises(ValueError, match="40"):
        minimum_segment_length(39)
    with pytest.raises(ValueError, match="one-dimensional"):
        detect_pelt(np.ones((40, 1)), DetectionConfig(1, 0.1))
    with pytest.raises(ValueError, match="missing"):
        detect_pelt(np.r_[np.ones(39), np.nan], DetectionConfig(1, 0.1))
    assert not detect_pelt(np.ones(50), DetectionConfig(1, 0.1)).alert


@pytest.mark.parametrize("scenario", ["S0", "S5", "S6", "S14", "S15"])
def test_all_required_simulation_scenarios(scenario: str) -> None:
    panel = simulate_panel(SimulationSpec(scenario, n=50, seed=4))  # type: ignore[arg-type]
    assert panel.labels.shape == (50, 5)
    assert len(panel.to_long_form()) == 250
    if scenario == "S14":
        assert panel.changed_coders == (0, 1, 2)


@pytest.mark.parametrize(
    "spec",
    [
        SimulationSpec("S0", n=20, seed=1),
        SimulationSpec("S0", n=50, seed=1, coders=2),
        SimulationSpec("S0", n=50, seed=1, categories=1),
        SimulationSpec("S0", n=50, seed=1, change_fraction=0.1),
        SimulationSpec("S0", n=50, seed=1, effect=0.9),
    ],
)
def test_simulation_spec_rejects_invalid_design(spec: SimulationSpec) -> None:
    with pytest.raises(ValueError):
        spec.validate()


def test_resampling_failure_modes_and_detected_region() -> None:
    rng = np.random.default_rng(3)
    values = np.r_[np.zeros(50), np.ones(50)]
    with pytest.raises(ValueError, match="block_length"):
        moving_block_sample(values, block_length=0, rng=rng)
    with pytest.raises(ValueError, match="internal"):
        segmentwise_block_bootstrap(values, 0, block_length=5, rng=rng)
    with pytest.raises(ValueError, match="Unsupported"):
        breakpoint_stability_region(
            values,
            DetectionConfig(0.1, 0.2),
            replicates=2,
            seed=2,
            block_length=4,
            method="bad",
        )
    region = breakpoint_stability_region(
        values,
        DetectionConfig(0.1, 0.2),
        replicates=20,
        seed=2,
        block_length=4,
    )
    assert region.support_probability > 0
    stable = breakpoint_stability_region(
        np.ones(100),
        DetectionConfig(1, 0.2),
        replicates=2,
        seed=2,
        block_length=4,
    )
    assert stable.lower is None
    with pytest.raises(ValueError, match="item_id"):
        item_cluster_bootstrap(pd.DataFrame({"x": [1]}), lambda frame: 1.0, replicates=1, seed=1)
    with pytest.raises(ValueError, match="positive"):
        item_cluster_bootstrap(valid_frame(), lambda frame: 1.0, replicates=0, seed=1)


def test_falsification_failure_modes_and_pseudo_time() -> None:
    values = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="identical"):
        restricted_within_stratum_permutation(values, np.ones(2), seed=1)
    with pytest.raises(ValueError, match="block_length"):
        block_permutation(values, block_length=0, seed=1)
    with pytest.raises(ValueError, match="empty"):
        circular_shift(np.array([]), offset=1)
    transformed = pseudo_time(values, seed=8)
    np.testing.assert_array_equal(np.sort(transformed), values)
