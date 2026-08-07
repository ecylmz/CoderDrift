from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coderdrift.config import AuditConfig
from coderdrift.metrics import agreement, peer_discordance, reference_error
from coderdrift.schema import AnnotationDataset, SchemaError


def config(**updates: object) -> AuditConfig:
    payload: dict[str, object] = {
        "data": "unused.csv",
        "label_type": "nominal",
        "ordering": "sequence",
        "dimension": "overall",
        "requested_mode": "descriptive",
        "evidence_channel": "peer",
    }
    payload.update(updates)
    return AuditConfig.model_validate(payload)


def panel(labels: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(labels, columns=["item_id", "coder_id", "label", "sequence"])


def test_perfect_nominal_agreement_is_one() -> None:
    frame = panel(
        [("i1", "a", "yes", 1), ("i1", "b", "yes", 1), ("i2", "a", "no", 2), ("i2", "b", "no", 2)]
    )
    data = AnnotationDataset.from_frame(frame, config())
    result = agreement(data.frame, label_order=("no", "yes"), label_type="nominal")
    assert result["percent_agreement"] == 1.0
    assert result["gwet_ac1"] == pytest.approx(1.0)
    assert result["krippendorff_alpha"] == pytest.approx(1.0)


def test_nominal_relabeling_invariance() -> None:
    frame = panel(
        [("i1", "a", "x", 1), ("i1", "b", "y", 1), ("i2", "a", "y", 2), ("i2", "b", "y", 2)]
    )
    first = AnnotationDataset.from_frame(frame, config()).frame
    renamed = frame.replace({"x": "blue", "y": "amber"})
    second = AnnotationDataset.from_frame(renamed, config()).frame
    a = agreement(first, label_order=("x", "y"), label_type="nominal")
    b = agreement(second, label_order=("blue", "amber"), label_type="nominal")
    assert a["gwet_ac1"] == pytest.approx(b["gwet_ac1"])
    assert a["krippendorff_alpha"] == pytest.approx(b["krippendorff_alpha"])


def test_nominal_temporal_distances_are_zero_or_one_and_relabeling_invariant() -> None:
    frame = panel(
        [
            ("i1", "a", "x", 1),
            ("i1", "b", "z", 1),
            ("i1", "c", "y", 1),
        ]
    ).assign(dimension="overall", gold_label="z")
    original_peer = peer_discordance(
        frame,
        label_order=("x", "y", "z"),
        label_type="nominal",
    )
    original_reference = reference_error(
        frame,
        label_order=("x", "y", "z"),
        label_type="nominal",
    )
    renamed = frame.replace({"x": "red", "y": "blue", "z": "green"})
    renamed_peer = peer_discordance(
        renamed,
        label_order=("green", "red", "blue"),
        label_type="nominal",
    )
    renamed_reference = reference_error(
        renamed,
        label_order=("green", "red", "blue"),
        label_type="nominal",
    )
    np.testing.assert_allclose(original_peer["peer_discordance"], 1.0)
    np.testing.assert_allclose(
        original_peer["peer_discordance"], renamed_peer["peer_discordance"]
    )
    np.testing.assert_allclose(original_reference["reference_error"], [1.0, 0.0, 1.0])
    np.testing.assert_allclose(
        original_reference["reference_error"], renamed_reference["reference_error"]
    )


def test_ordinal_reversal_invariance() -> None:
    frame = panel([("i1", "a", 0, 1), ("i1", "b", 1, 1), ("i2", "a", 2, 2), ("i2", "b", 2, 2)])
    ordinal = config(label_type="ordinal", label_order=(0, 1, 2))
    original = AnnotationDataset.from_frame(frame, ordinal).frame
    reversed_frame = frame.assign(label=2 - frame["label"])
    reversed_data = AnnotationDataset.from_frame(reversed_frame, ordinal).frame
    a = agreement(original, label_order=(0, 1, 2), label_type="ordinal")
    b = agreement(reversed_data, label_order=(0, 1, 2), label_type="ordinal")
    assert a["gwet_ac2"] == pytest.approx(b["gwet_ac2"])
    assert a["krippendorff_alpha"] == pytest.approx(b["krippendorff_alpha"])


def test_peer_discordance_uses_all_available_peers() -> None:
    frame = panel([("i1", "a", 0, 1), ("i1", "b", 1, 1), ("i1", "c", 2, 1)])
    data = AnnotationDataset.from_frame(frame, config(label_type="ordinal", label_order=(0, 1, 2)))
    values = peer_discordance(data.frame, label_order=(0, 1, 2)).set_index("coder_id")
    assert values.loc["a", "peer_discordance"] == pytest.approx(0.75)
    assert values.loc["b", "peer_discordance"] == pytest.approx(0.5)
    assert values.loc["c", "peer_discordance"] == pytest.approx(0.75)
    assert set(values["peer_count"]) == {2}


def test_reference_error_is_not_peer_consensus() -> None:
    frame = panel([("i1", "a", 0, 1), ("i1", "b", 0, 1)]).assign(gold_label=1)
    reference_config = config(
        label_type="ordinal",
        label_order=(0, 1),
        evidence_channel="reference",
        reference={
            "provenance": "test reference",
            "annotators_saw_reference": False,
            "independent": True,
            "expected_fallibility": "fallible test fixture",
        },
    )
    data = AnnotationDataset.from_frame(frame, reference_config)
    values = reference_error(data.frame, label_order=(0, 1))
    assert np.all(values["reference_error"] == 1.0)


def test_metric_channel_validation_errors_are_clear() -> None:
    frame = panel([("i1", "a", "x", 1), ("i1", "b", "x", 1)])
    with pytest.raises(ValueError, match="absent from declared scale"):
        peer_discordance(frame.assign(dimension="overall"), label_order=("y", "z"))
    with pytest.raises(ValueError, match="at least two"):
        peer_discordance(frame.assign(dimension="overall"), label_order=("x",))
    no_overlap = panel([("i1", "a", "x", 1), ("i2", "b", "x", 1)]).assign(dimension="overall")
    with pytest.raises(ValueError, match="overlapping item"):
        peer_discordance(no_overlap, label_order=("x", "y"))

    with pytest.raises(ValueError, match="is absent"):
        reference_error(
            frame.assign(dimension="overall"),
            label_order=("x", "y"),
            reference_column="missing",
        )
    with pytest.raises(ValueError, match="absent from declared scale"):
        reference_error(
            frame.assign(dimension="overall", gold_label="z"),
            label_order=("x", "y"),
            reference_column="gold_label",
        )
    with pytest.raises(ValueError, match="at least two"):
        reference_error(
            frame.assign(dimension="overall", gold_label="x"),
            label_order=("x",),
            reference_column="gold_label",
        )


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda frame: frame.drop(columns="item_id"), "missing required columns"),
        (lambda frame: pd.concat([frame, frame.iloc[[0]]]), "duplicate coder-item"),
        (
            lambda frame: pd.concat(
                [
                    frame,
                    pd.DataFrame([{"item_id": "i2", "coder_id": "a", "label": "x", "sequence": 1}]),
                ]
            ),
            "unique within coder",
        ),
    ],
)
def test_schema_fails_loudly(mutator: object, message: str) -> None:
    base = panel([("i1", "a", "x", 1), ("i1", "b", "x", 1)])
    with pytest.raises(SchemaError, match=message):
        AnnotationDataset.from_frame(mutator(base), config())  # type: ignore[operator]
