"""Regression tests for strict schema validation and Phase 0 metrics."""

import numpy as np
import pandas as pd
import pytest

from coderdrift.phase0.metrics import (
    peer_discordance_array,
    peer_discordance_long,
    reference_error_array,
)
from coderdrift.phase0.schema import SchemaError, validate_long_form


def canonical_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["i1", "i1", "i2", "i2"],
            "coder_id": ["a", "b", "a", "b"],
            "label": [0, 1, 2, 2],
            "sequence": [1, 1, 2, 2],
        }
    )


def test_schema_and_known_peer_distances() -> None:
    frame = canonical_frame()
    summary = validate_long_form(frame, label_type="ordinal", label_order=(0, 1, 2))
    assert summary.rows == 4
    assert summary.minimum_overlap == 2
    result = peer_discordance_long(frame, (0, 1, 2))
    assert result["peer_discordance"].tolist() == [0.5, 0.5, 0.0, 0.0]


@pytest.mark.parametrize(
    ("column", "message"),
    [("coder_id", "Missing required"), ("sequence", "Missing required")],
)
def test_schema_fails_loudly_for_missing_identifiers(column: str, message: str) -> None:
    with pytest.raises(SchemaError, match=message):
        validate_long_form(canonical_frame().drop(columns=column), label_type="nominal")


def test_schema_rejects_duplicate_decisions_and_invalid_order() -> None:
    duplicate = pd.concat([canonical_frame(), canonical_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaError, match="Duplicate coder-item"):
        validate_long_form(duplicate, label_type="ordinal", label_order=(0, 1, 2))
    with pytest.raises(SchemaError, match="label_order"):
        validate_long_form(canonical_frame(), label_type="ordinal", label_order=None)


def test_array_metrics_use_declared_full_scale() -> None:
    labels = np.array([[0, 1, 0], [1, 1, 1], [2, 1, 2]])
    peer = peer_discordance_array(labels, 0, categories=4)
    reference = reference_error_array(labels, np.array([0, 2, 3]), 0, categories=4)
    np.testing.assert_allclose(peer, [1 / 6, 0, 1 / 6])
    np.testing.assert_allclose(reference, [0, 1 / 3, 1 / 3])
