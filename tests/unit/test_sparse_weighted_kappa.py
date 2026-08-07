from __future__ import annotations

import pandas as pd
import pytest

from coderdrift.metrics.agreement import mean_pairwise_weighted_kappa


def test_sparse_weighted_kappa_matches_two_coder_reference() -> None:
    frame = pd.DataFrame(
        {
            "dimension": ["d"] * 6,
            "item_id": ["i1", "i1", "i2", "i2", "i3", "i3"],
            "coder_id": ["a", "b", "a", "b", "a", "b"],
            "label": [0, 0, 1, 2, 2, 1],
        }
    )
    expected = ((2 / 3) - (5 / 9)) / (1 - (5 / 9))
    assert mean_pairwise_weighted_kappa(frame, (0, 1, 2)) == pytest.approx(expected)


def test_sparse_family_does_not_create_nonoverlap_pairs() -> None:
    frame = pd.DataFrame(
        {
            "dimension": ["d"] * 4,
            "item_id": ["i1", "i1", "i2", "i2"],
            "coder_id": ["a", "b", "c", "d"],
            "label": [0, 0, 1, 1],
        }
    )
    assert mean_pairwise_weighted_kappa(frame, (0, 1)) == 1.0
