from __future__ import annotations

import pandas as pd


def test_correspondence_categories_are_mutually_exclusive() -> None:
    combinations = pd.DataFrame(
        {
            "peer": [False, True, False, True],
            "reference": [False, False, True, True],
        }
    )
    categories = [
        "both"
        if row.peer and row.reference
        else "peer_only"
        if row.peer
        else "reference_only"
        if row.reference
        else "neither"
        for row in combinations.itertuples(index=False)
    ]
    assert categories == ["neither", "peer_only", "reference_only", "both"]
