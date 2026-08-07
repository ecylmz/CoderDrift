from __future__ import annotations

import json
from pathlib import Path

from coderdrift.provenance.preanalysis import build_lock


def test_preanalysis_lock_freezes_channel_roles_without_outcomes() -> None:
    root = Path.cwd()
    sources = (
        root / "data/external/multipref-train.parquet",
        root / "data/external/webcrowd25k.zip",
    )
    lock = (
        build_lock(root)
        if all(path.is_file() for path in sources)
        else json.loads((root / "locks/real_outcome_preanalysis.json").read_text(encoding="utf-8"))
    )
    assert set(lock["source_hashes"]) == {"multipref_parquet", "webcrowd25k_archive"}
    assert lock["observational_temporal_outcomes_inspected_before_lock"] is False
    assert lock["post_lock_profile_retuning_permitted"] is False
    families = lock["primary_families"]
    assert families["multipref_overall_peer"]["minimum_sequence_length"] == 250
    assert families["webcrowd25k_binary_reference"]["minimum_sequence_length"] == 250
    assert families["webcrowd25k_peer"]["minimum_sequence_length"] == 500
    assert len(lock["figure_schemas"]) == 4
    assert len(lock["table_schemas"]) == 3
