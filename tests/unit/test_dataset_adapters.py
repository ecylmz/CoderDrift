from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from coderdrift.io.acquisition import extract_webcrowd
from coderdrift.io.multipref import prepare_multipref
from coderdrift.io.webcrowd25k import prepare_webcrowd25k


def test_multipref_adapter_excludes_text_and_pseudonymizes(tmp_path: Path) -> None:
    annotation = {
        "evaluator": "raw-user",
        "timestamp": "2026-01-01T00:00:00Z",
        "overall_pref": "Tie",
        "helpful_pref": "Tie",
        "truthful_pref": "Tie",
        "harmless_pref": "Tie",
    }
    source = pd.DataFrame(
        [
            {
                "comparison_id": "c1",
                "source": "fixture",
                "category": "easy",
                "text": "must not survive",
                "normal_worker_annotations": [annotation],
                "expert_worker_annotations": [],
            }
        ]
    )
    path = tmp_path / "multipref.parquet"
    source.to_parquet(path, index=False)
    metadata = prepare_multipref(path, tmp_path / "derived")
    output = pd.read_parquet(tmp_path / "derived/multipref_canonical.parquet")
    assert "text" not in output
    assert "raw-user" not in set(output["coder_id"])
    assert set(output["dimension"]) == {"overall", "helpful", "truthful", "harmless"}
    assert metadata["rows"] == 4


def test_web_adapter_keeps_peer_and_reference_scales_separate(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    pd.DataFrame(
        [
            {
                "wid": "raw-worker",
                "tid": 1,
                "did": "DOC1",
                "mapping": "m1",
                "label": 3,
                "start": "Mon Jan 01 00:00:00 PDT 2018",
                "ID": 1,
                "design": "d1",
            }
        ]
    ).to_csv(archive_dir / "crowd_judgements.csv", index=False)
    (archive_dir / "gold_judgements.txt").write_text("1 0 DOC1 0\n", encoding="utf-8")
    archive = tmp_path / "web.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("placeholder", "fixture")
    metadata = prepare_webcrowd25k(archive_dir, archive, tmp_path / "derived")
    ordinal = pd.read_parquet(tmp_path / "derived/webcrowd25k_ordinal.parquet")
    binary = pd.read_parquet(tmp_path / "derived/webcrowd25k_binary_reference.parquet")
    assert ordinal.loc[0, "label"] == 3
    assert binary.loc[0, "label"] == "relevant"
    assert binary.loc[0, "gold_label"] == "nonrelevant"
    assert ordinal.loc[0, "coder_id"] != "raw-worker"
    assert metadata["rows"] == 1


def test_web_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape", "bad")
    try:
        extract_webcrowd(archive, tmp_path / "output")
    except RuntimeError as error:
        assert "unsafe path" in str(error)
    else:
        raise AssertionError("unsafe archive was accepted")
