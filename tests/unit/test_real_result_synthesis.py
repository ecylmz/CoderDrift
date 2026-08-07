"""Regression tests for aggregate-result synthesis helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_analysis_module():
    path = Path(__file__).resolve().parents[2] / "scripts/analyze_real_results.py"
    spec = importlib.util.spec_from_file_location("analyze_real_results", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_locked_original_counts_use_primary_audit_decisions() -> None:
    module = _load_analysis_module()
    changes = pd.DataFrame(
        {
            "permitted_mode": ["primary", "primary", "exploratory"],
            "raw_candidate": [True, True, True],
            "primary_alert": [True, False, False],
        }
    )

    assert module.locked_original_counts(changes) == (2, 2, 1)


def test_public_correspondence_removes_dataset_pseudonyms() -> None:
    module = _load_analysis_module()
    frame = pd.DataFrame(
        {
            "coder_id": ["hash-a", "hash-b", "hash-c"],
            "peer_supported": [True, False, True],
            "category": ["both", "peer_unsupported", "neither"],
        }
    )
    public = module.public_correspondence(frame)
    assert "coder_id" not in public
    assert list(public["sequence_alias"]) == ["W01", "U01", "W02"]
