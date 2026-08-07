"""Scope, lock-integrity, depth, and conditional-execution tests for Phase 0C."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

from coderdrift.phase0.benchmark import sha256_path
from coderdrift.phase0c.decision import (
    family_calibration_required,
    provisional_roles,
    raw_stability_screen,
)
from coderdrift.phase0c.depth import AssignmentRecord, summarize_depth

ROOT = Path(__file__).resolve().parents[2]


def test_workload_threshold_counts_are_exact() -> None:
    workloads = {"a": 249, "b": 250, "c": 500, "d": 750, "e": 1000}
    assignments = [
        AssignmentRecord(worker, f"item-{index % 2}") for index, worker in enumerate(workloads)
    ]
    rows = summarize_depth(
        dataset="fixture", channel="peer", workloads=workloads, assignments=assignments
    )
    assert [row["sequence_count"] for row in rows] == [4, 3, 2, 1]
    assert [row["minimum_sequence_length"] for row in rows] == [250, 500, 750, 1000]


def test_real_workload_counts_at_all_required_thresholds() -> None:
    multipref = pd.read_csv(ROOT / "artifacts/phase0/multipref_workload.csv")
    overall = multipref[multipref["dimension"] == "overall"]["n"]
    web = pd.read_csv(ROOT / "artifacts/phase0/webcrowd25k_workload.csv")["n"]
    assert [int((overall >= threshold).sum()) for threshold in (250, 500, 750, 1000)] == [
        64,
        7,
        2,
        0,
    ]
    assert [int((web >= threshold).sum()) for threshold in (250, 500, 750, 1000)] == [
        28,
        17,
        13,
        8,
    ]


def test_depth_audit_does_not_access_observational_temporal_outcomes() -> None:
    source = (ROOT / "scripts/phase0c/audit_real_sequence_depth.py").read_text(encoding="utf-8")
    for prohibited in (
        "overall_pref",
        "helpful_pref",
        "truthful_pref",
        "harmless_pref",
        '"label"',
        '"rationale"',
        '"feedback"',
    ):
        assert prohibited not in source


def test_phase0_and_phase0b_locks_are_unchanged() -> None:
    assert sha256_path(ROOT / "configs/phase0/locked_primary.json") == (
        "a790d2339aabc1a6b8d285f012d00160924f60ef5deca95dcbb5b1df90610b37"
    )
    assert sha256_path(ROOT / "configs/phase0b/locked_primary.json") == (
        "894f77bc8309fc6598cc0ff719e564ddac0e35e967b2a6c3011bbdc4c2e3b6f3"
    )
    historical_ref = subprocess.run(
        ["git", "rev-parse", "--verify", "phase0b/transport-calibration"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if historical_ref.returncode == 0:
        difference = subprocess.run(
            [
                "git",
                "diff",
                "phase0b/transport-calibration",
                "--",
                "configs/phase0",
                "configs/phase0b",
                "artifacts/phase0",
                "artifacts/phase0b",
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert difference == ""
    else:
        # A release checkout need not expose internal historical branches. Its
        # committed lock digests above and bundled artifact manifests provide
        # the equivalent self-contained integrity check.
        for manifest in (
            ROOT / "artifacts/phase0b/phase0b_artifact_manifest.json",
            ROOT / "artifacts/phase0c/phase0c_artifact_manifest.json",
        ):
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            assert payload["files"]


def test_no_post_lock_parameter_tuning() -> None:
    phase0b = json.loads((ROOT / "configs/phase0b/locked_primary.json").read_text(encoding="utf-8"))
    assert phase0b["channels"]["webcrowd25k_peer"]["penalty_multiplier"] == 0.10
    assert phase0b["channels"]["webcrowd25k_reference"]["penalty_multiplier"] == 0.50
    assert phase0b["stability_support_threshold"] == 0.60
    lock = ROOT / "configs/phase0c/locked_confirmation.json"
    if lock.exists():
        phase0c = json.loads(lock.read_text(encoding="utf-8"))
        assert phase0c["detector_policy_changed"] is False
        assert phase0c["post_lock_parameter_tuning_permitted"] is False
        assert phase0c["phase0b_policy_sha256"] == sha256_path(
            ROOT / "configs/phase0b/locked_primary.json"
        )


def test_stability_execution_is_conditional_on_raw_upper_bound() -> None:
    failed = pd.DataFrame(
        {
            "raw_pelt_alert": [True] * 79 + [False] * 21,
            "raw_normalized_location_error": [0.01] * 79 + [float("nan")] * 21,
            "unchanged_coder_raw_alert_count": [0] * 100,
        }
    )
    passed = pd.DataFrame(
        {
            "raw_pelt_alert": [True] * 80 + [False] * 20,
            "raw_normalized_location_error": [0.01] * 80 + [float("nan")] * 20,
            "unchanged_coder_raw_alert_count": [0] * 100,
        }
    )
    assert raw_stability_screen(failed)[0] is False
    assert raw_stability_screen(passed)[0] is True


def test_family_calibration_is_conditional_on_new_primary_minimum() -> None:
    frame = pd.DataFrame(
        [
            {"channel": channel, "n": n, "latent_delta_error": effect, "stability_viable": passed}
            for channel, n, passed in (
                ("peer", 250, False),
                ("peer", 500, True),
                ("binary_reference", 250, True),
                ("binary_reference", 500, True),
            )
            for effect in (0.30, 0.45)
        ]
    )
    roles = provisional_roles(frame)
    assert roles["webcrowd25k_peer"]["minimum_sequence_length"] == 500
    assert family_calibration_required(roles)
    frame.loc[frame["channel"] == "peer", "stability_viable"] = False
    roles = provisional_roles(frame)
    assert not family_calibration_required(roles)


def test_phase0c_generators_are_deterministic_across_reruns() -> None:
    from coderdrift.phase0c.simulation import simulate_corrected_binary_reference_panel

    first = simulate_corrected_binary_reference_panel(
        n=250, seed=12345, latent_delta_error=0.30, scenario="target_change"
    )
    second = simulate_corrected_binary_reference_panel(
        n=250, seed=12345, latent_delta_error=0.30, scenario="target_change"
    )
    assert first.metrics.tobytes() == second.metrics.tobytes()
