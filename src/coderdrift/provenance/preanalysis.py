"""Real-outcome pre-analysis lock construction."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from coderdrift.provenance.manifest import sha256_file

HASHED_INPUTS = (
    "profiles/multipref_overall_peer.json",
    "profiles/webcrowd_binary_reference.json",
    "profiles/webcrowd_peer_n500.json",
    "configs/multipref.yml",
    "configs/webcrowd25k_peer.yml",
    "configs/webcrowd25k_reference.yml",
    "src/coderdrift/io/multipref.py",
    "src/coderdrift/io/webcrowd25k.py",
    "src/coderdrift/eligibility.py",
    "src/coderdrift/metrics/agreement.py",
    "src/coderdrift/metrics/peer.py",
    "src/coderdrift/metrics/reference.py",
    "src/coderdrift/temporal/pelt.py",
    "src/coderdrift/temporal/support.py",
    "src/coderdrift/audit.py",
)


def _commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def build_lock(root: Path) -> dict[str, Any]:
    source_paths = {
        "multipref_parquet": root / "data/external/multipref-train.parquet",
        "webcrowd25k_archive": root / "data/external/webcrowd25k.zip",
    }
    missing = [name for name, path in source_paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing lawfully acquired inputs: {missing}")
    return {
        "schema_version": "coderdrift-real-outcome-lock-1",
        "lock_basis_commit": _commit(root),
        "lock_date_utc": "2026-08-07",
        "observational_temporal_outcomes_inspected_before_lock": False,
        "post_lock_profile_retuning_permitted": False,
        "source_hashes": {name: sha256_file(path) for name, path in sorted(source_paths.items())},
        "production_input_hashes": {path: sha256_file(root / path) for path in HASHED_INPUTS},
        "primary_families": {
            "multipref_overall_peer": {
                "dimension": "overall",
                "minimum_sequence_length": 250,
                "family_size": 64,
                "membership": "all evaluators with at least 250 retained overall annotations",
                "profile_id": "multipref_overall_peer",
            },
            "webcrowd25k_binary_reference": {
                "dimension": "relevance_binary",
                "minimum_sequence_length": 250,
                "family_size": 28,
                "membership": (
                    "all workers with at least 250 retained annotations and complete TREC linkage"
                ),
                "profile_id": "webcrowd_binary_reference",
            },
            "webcrowd25k_peer": {
                "dimension": "relevance_ordinal",
                "minimum_sequence_length": 500,
                "family_size": 17,
                "membership": "all workers with at least 500 retained four-level annotations",
                "profile_id": "webcrowd_peer_n500",
            },
        },
        "dataset_union": {
            "dataset": "webcrowd25k",
            "members": ["webcrowd25k_binary_reference", "webcrowd25k_peer"],
            "declared_sequence_memberships": 45,
            "maximum_false_alert_probability": 0.10,
            "comparison_categories": ["neither", "peer_only", "reference_only", "both"],
        },
        "exclusion_rules": {
            "multipref": [
                "missing_evaluator",
                "missing_timestamp",
                "invalid_timestamp",
                "invalid_ordinal_label",
                "ambiguous_duplicate_decision_hard_failure",
            ],
            "webcrowd25k": [
                "missing_worker_id",
                "missing_item_identifier",
                "missing_label",
                "no_response_label_minus_one",
                "missing_start_time",
                "invalid_start_time",
                "ambiguous_duplicate_decision_hard_failure",
                "incomplete_trec_linkage_hard_failure",
            ],
        },
        "reference_mapping": {
            "crowd_0_1": "nonrelevant",
            "crowd_2_3": "relevant",
            "trec_minus2_0": "nonrelevant",
            "trec_1_2_3_4": "relevant",
            "language": "fallible external assessor judgments; never ground truth",
        },
        "secondary_analyses": {
            "multipref_dimensions": ["helpful", "truthful", "harmless"],
            "multipref_subgroups": ["normal", "expert"],
            "case_mix": (
                "prespecified pre-annotation strata only; unadjusted analysis remains primary"
            ),
            "web_peer_n250_to_499": "descriptive or exploratory only",
        },
        "figure_schemas": {
            "figure_1_workflow": [
                "validated input",
                "descriptive mode",
                "exploratory mode",
                "profile compatibility",
                "calibrated primary mode",
                "bounded evidence report",
            ],
            "figure_2_calibration_lifecycle": [
                "prospective design",
                "development seeds",
                "immutable profile",
                "locked seeds",
                "sequence bound",
                "family bound",
                "dataset-union bound",
            ],
            "figure_3_multipref": [
                "eligibility workload",
                "overall peer temporal profiles",
                "effect and support",
                "case-mix sensitivity",
            ],
            "figure_4_web_correspondence": [
                "neither_peer_only_reference_only_both",
                "direction",
                "location distance",
                "effect magnitude",
                "reference-noise warning",
            ],
        },
        "table_schemas": {
            "table_1_prior_tools": "locked primary-source capability matrix",
            "table_2_profiles": "three profile definitions and validated minima",
            "table_3_results": "locked benchmark plus bounded real-data role summary",
        },
        "forbidden_outcome_actions": [
            "lower minimum sequence lengths",
            "retune penalties, effect thresholds, or support thresholds",
            "change primary dimensions or family membership",
            "change figure or table schemas in response to favorable or unfavorable outcomes",
            "suppress null, negative, unstable, or reference-only findings",
        ],
    }
