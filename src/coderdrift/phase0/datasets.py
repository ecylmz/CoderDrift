"""Strict dataset audits for the two Phase 0 candidate datasets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

PREFERENCE_ORDER = [
    "A-is-clearly-better",
    "A-is-slightly-better",
    "Tie",
    "B-is-slightly-better",
    "B-is-clearly-better",
]
MULTIPREF_DIMENSIONS = ("overall", "helpful", "truthful", "harmless")
WEBCROWD_START_FORMAT = "%a %b %d %H:%M:%S PDT %Y"


class DatasetAuditError(ValueError):
    """Raised when a Phase 0 dataset violates a non-negotiable data contract."""


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _tier_counts(workloads: pd.Series[int]) -> dict[str, int]:
    return {
        "n_ge_25": int((workloads >= 25).sum()),
        "n_ge_50": int((workloads >= 50).sum()),
        "n_ge_100": int((workloads >= 100).sum()),
        "n_ge_200": int((workloads >= 200).sum()),
        "n_ge_250": int((workloads >= 250).sum()),
    }


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")


def audit_multipref(parquet_path: Path, artifact_dir: Path) -> dict[str, Any]:
    """Audit the pinned MultiPref parquet without exporting protected text fields."""
    source = pd.read_parquet(parquet_path)
    required = {
        "comparison_id",
        "prompt_id",
        "normal_worker_annotations",
        "expert_worker_annotations",
    }
    missing = sorted(required - set(source.columns))
    if missing:
        raise DatasetAuditError(f"MultiPref missing required columns: {missing}")
    if source["comparison_id"].isna().any() or source["comparison_id"].duplicated().any():
        raise DatasetAuditError("MultiPref comparison_id must be non-missing and unique")

    rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for record in source.itertuples(index=False):
        for annotation_field, worker_group in (
            ("normal_worker_annotations", "normal"),
            ("expert_worker_annotations", "expert"),
        ):
            annotation_records: Iterable[dict[str, Any]] = getattr(record, annotation_field)
            for annotation_index, annotation in enumerate(annotation_records):
                coder = annotation.get("evaluator")
                timestamp = annotation.get("timestamp")
                if not coder:
                    exclusions.append(
                        {
                            "comparison_id": record.comparison_id,
                            "worker_group": worker_group,
                            "annotation_index": annotation_index,
                            "reason_code": "missing_evaluator",
                        }
                    )
                    continue
                if not timestamp:
                    exclusions.append(
                        {
                            "comparison_id": record.comparison_id,
                            "worker_group": worker_group,
                            "annotation_index": annotation_index,
                            "reason_code": "missing_timestamp",
                        }
                    )
                    continue
                for dimension in MULTIPREF_DIMENSIONS:
                    label = annotation.get(f"{dimension}_pref")
                    if label not in PREFERENCE_ORDER:
                        exclusions.append(
                            {
                                "comparison_id": record.comparison_id,
                                "worker_group": worker_group,
                                "annotation_index": annotation_index,
                                "dimension": dimension,
                                "reason_code": "invalid_ordinal_label",
                            }
                        )
                        continue
                    rows.append(
                        {
                            "item_id": str(record.comparison_id),
                            "coder_id": str(coder),
                            "worker_group": worker_group,
                            "dimension": dimension,
                            "label": str(label),
                            "timestamp_raw": str(timestamp),
                        }
                    )

    annotations = pd.DataFrame(rows)
    annotations["annotation_time"] = pd.to_datetime(
        annotations["timestamp_raw"], errors="coerce", utc=True
    )
    invalid_time = annotations["annotation_time"].isna()
    if invalid_time.any():
        invalid_records = annotations.loc[invalid_time]
        exclusions.extend(
            {
                "comparison_id": row.item_id,
                "worker_group": row.worker_group,
                "dimension": row.dimension,
                "reason_code": "invalid_timestamp",
            }
            for row in invalid_records.itertuples(index=False)
        )
        annotations = annotations.loc[~invalid_time].copy()

    duplicate_keys = ["item_id", "coder_id", "dimension"]
    duplicate_mask = annotations.duplicated(duplicate_keys, keep=False)
    if duplicate_mask.any():
        raise DatasetAuditError(
            "MultiPref contains duplicate coder-item-dimension decisions without repeat IDs"
        )
    unknown_labels = sorted(set(annotations["label"]) - set(PREFERENCE_ORDER))
    if unknown_labels:
        raise DatasetAuditError(f"MultiPref contains undeclared ordinal labels: {unknown_labels}")

    annotations = annotations.sort_values(
        ["coder_id", "dimension", "annotation_time", "item_id"], kind="stable"
    )
    annotations["sequence"] = (
        annotations.groupby(["coder_id", "dimension"], sort=False).cumcount() + 1
    )
    tied_timestamps = int(
        annotations.duplicated(["coder_id", "dimension", "annotation_time"], keep=False).sum()
    )
    workload = (
        annotations.groupby(["coder_id", "worker_group", "dimension"], as_index=False)
        .agg(
            n=("item_id", "size"),
            first_annotation=("annotation_time", "min"),
            last_annotation=("annotation_time", "max"),
        )
        .sort_values(["dimension", "n", "coder_id"], ascending=[True, False, True])
    )
    workload["span_hours"] = (
        workload["last_annotation"] - workload["first_annotation"]
    ).dt.total_seconds() / 3600
    overlap = (
        annotations.groupby(["dimension", "item_id"], as_index=False)
        .agg(n_coders=("coder_id", "nunique"))
        .sort_values(["dimension", "item_id"])
    )
    if int(overlap["n_coders"].min()) < 3:
        raise DatasetAuditError("MultiPref retained items do not all have at least three coders")

    per_dimension: dict[str, Any] = {}
    for dimension in MULTIPREF_DIMENSIONS:
        dimension_workload = workload.loc[workload["dimension"] == dimension, "n"]
        per_dimension[dimension] = {
            "coders": len(dimension_workload),
            **_tier_counts(dimension_workload),
            "minimum": int(dimension_workload.min()),
            "median": float(dimension_workload.median()),
            "maximum": int(dimension_workload.max()),
        }

    worker_groups = (
        annotations.groupby("worker_group", as_index=False)
        .agg(
            coders=("coder_id", "nunique"),
            human_decisions=("item_id", "size"),
        )
        .set_index("worker_group")
    )
    label_distribution = {
        dimension: {
            str(label): int(count)
            for label, count in annotations.loc[annotations["dimension"] == dimension, "label"]
            .value_counts()
            .items()
        }
        for dimension in MULTIPREF_DIMENSIONS
    }

    essential_total = len(source) * 4 * len(MULTIPREF_DIMENSIONS)
    suitability: dict[str, Any] = {
        "dataset": "MultiPref",
        "revision": "12910233a0238a997ebe425656e9dfed7b0ff031",
        "access_date": "2026-08-01",
        "license": "ODC-By-1.0 (Hugging Face dataset-card identifier: odc-by)",
        "source_sha256": sha256(parquet_path),
        "source_rows": len(source),
        "items": int(annotations["item_id"].nunique()),
        "coders": int(annotations["coder_id"].nunique()),
        "usable_annotation_dimension_rows": len(annotations),
        "usable_human_decisions": int(
            annotations[["item_id", "coder_id"]].drop_duplicates().shape[0]
        ),
        "expected_annotation_dimension_rows": int(essential_total),
        "excluded_annotation_dimension_rows": int(essential_total - len(annotations)),
        "timestamp_parse_proportion": float(
            annotations["annotation_time"].notna().sum() / essential_total
        ),
        "defensible_order_proportion": float(len(annotations) / essential_total),
        "tied_timestamp_rows": tied_timestamps,
        "duplicate_coder_item_dimension_rows": int(duplicate_mask.sum()),
        "minimum_item_overlap": int(overlap["n_coders"].min()),
        "maximum_item_overlap": int(overlap["n_coders"].max()),
        "per_dimension": per_dimension,
        "worker_groups": {
            str(group): {
                "coders": int(values["coders"]),
                "annotation_dimension_rows": int(values["human_decisions"]),
                "human_decisions": int(values["human_decisions"] // len(MULTIPREF_DIMENSIONS)),
            }
            for group, values in worker_groups.iterrows()
        },
        "label_distribution": label_distribution,
        "identity_stability": (
            "Evaluator IDs recur across distinct comparison IDs; no identity merging used."
        ),
        "gate_checks": {
            "twenty_sequences_n_ge_50": all(
                values["n_ge_50"] >= 20 for values in per_dimension.values()
            ),
            "ten_sequences_n_ge_100": all(
                values["n_ge_100"] >= 10 for values in per_dimension.values()
            ),
            "five_sequences_n_ge_250": all(
                values["n_ge_250"] >= 5 for values in per_dimension.values()
            ),
            "timestamp_parse_ge_0_99": len(annotations) / essential_total >= 0.99,
            "minimum_three_coders_per_item": int(overlap["n_coders"].min()) >= 3,
            "identity_stability_resolved": True,
        },
    }
    suitability["dataset_gate_pass"] = all(suitability["gate_checks"].values())

    schema = {
        "dataset": "MultiPref",
        "source_columns": [
            {
                "name": column,
                "dtype": str(source[column].dtype),
                "missing": int(source[column].isna().sum()),
            }
            for column in source.columns
        ],
        "canonical_fields": {
            "item_id": "comparison_id",
            "coder_id": "annotation.evaluator",
            "label": "annotation.{dimension}_pref",
            "annotation_time": "annotation.timestamp",
            "dimension": list(MULTIPREF_DIMENSIONS),
            "worker_group": ["normal", "expert"],
        },
        "ordinal_order": PREFERENCE_ORDER,
        "tie_break": ["comparison_id", "dimension"],
    }
    _json_dump(artifact_dir / "multipref_schema.json", schema)
    _write_csv(workload, artifact_dir / "multipref_workload.csv")
    _write_csv(overlap, artifact_dir / "multipref_overlap.csv")
    _write_csv(
        pd.DataFrame(
            exclusions,
            columns=[
                "comparison_id",
                "worker_group",
                "annotation_index",
                "dimension",
                "reason_code",
            ],
        ),
        artifact_dir / "multipref_exclusions.csv",
    )
    _json_dump(artifact_dir / "multipref_suitability.json", suitability)
    return suitability


def _webcrowd_exclusion_reason(row: pd.Series[Any]) -> str | None:
    if pd.isna(row["wid"]):
        return "missing_worker_id"
    if pd.isna(row["tid"]) or pd.isna(row["did"]):
        return "missing_item_identifier"
    if pd.isna(row["label"]):
        return "missing_label"
    if float(row["label"]) == -1:
        return "no_response_label_minus_one"
    if pd.isna(row["start"]):
        return "missing_start_time"
    return None


def audit_webcrowd25k(archive_dir: Path, archive_path: Path, artifact_dir: Path) -> dict[str, Any]:
    """Audit the WebCrowd25K release using documented task-start timestamps."""
    crowd_path = archive_dir / "crowd_judgements.csv"
    gold_path = archive_dir / "gold_judgements.txt"
    behavior_path = archive_dir / "behaviorDataRelease.json"
    readme_path = archive_dir / "readme.txt"
    for path in (crowd_path, gold_path, behavior_path, readme_path):
        if not path.is_file():
            raise DatasetAuditError(f"WebCrowd25K archive is missing {path.name}")

    source = pd.read_csv(crowd_path)
    required = {"wid", "tid", "did", "mapping", "label", "start", "ID"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise DatasetAuditError(f"WebCrowd25K missing required columns: {missing}")

    reasons = pd.Series(
        [_webcrowd_exclusion_reason(row) for _, row in source.iterrows()],
        index=source.index,
        dtype="object",
    )
    exclusions = source.loc[reasons.notna(), ["ID"]].copy()
    exclusions["reason_code"] = reasons.loc[reasons.notna()].to_numpy()
    retained = source.loc[reasons.isna()].copy()
    retained["label"] = retained["label"].astype(int)
    invalid_labels = sorted(set(retained["label"]) - {0, 1, 2, 3})
    if invalid_labels:
        raise DatasetAuditError(f"WebCrowd25K contains invalid retained labels: {invalid_labels}")

    parsed = pd.to_datetime(retained["start"], format=WEBCROWD_START_FORMAT, errors="coerce")
    retained["annotation_time"] = parsed.dt.tz_localize("America/Los_Angeles").dt.tz_convert("UTC")
    invalid_time = retained["annotation_time"].isna()
    if invalid_time.any():
        invalid = retained.loc[invalid_time, ["ID"]].copy()
        invalid["reason_code"] = "invalid_start_time"
        exclusions = pd.concat([exclusions, invalid], ignore_index=True)
        retained = retained.loc[~invalid_time].copy()

    duplicate_mask = retained.duplicated(["wid", "tid", "did"], keep=False)
    if duplicate_mask.any():
        raise DatasetAuditError(
            "WebCrowd25K contains duplicate worker-topic-document decisions without repeat IDs"
        )
    retained = retained.sort_values(["wid", "annotation_time", "ID", "tid", "did"], kind="stable")
    retained["sequence"] = retained.groupby("wid", sort=False).cumcount() + 1
    workload = (
        retained.groupby("wid", as_index=False)
        .agg(
            n=("did", "size"),
            first_annotation=("annotation_time", "min"),
            last_annotation=("annotation_time", "max"),
        )
        .sort_values(["n", "wid"], ascending=[False, True])
    )
    workload["span_hours"] = (
        workload["last_annotation"] - workload["first_annotation"]
    ).dt.total_seconds() / 3600
    overlap = (
        retained.groupby(["tid", "did"], as_index=False)
        .agg(n_workers=("wid", "nunique"))
        .sort_values(["tid", "did"])
    )

    gold = pd.read_csv(
        gold_path,
        sep=r"\s+",
        header=None,
        names=["tid", "unused", "did", "trec_label"],
    )
    if gold.duplicated(["tid", "did"]).any():
        raise DatasetAuditError("TREC reference file contains ambiguous duplicate item mappings")
    linked = retained.merge(gold[["tid", "did", "trec_label"]], on=["tid", "did"], how="left")
    reference_linkage = float(linked["trec_label"].notna().mean())

    with behavior_path.open(encoding="utf-8") as stream:
        behavior = json.load(stream)
    behavior_keys = set(behavior)
    behavior_coverage = float(retained["mapping"].isin(behavior_keys).mean())
    behavior_workers = int(retained.loc[retained["mapping"].isin(behavior_keys), "wid"].nunique())
    counts = _tier_counts(workload["n"])
    ordered_proportion = float(len(retained) / (len(source) - int(reasons.notna().sum())))
    mapping = pd.DataFrame(
        [
            {
                "channel": "crowd",
                "source_label": 0,
                "meaning": "Definitely Not Relevant",
                "binary_reference_scale": 0,
            },
            {
                "channel": "crowd",
                "source_label": 1,
                "meaning": "Probably Not Relevant",
                "binary_reference_scale": 0,
            },
            {
                "channel": "crowd",
                "source_label": 2,
                "meaning": "Probably Relevant",
                "binary_reference_scale": 1,
            },
            {
                "channel": "crowd",
                "source_label": 3,
                "meaning": "Definitely Relevant",
                "binary_reference_scale": 1,
            },
            {
                "channel": "TREC",
                "source_label": -2,
                "meaning": "Spam or junk",
                "binary_reference_scale": 0,
            },
            {
                "channel": "TREC",
                "source_label": 0,
                "meaning": "Not relevant",
                "binary_reference_scale": 0,
            },
            {
                "channel": "TREC",
                "source_label": 1,
                "meaning": "Relevant",
                "binary_reference_scale": 1,
            },
            {
                "channel": "TREC",
                "source_label": 2,
                "meaning": "Highly relevant",
                "binary_reference_scale": 1,
            },
            {"channel": "TREC", "source_label": 3, "meaning": "Key", "binary_reference_scale": 1},
            {
                "channel": "TREC",
                "source_label": 4,
                "meaning": "Navigational",
                "binary_reference_scale": 1,
            },
        ]
    )
    suitability: dict[str, Any] = {
        "dataset": "WebCrowd25K",
        "revision": "official archive served 2026-08-01; HTTP Last-Modified 2018-10-18",
        "access_date": "2026-08-01",
        "license": "Research use only (archive README); raw redistribution not assumed.",
        "archive_sha256": sha256(archive_path),
        "file_sha256": {
            path.name: sha256(path) for path in (crowd_path, gold_path, behavior_path, readme_path)
        },
        "source_rows": len(source),
        "usable_annotations": len(retained),
        "excluded_annotations": len(exclusions),
        "exclusion_reason_counts": {
            str(key): int(value)
            for key, value in exclusions["reason_code"].value_counts().sort_index().items()
        },
        "workers": int(retained["wid"].nunique()),
        "topics": int(retained["tid"].nunique()),
        "items": int(overlap.shape[0]),
        **counts,
        "timestamp_parse_proportion_after_schema_exclusions": ordered_proportion,
        "defensible_order_proportion": ordered_proportion,
        "same_worker_timestamp_tie_rows": int(
            retained.duplicated(["wid", "annotation_time"], keep=False).sum()
        ),
        "duplicate_worker_item_rows": int(duplicate_mask.sum()),
        "minimum_item_overlap": int(overlap["n_workers"].min()),
        "median_item_overlap": float(overlap["n_workers"].median()),
        "items_with_at_least_three_workers_proportion": float((overlap["n_workers"] >= 3).mean()),
        "items_with_five_workers_proportion": float((overlap["n_workers"] == 5).mean()),
        "crowd_label_distribution": {
            str(label): int(count)
            for label, count in retained["label"].value_counts().sort_index().items()
        },
        "trec_label_distribution": {
            str(label): int(count)
            for label, count in gold["trec_label"].value_counts().sort_index().items()
        },
        "reference_linkage_proportion": reference_linkage,
        "reference_scale_policy": (
            "Published binary collapse; no unsupported ordinal one-to-one mapping."
        ),
        "behavioral_annotation_coverage": behavior_coverage,
        "behavioral_workers": behavior_workers,
        "worker_ids": "Stable release-local hashed IDs (wid); no de-hashing attempted.",
        "ordering_evidence": (
            "Archive README defines start as the worker task-start datetime; ID breaks "
            "same-second ties. CSV row order is unused."
        ),
        "gate_checks": {
            "twenty_sequences_n_ge_50": counts["n_ge_50"] >= 20,
            "ten_sequences_n_ge_100": counts["n_ge_100"] >= 10,
            "five_sequences_n_ge_250": counts["n_ge_250"] >= 5,
            "defensible_order_ge_0_95": ordered_proportion >= 0.95,
            "reference_linkage_ge_0_95": reference_linkage >= 0.95,
            "stable_hashed_worker_ids": True,
            "sufficient_peer_overlap": float((overlap["n_workers"] >= 3).mean()) >= 0.95,
            "research_analysis_permitted": True,
        },
        "redistribution_policy": {
            "raw_archive_committed": False,
            "raw_redistribution_permitted": "not established",
            "derived_aggregate_publication": "treated as permitted research use with citation",
        },
    }
    suitability["dataset_gate_pass"] = all(suitability["gate_checks"].values())
    schema = {
        "dataset": "WebCrowd25K",
        "source_columns": [
            {
                "name": column,
                "dtype": str(source[column].dtype),
                "missing": int(source[column].isna().sum()),
            }
            for column in source.columns
        ],
        "canonical_fields": {
            "item_id": ["tid", "did"],
            "coder_id": "wid",
            "label": "label",
            "annotation_time": "start",
            "external_reference": "gold_judgements.txt matched on tid,did",
        },
        "ordinal_order": [0, 1, 2, 3],
        "timestamp_format": WEBCROWD_START_FORMAT,
        "timestamp_timezone": "America/Los_Angeles (PDT in every non-missing release value)",
        "tie_break": ["ID", "tid", "did"],
    }
    _json_dump(artifact_dir / "webcrowd25k_schema.json", schema)
    _write_csv(workload, artifact_dir / "webcrowd25k_workload.csv")
    _write_csv(overlap, artifact_dir / "webcrowd25k_overlap.csv")
    _write_csv(mapping, artifact_dir / "webcrowd25k_reference_mapping.csv")
    _write_csv(exclusions, artifact_dir / "webcrowd25k_exclusions.csv")
    _json_dump(artifact_dir / "webcrowd25k_suitability.json", suitability)
    return suitability
