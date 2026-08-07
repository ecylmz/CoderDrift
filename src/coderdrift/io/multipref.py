"""Pinned MultiPref adapter without prompt or response export."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from coderdrift.io.common import pseudonym, sha256_file

PREFERENCE_ORDER = (
    "A-is-clearly-better",
    "A-is-slightly-better",
    "Tie",
    "B-is-slightly-better",
    "B-is-clearly-better",
)
DIMENSIONS = ("overall", "helpful", "truthful", "harmless")
REVISION = "12910233a0238a997ebe425656e9dfed7b0ff031"


def prepare_multipref(source_path: Path, output_dir: Path) -> dict[str, Any]:
    source = pd.read_parquet(source_path)
    required = {
        "comparison_id",
        "source",
        "category",
        "normal_worker_annotations",
        "expert_worker_annotations",
    }
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"MultiPref missing required columns: {missing}")
    if source["comparison_id"].isna().any() or source["comparison_id"].duplicated().any():
        raise ValueError("MultiPref comparison_id must be unique and non-missing")
    rows: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    for record in source.itertuples(index=False):
        for annotation_field, worker_group in (
            ("normal_worker_annotations", "normal"),
            ("expert_worker_annotations", "expert"),
        ):
            annotations: Iterable[dict[str, Any]] = getattr(record, annotation_field)
            for annotation_index, annotation in enumerate(annotations):
                coder = annotation.get("evaluator")
                timestamp = annotation.get("timestamp")
                if not coder:
                    exclusions.append(
                        {
                            "item_id": record.comparison_id,
                            "worker_group": worker_group,
                            "annotation_index": annotation_index,
                            "dimension": "all",
                            "reason_code": "missing_evaluator",
                        }
                    )
                    continue
                if not timestamp:
                    exclusions.append(
                        {
                            "item_id": record.comparison_id,
                            "worker_group": worker_group,
                            "annotation_index": annotation_index,
                            "dimension": "all",
                            "reason_code": "missing_timestamp",
                        }
                    )
                    continue
                for dimension in DIMENSIONS:
                    label = annotation.get(f"{dimension}_pref")
                    if label not in PREFERENCE_ORDER:
                        exclusions.append(
                            {
                                "item_id": record.comparison_id,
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
                            "coder_id": pseudonym("multipref", coder),
                            "label": str(label),
                            "dimension": dimension,
                            "annotation_time": str(timestamp),
                            "coder_group": worker_group,
                            "item_source": str(record.source),
                            "item_category": str(record.category),
                        }
                    )
    frame = pd.DataFrame.from_records(rows)
    frame["annotation_time"] = pd.to_datetime(frame["annotation_time"], errors="coerce", utc=True)
    invalid_time = frame["annotation_time"].isna()
    if invalid_time.any():
        exclusions.extend(
            {
                "item_id": row.item_id,
                "worker_group": row.coder_group,
                "annotation_index": -1,
                "dimension": row.dimension,
                "reason_code": "invalid_timestamp",
            }
            for row in frame.loc[invalid_time].itertuples(index=False)
        )
        frame = frame.loc[~invalid_time].copy()
    if frame.duplicated(["item_id", "coder_id", "dimension"]).any():
        raise ValueError("MultiPref contains ambiguous duplicate decisions")
    frame = frame.sort_values(
        ["coder_id", "dimension", "annotation_time", "item_id"], kind="mergesort"
    )
    frame["sequence"] = frame.groupby(["coder_id", "dimension"]).cumcount() + 1
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "multipref_canonical.parquet"
    frame.to_parquet(output_path, index=False)
    pd.DataFrame.from_records(
        exclusions,
        columns=["item_id", "worker_group", "annotation_index", "dimension", "reason_code"],
    ).to_csv(output_dir / "multipref_exclusions.csv", index=False, lineterminator="\n")
    metadata = {
        "dataset": "MultiPref",
        "revision": REVISION,
        "source_sha256": sha256_file(source_path),
        "canonical_sha256": sha256_file(output_path),
        "rows": len(frame),
        "coders": int(frame["coder_id"].nunique()),
        "items": int(frame["item_id"].nunique()),
        "dimensions": list(DIMENSIONS),
        "label_order": list(PREFERENCE_ORDER),
        "excluded_records": len(exclusions),
        "privacy": "no prompt/response text; evaluator identifiers pseudonymized",
    }
    (output_dir / "multipref_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata
