"""WebCrowd25K adapter with separate ordinal-peer and binary-reference views."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from coderdrift.io.common import pseudonym, sha256_file

START_FORMAT = "%a %b %d %H:%M:%S PDT %Y"


def _reason(row: pd.Series[Any]) -> str | None:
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


def _binary_crowd(value: int) -> int:
    if value not in {0, 1, 2, 3}:
        raise ValueError(f"invalid WebCrowd25K crowd label: {value}")
    return int(value >= 2)


def _binary_trec(value: int) -> int:
    if value not in {-2, 0, 1, 2, 3, 4}:
        raise ValueError(f"invalid TREC label: {value}")
    return int(value >= 1)


def prepare_webcrowd25k(archive_dir: Path, archive_path: Path, output_dir: Path) -> dict[str, Any]:
    crowd_path = archive_dir / "crowd_judgements.csv"
    gold_path = archive_dir / "gold_judgements.txt"
    source = pd.read_csv(crowd_path)
    required = {"wid", "tid", "did", "mapping", "label", "start", "ID", "design"}
    missing = sorted(required - set(source.columns))
    if missing:
        raise ValueError(f"WebCrowd25K missing required columns: {missing}")
    reasons = pd.Series(
        [_reason(row) for _, row in source.iterrows()], index=source.index, dtype="object"
    )
    exclusions = source.loc[reasons.notna(), ["ID"]].copy()
    exclusions["reason_code"] = reasons.loc[reasons.notna()].to_numpy()
    retained = source.loc[reasons.isna()].copy()
    retained["label"] = retained["label"].astype(int)
    invalid = sorted(set(retained["label"]) - {0, 1, 2, 3})
    if invalid:
        raise ValueError(f"invalid retained WebCrowd25K labels: {invalid}")
    parsed = pd.to_datetime(retained["start"], format=START_FORMAT, errors="coerce")
    retained["annotation_time"] = parsed.dt.tz_localize("America/Los_Angeles").dt.tz_convert("UTC")
    invalid_time = retained["annotation_time"].isna()
    if invalid_time.any():
        extra = retained.loc[invalid_time, ["ID"]].copy()
        extra["reason_code"] = "invalid_start_time"
        exclusions = pd.concat([exclusions, extra], ignore_index=True)
        retained = retained.loc[~invalid_time].copy()
    if retained.duplicated(["wid", "tid", "did"]).any():
        raise ValueError("WebCrowd25K contains ambiguous duplicate decisions")
    gold = pd.read_csv(
        gold_path, sep=r"\s+", header=None, names=["tid", "unused", "did", "trec_label"]
    )
    if gold.duplicated(["tid", "did"]).any():
        raise ValueError("TREC reference contains ambiguous duplicate mappings")
    retained = retained.merge(gold[["tid", "did", "trec_label"]], on=["tid", "did"], how="left")
    if retained["trec_label"].isna().any():
        raise ValueError("retained WebCrowd25K records require complete TREC linkage")
    retained["trec_label"] = retained["trec_label"].astype(int)
    retained = retained.sort_values(
        ["wid", "annotation_time", "ID", "tid", "did"], kind="mergesort"
    )
    retained["sequence"] = retained.groupby("wid").cumcount() + 1
    item_ids = retained["tid"].astype(int).astype(str) + "::" + retained["did"].astype(str)
    common = pd.DataFrame(
        {
            "item_id": item_ids,
            "coder_id": retained["wid"].map(lambda value: pseudonym("webcrowd25k", value)),
            "annotation_time": retained["annotation_time"],
            "sequence": retained["sequence"],
            "assignment_group": retained["design"].astype(str),
            "item_source": retained["mapping"].astype(str),
        }
    )
    ordinal = common.assign(label=retained["label"].to_numpy(), dimension="relevance_ordinal")
    binary = common.assign(
        label=retained["label"].map(_binary_crowd).map({0: "nonrelevant", 1: "relevant"}),
        gold_label=retained["trec_label"].map(_binary_trec).map({0: "nonrelevant", 1: "relevant"}),
        dimension="relevance_binary",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ordinal_path = output_dir / "webcrowd25k_ordinal.parquet"
    binary_path = output_dir / "webcrowd25k_binary_reference.parquet"
    ordinal.to_parquet(ordinal_path, index=False)
    binary.to_parquet(binary_path, index=False)
    exclusions.to_csv(output_dir / "webcrowd25k_exclusions.csv", index=False, lineterminator="\n")
    metadata = {
        "dataset": "WebCrowd25K",
        "revision": "official archive; HTTP Last-Modified 2018-10-18",
        "archive_sha256": sha256_file(archive_path),
        "source_file_sha256": {
            "crowd_judgements.csv": sha256_file(crowd_path),
            "gold_judgements.txt": sha256_file(gold_path),
        },
        "ordinal_sha256": sha256_file(ordinal_path),
        "binary_reference_sha256": sha256_file(binary_path),
        "rows": len(retained),
        "workers": int(retained["wid"].nunique()),
        "items": int(pd.Series(item_ids).nunique()),
        "excluded_records": len(exclusions),
        "ordinal_order": [0, 1, 2, 3],
        "binary_mapping": {
            "crowd_0_1": "nonrelevant",
            "crowd_2_3": "relevant",
            "trec_-2_0": "nonrelevant",
            "trec_1_2_3_4": "relevant",
        },
        "reference_language": "fallible external TREC assessor judgments; not ground truth",
        "privacy": "worker identifiers pseudonymized; behavioral events excluded",
        "redistribution": "raw archive research-use-only and not included",
    }
    (output_dir / "webcrowd25k_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata
