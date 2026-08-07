#!/usr/bin/env python3
"""Extract anonymized aggregate design attributes without temporal outcome analysis."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from coderdrift.phase0.benchmark import sha256_path, write_json

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/phase0b/transport_templates.json"


def histogram(values: list[int] | np.ndarray) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(map(int, values)).items())}


def quantiles(values: pd.Series[Any]) -> dict[str, float]:
    return {
        str(probability): float(values.quantile(probability))
        for probability in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)
    }


def multipref_template() -> dict[str, Any]:
    raw_path = ROOT / "data/external/multipref-train.parquet"
    workload_path = ROOT / "artifacts/phase0/multipref_workload.csv"
    suitability_path = ROOT / "artifacts/phase0/multipref_suitability.json"
    raw = pd.read_parquet(
        raw_path,
        columns=["comparison_id", "normal_worker_annotations", "expert_worker_annotations"],
    )
    workload = pd.read_csv(workload_path)
    suitability = json.loads(suitability_path.read_text(encoding="utf-8"))
    primary = workload[(workload["dimension"] == "overall") & (workload["n"] >= 250)].copy()
    eligible = set(primary["coder_id"].astype(str))
    primary_depth: list[int] = []
    for record in raw.itertuples(index=False):
        normal = cast(list[dict[str, Any]], record.normal_worker_annotations)
        expert = cast(list[dict[str, Any]], record.expert_worker_annotations)
        coders = {
            str(annotation["evaluator"])
            for field in (normal, expert)
            for annotation in field
            if annotation.get("evaluator")
        }
        primary_depth.append(len(coders & eligible))
    all_overall = workload[workload["dimension"] == "overall"]
    global_first = pd.to_datetime(all_overall["first_annotation"], utc=True).min()
    global_last = pd.to_datetime(all_overall["last_annotation"], utc=True).max()
    span = (global_last - global_first).total_seconds()
    windows = sorted(
        [
            [
                round(
                    (pd.Timestamp(cast(str, row.first_annotation)) - global_first).total_seconds()
                    / span,
                    6,
                ),
                round(
                    (pd.Timestamp(cast(str, row.last_annotation)) - global_first).total_seconds()
                    / span,
                    6,
                ),
            ]
            for row in primary.itertuples(index=False)
        ]
    )
    return {
        "primary_eligible_count": len(primary),
        "eligible_workloads_sorted": sorted(primary["n"].astype(int).tolist()),
        "all_workload_quantiles": quantiles(all_overall["n"]),
        "item_overlap_histogram": {"4": int(suitability["items"])},
        "primary_eligible_item_depth_histogram": histogram(primary_depth),
        "entry_exit_windows_normalized_sorted": windows,
        "label_distribution": suitability["label_distribution"],
        "source_hashes": {
            "raw": sha256_path(raw_path),
            "workload": sha256_path(workload_path),
            "suitability": sha256_path(suitability_path),
        },
    }


def webcrowd_template() -> dict[str, Any]:
    raw_path = ROOT / "data/external/webcrowd25k/webcrowd25k/crowd_judgements.csv"
    workload_path = ROOT / "artifacts/phase0/webcrowd25k_workload.csv"
    suitability_path = ROOT / "artifacts/phase0/webcrowd25k_suitability.json"
    raw = pd.read_csv(raw_path, usecols=["wid", "tid", "did", "label", "start", "ID"])
    retained = raw[
        raw["wid"].notna()
        & raw["tid"].notna()
        & raw["did"].notna()
        & raw["label"].notna()
        & (raw["label"] != -1)
        & raw["start"].notna()
    ].copy()
    workload = pd.read_csv(workload_path)
    suitability = json.loads(suitability_path.read_text(encoding="utf-8"))
    primary = workload[workload["n"] >= 250].copy()
    eligible = set(primary["wid"].astype(str))
    depth = (
        retained.assign(primary=retained["wid"].astype(str).isin(eligible))
        .groupby(["tid", "did"])["primary"]
        .sum()
        .astype(int)
    )
    primary_rows = retained[retained["wid"].astype(str).isin(eligible)].copy()
    parsed = pd.to_datetime(primary_rows["start"], format="%a %b %d %H:%M:%S PDT %Y")
    tie_sizes = (
        primary_rows.assign(parsed=parsed)
        .groupby(["wid", "parsed"])
        .size()
        .loc[lambda values: values > 1]
    )
    global_first = pd.to_datetime(workload["first_annotation"], utc=True).min()
    global_last = pd.to_datetime(workload["last_annotation"], utc=True).max()
    span = (global_last - global_first).total_seconds()
    windows = sorted(
        [
            [
                round(
                    (pd.Timestamp(cast(str, row.first_annotation)) - global_first).total_seconds()
                    / span,
                    6,
                ),
                round(
                    (pd.Timestamp(cast(str, row.last_annotation)) - global_first).total_seconds()
                    / span,
                    6,
                ),
            ]
            for row in primary.itertuples(index=False)
        ]
    )
    return {
        "primary_eligible_count": len(primary),
        "eligible_workloads_sorted": sorted(primary["n"].astype(int).tolist()),
        "all_workload_quantiles": quantiles(workload["n"]),
        "item_overlap_histogram": histogram(
            retained.groupby(["tid", "did"])["wid"].nunique().to_numpy()
        ),
        "primary_eligible_item_depth_histogram": histogram(depth.to_numpy()),
        "entry_exit_windows_normalized_sorted": windows,
        "same_second_tie_group_size_histogram": histogram(tie_sizes.to_numpy()),
        "crowd_label_distribution": suitability["crowd_label_distribution"],
        "trec_label_distribution": suitability["trec_label_distribution"],
        "source_hashes": {
            "raw": sha256_path(raw_path),
            "workload": sha256_path(workload_path),
            "suitability": sha256_path(suitability_path),
        },
    }


def main() -> None:
    write_json(
        OUTPUT,
        {
            "design_attributes_only": True,
            "observational_temporal_outcomes_inspected": False,
            "identifiers_exported": False,
            "multipref": multipref_template(),
            "webcrowd25k": webcrowd_template(),
        },
    )


if __name__ == "__main__":
    main()
