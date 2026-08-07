#!/usr/bin/env python3
"""Audit sequence depth and assignment overlap without temporal outcome access."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pandas as pd

from coderdrift.phase0c.depth import AssignmentRecord, summarize_depth

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/phase0c/real_sequence_depth.csv"


def multipref_records() -> list[AssignmentRecord]:
    source = ROOT / "data/external/multipref-train.parquet"
    frame = pd.read_parquet(
        source,
        columns=["comparison_id", "normal_worker_annotations", "expert_worker_annotations"],
    )
    records: list[AssignmentRecord] = []
    for row in frame.itertuples(index=False):
        for collection in (row.normal_worker_annotations, row.expert_worker_annotations):
            for annotation in cast(list[dict[str, Any]], collection):
                worker = annotation.get("evaluator")
                if worker:
                    records.append(AssignmentRecord(str(worker), str(row.comparison_id)))
    return records


def web_records() -> list[AssignmentRecord]:
    source = ROOT / "data/external/webcrowd25k/webcrowd25k/crowd_judgements.csv"
    frame = pd.read_csv(source, usecols=["wid", "tid", "did", "start"])
    frame = frame.dropna(subset=["wid", "tid", "did", "start"])
    reference_items: set[str] = set()
    reference_path = ROOT / "data/external/webcrowd25k/webcrowd25k/gold_judgements.txt"
    for line in reference_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 3:
            reference_items.add(fields[2])
    return [
        AssignmentRecord(str(row.wid), f"{row.tid}:{row.did}", str(row.did) in reference_items)
        for row in frame.itertuples(index=False)
    ]


def main() -> None:
    multipref_workload_frame = pd.read_csv(ROOT / "artifacts/phase0/multipref_workload.csv")
    multipref_workload_frame = multipref_workload_frame[
        multipref_workload_frame["dimension"] == "overall"
    ]
    multipref_workloads = {
        str(row.coder_id): int(cast(Any, row.n))
        for row in multipref_workload_frame.itertuples(index=False)
    }
    web_workload_frame = pd.read_csv(ROOT / "artifacts/phase0/webcrowd25k_workload.csv")
    web_workloads = {
        str(row.wid): int(cast(Any, row.n)) for row in web_workload_frame.itertuples(index=False)
    }
    multi_assignments = multipref_records()
    web_assignments = web_records()
    rows = summarize_depth(
        dataset="multipref",
        channel="overall_peer",
        workloads=multipref_workloads,
        assignments=multi_assignments,
    )
    rows.extend(
        summarize_depth(
            dataset="webcrowd25k",
            channel="peer",
            workloads=web_workloads,
            assignments=web_assignments,
        )
    )
    rows.extend(
        summarize_depth(
            dataset="webcrowd25k",
            channel="binary_reference",
            workloads=web_workloads,
            assignments=web_assignments,
        )
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
