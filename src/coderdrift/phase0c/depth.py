"""Sequence-depth summaries based only on workload and assignment metadata."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

THRESHOLDS = (250, 500, 750, 1000)


@dataclass(frozen=True)
class AssignmentRecord:
    sequence_id: str
    item_id: str
    reference_linked: bool = True


def summarize_depth(
    *,
    dataset: str,
    channel: str,
    workloads: Mapping[str, int],
    assignments: Iterable[AssignmentRecord],
    thresholds: tuple[int, ...] = THRESHOLDS,
) -> list[dict[str, object]]:
    """Summarize retained workload and within-threshold overlap without temporal outcomes."""
    if not workloads or any(value < 0 for value in workloads.values()):
        raise ValueError("workloads must be non-empty and non-negative")
    records = list(assignments)
    total_annotations = sum(workloads.values())
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        retained = {key for key, value in workloads.items() if value >= threshold}
        retained_workloads = np.asarray(sorted(workloads[key] for key in retained), dtype=int)
        item_sequences: dict[str, set[str]] = {}
        for record in records:
            if record.sequence_id in retained:
                item_sequences.setdefault(record.item_id, set()).add(record.sequence_id)
        peer_counts: list[int] = []
        linked = 0
        assignment_count = 0
        for record in records:
            if record.sequence_id not in retained:
                continue
            assignment_count += 1
            linked += record.reference_linked
            peer_counts.append(
                len(item_sequences.get(record.item_id, set()) - {record.sequence_id})
            )
        rows.append(
            {
                "dataset": dataset,
                "channel": channel,
                "minimum_sequence_length": threshold,
                "sequence_count": len(retained),
                "minimum_retained_workload": (
                    int(retained_workloads.min()) if retained_workloads.size else None
                ),
                "median_retained_workload": (
                    float(np.median(retained_workloads)) if retained_workloads.size else None
                ),
                "maximum_retained_workload": (
                    int(retained_workloads.max()) if retained_workloads.size else None
                ),
                "retained_annotation_count": int(retained_workloads.sum()),
                "total_eligible_annotation_count": total_annotations,
                "retained_annotation_proportion": (
                    float(retained_workloads.sum() / total_annotations)
                    if total_annotations
                    else 0.0
                ),
                "assignment_records_audited": assignment_count,
                "mean_retained_peer_count": (float(np.mean(peer_counts)) if peer_counts else None),
                "proportion_with_retained_peer": (
                    float(np.mean(np.asarray(peer_counts) >= 1)) if peer_counts else None
                ),
                "reference_linkage_proportion": (
                    linked / assignment_count if assignment_count else None
                ),
                "observational_temporal_outcomes_inspected": False,
            }
        )
    return rows
