"""Joint stable-family simulation for transport-calibrated multiplicity evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from coderdrift.phase0b.simulation import (
    MULTIPREF_ITEM_DEPTH,
    WEBCROWD_ITEM_DEPTH,
    _label_probabilities,
)

FamilyDataset = Literal["multipref", "webcrowd25k"]


@dataclass(frozen=True)
class StableFamilyPanel:
    peer_sequences: tuple[np.ndarray, ...]
    reference_sequences: tuple[np.ndarray, ...]
    item_depth_counts: dict[int, int]
    shared_item_proportion: float
    entry_exit_windows_used: tuple[tuple[float, float], ...]


def _extended_windows(
    windows: list[list[float]], family_size: int
) -> tuple[tuple[float, float], ...]:
    if not windows:
        raise ValueError("at least one entry/exit window is required")
    return tuple(
        (float(windows[index % len(windows)][0]), float(windows[index % len(windows)][1]))
        for index in range(family_size)
    )


def simulate_stable_family(
    *,
    dataset: FamilyDataset,
    workloads: list[int],
    entry_exit_windows: list[list[float]],
    seed: int,
    label_distribution: str,
    missing_rate: float,
) -> StableFamilyPanel:
    if len(workloads) < 2 or min(workloads) < 40:
        raise ValueError("a stable family needs at least two sequences of length at least 40")
    if missing_rate not in {0.0, 0.1, 0.3}:
        raise ValueError("missing_rate must be 0, 0.1, or 0.3")
    rng = np.random.default_rng(seed)
    family_size = len(workloads)
    windows = _extended_windows(entry_exit_windows, family_size)
    remaining = np.asarray(workloads, dtype=int).copy()
    total_annotations = int(remaining.sum())
    depth_histogram = MULTIPREF_ITEM_DEPTH if dataset == "multipref" else WEBCROWD_ITEM_DEPTH
    depths = np.asarray([depth for depth in sorted(depth_histogram) if depth >= 2], dtype=int)
    depth_probabilities = np.asarray([depth_histogram[int(depth)] for depth in depths], dtype=float)
    depth_probabilities /= depth_probabilities.sum()
    label_probabilities = _label_probabilities(label_distribution)
    categories = len(label_probabilities)
    severity = np.clip(rng.normal(0.0, 0.035, size=family_size), -0.07, 0.07)
    peer_records: list[list[tuple[float, float]]] = [[] for _ in workloads]
    reference_records: list[list[tuple[float, float]]] = [[] for _ in workloads]
    depth_counts: dict[int, int] = {}
    shared_annotations = 0
    assigned = 0
    while remaining.sum() > 0:
        positive = np.flatnonzero(remaining > 0)
        requested = int(rng.choice(depths, p=depth_probabilities))
        depth = min(requested, len(positive), int(remaining.sum()))
        if depth < 2:
            sole = int(positive[0])
            position = assigned / max(1, total_annotations - 1)
            latent = int(rng.choice(categories, p=label_probabilities))
            target_error = rng.random() < np.clip(0.08 + severity[sole], 0, 0.95)
            peer_error = rng.random() < 0.08
            target_direction = (
                1 if latent == 0 else -1 if latent == categories - 1 else rng.choice((-1, 1))
            )
            peer_direction = (
                1 if latent == 0 else -1 if latent == categories - 1 else rng.choice((-1, 1))
            )
            target_label = latent + target_direction if target_error else latent
            peer_label = latent + peer_direction if peer_error else latent
            reference_truth = int(latent >= categories // 2)
            reference_label = 1 - reference_truth if rng.random() < 0.05 else reference_truth
            reference_records[sole].append(
                (position, float(int(target_label >= categories // 2) != reference_label))
            )
            peer_records[sole].append(
                (position, float(abs(target_label - peer_label) / (categories - 1)))
            )
            remaining[sole] -= 1
            assigned += 1
            depth_counts[1] = depth_counts.get(1, 0) + 1
            continue
        position = assigned / max(1, total_annotations - 1)
        active = np.asarray(
            [
                coder
                for coder in positive
                if windows[int(coder)][0] <= position <= windows[int(coder)][1]
            ],
            dtype=int,
        )
        if len(active) < depth:
            active = positive
        weights = remaining[active].astype(float)
        selected = np.asarray(
            rng.choice(active, size=depth, replace=False, p=weights / weights.sum()),
            dtype=int,
        )
        latent = int(rng.choice(categories, p=label_probabilities))
        difficult = rng.random() < 0.20
        error_probability = np.clip((0.25 if difficult else 0.08) + severity[selected], 0, 0.95)
        errors = rng.random(depth) < error_probability
        directions = rng.choice(np.array([-1, 1], dtype=int), size=depth)
        directions = np.where(latent == 0, 1, directions)
        directions = np.where(latent == categories - 1, -1, directions)
        labels = np.where(errors, latent + directions, latent).astype(int)
        missing = rng.random(depth) < missing_rate
        reference_truth = int(latent >= categories // 2)
        reference_label = 1 - reference_truth if rng.random() < 0.05 else reference_truth
        for local_index, coder in enumerate(selected):
            peer_mask = np.arange(depth) != local_index
            retained_peer_mask = peer_mask & ~missing
            if not retained_peer_mask.any():
                retained_peer_mask = peer_mask
            distance = float(
                np.abs(labels[retained_peer_mask] - labels[local_index]).mean() / (categories - 1)
            )
            peer_records[int(coder)].append((position, distance))
            target_binary = int(labels[local_index] >= categories // 2)
            reference_records[int(coder)].append(
                (position, float(target_binary != reference_label))
            )
        remaining[selected] -= 1
        assigned += depth
        shared_annotations += depth
        depth_counts[depth] = depth_counts.get(depth, 0) + 1
    peer_sequences = tuple(
        np.asarray([value for _, value in sorted(records)], dtype=float) for records in peer_records
    )
    reference_sequences = tuple(
        np.asarray([value for _, value in sorted(records)], dtype=float)
        for records in reference_records
    )
    if tuple(map(len, peer_sequences)) != tuple(workloads):
        raise RuntimeError("family simulator did not preserve workload quotas")
    return StableFamilyPanel(
        peer_sequences=peer_sequences,
        reference_sequences=reference_sequences,
        item_depth_counts=depth_counts,
        shared_item_proportion=shared_annotations / total_annotations,
        entry_exit_windows_used=windows,
    )
