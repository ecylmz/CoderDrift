"""Transport-oriented generator kept independent of detection and alert policy code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

DatasetDesign = Literal["balanced", "multipref", "webcrowd25k"]
ChangeShape = Literal[
    "stable",
    "abrupt",
    "gradual",
    "temporary",
    "two_change",
    "prevalence_only",
    "difficulty_only",
    "shared_change",
    "reference_noise_only",
]
TieRule = Literal["none", "row_id", "random_within_second"]

BALANCED_ORDINAL = (0.25, 0.25, 0.25, 0.25)
MULTIPREF_DISTRIBUTIONS: dict[str, tuple[float, ...]] = {
    "overall": (4123 / 41844, 6981 / 41844, 10997 / 41844, 10490 / 41844, 9253 / 41844),
    "helpful": (3894 / 41844, 6848 / 41844, 11197 / 41844, 10578 / 41844, 9327 / 41844),
    "truthful": (1368 / 41844, 1762 / 41844, 34260 / 41844, 2366 / 41844, 2088 / 41844),
    "harmless": (521 / 41844, 535 / 41844, 39633 / 41844, 536 / 41844, 619 / 41844),
}
WEBCROWD_DISTRIBUTION = (5634 / 24598, 5565 / 24598, 8623 / 24598, 4776 / 24598)
MULTIPREF_ITEM_DEPTH = {4: 10461}
WEBCROWD_ITEM_DEPTH = {1: 4, 2: 14, 3: 41, 4: 338, 5: 4511, 6: 80, 7: 8}


@dataclass(frozen=True)
class TransportSpec:
    dataset_design: DatasetDesign
    n: int
    seed: int
    change_shape: ChangeShape = "stable"
    change_fraction: float = 0.5
    delta_error: float = 0.0
    label_distribution: str = "balanced"
    missing_rate: float = 0.0
    serial_rho: float = 0.0
    tie_rate: float = 0.0
    tie_rule: TieRule = "none"
    tie_resolution_seed: int | None = None

    def validate(self) -> None:
        if self.n < 40:
            raise ValueError("n must be at least 40")
        if not 0.2 <= self.change_fraction <= 0.8:
            raise ValueError("change_fraction must lie in [0.2, 0.8]")
        if not 0 <= self.delta_error <= 0.6:
            raise ValueError("delta_error must lie in [0, 0.6]")
        if self.missing_rate not in {0.0, 0.1, 0.3}:
            raise ValueError("missing_rate must be 0, 0.1, or 0.3")
        if not 0 <= self.serial_rho < 0.95:
            raise ValueError("serial_rho must lie in [0, 0.95)")
        if not 0 <= self.tie_rate <= 1:
            raise ValueError("tie_rate must lie in [0, 1]")
        _label_probabilities(self.label_distribution)


@dataclass(frozen=True)
class SimulatedSequence:
    peer: np.ndarray
    reference: np.ndarray
    change_index: int
    truly_changed: bool
    reference_changed: bool
    tie_groups: np.ndarray
    latent: np.ndarray
    pre_annotation_stratum: np.ndarray
    peer_counts: np.ndarray
    unique_peer_identities: int
    peer_identity_switches: int


def _label_probabilities(name: str) -> np.ndarray:
    values: tuple[float, ...]
    if name == "balanced":
        values = BALANCED_ORDINAL
    elif name.startswith("multipref_"):
        dimension = name.removeprefix("multipref_")
        if dimension not in MULTIPREF_DISTRIBUTIONS:
            raise ValueError(f"unknown MultiPref label distribution: {name}")
        values = MULTIPREF_DISTRIBUTIONS[dimension]
    elif name == "webcrowd25k":
        values = WEBCROWD_DISTRIBUTION
    else:
        raise ValueError(f"unknown label distribution: {name}")
    probabilities = np.asarray(values, dtype=float)
    return np.asarray(probabilities / probabilities.sum(), dtype=float)


def _correlated_uniforms(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    if rho == 0:
        return rng.random(n)
    innovations = rng.normal(size=n)
    values = np.empty(n)
    values[0] = innovations[0]
    scale = np.sqrt(1 - rho**2)
    for index in range(1, n):
        values[index] = rho * values[index - 1] + scale * innovations[index]
    ranks = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return (ranks + 0.5) / n


def _draw_labels(
    latent: np.ndarray,
    error_probability: np.ndarray,
    categories: int,
    uniforms: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    errors = uniforms < error_probability
    directions = rng.choice(np.array([-1, 1], dtype=int), size=len(latent))
    directions = np.where(latent == 0, 1, directions)
    directions = np.where(latent == categories - 1, -1, directions)
    return np.where(errors, latent + directions, latent).astype(int)


def _effect_profile(spec: TransportSpec, change_index: int) -> np.ndarray:
    n = spec.n
    profile = np.zeros(n)
    if spec.change_shape in {"abrupt", "shared_change"}:
        profile[change_index:] = spec.delta_error
    elif spec.change_shape == "gradual":
        profile[change_index:] = np.linspace(0, spec.delta_error, n - change_index)
    elif spec.change_shape == "temporary":
        recovery = min(n, max(change_index + 1, round(0.8 * n)))
        profile[change_index:recovery] = spec.delta_error
    elif spec.change_shape == "two_change":
        second = min(n, max(change_index + 1, round(0.75 * n)))
        profile[change_index:second] = spec.delta_error
        profile[second:] = spec.delta_error / 2
    return profile


def _tie_groups(n: int, tie_rate: float, rng: np.random.Generator) -> np.ndarray:
    groups = np.arange(n)
    if tie_rate == 0:
        return groups
    tied = rng.random(n - 1) < tie_rate
    for index, merge in enumerate(tied, start=1):
        if merge:
            groups[index] = groups[index - 1]
    _, normalized = np.unique(groups, return_inverse=True)
    return np.asarray(normalized, dtype=int)


def _resolve_ties(
    arrays: tuple[np.ndarray, ...], groups: np.ndarray, rule: TieRule, rng: np.random.Generator
) -> tuple[np.ndarray, ...]:
    if rule in {"none", "row_id"}:
        return arrays
    order_parts: list[np.ndarray] = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        order_parts.append(rng.permutation(indices))
    order = np.concatenate(order_parts)
    return tuple(array[order] for array in arrays)


def _size_biased_peer_counts(design: DatasetDesign, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample overlap as seen by annotations, rather than by uniformly sampled items."""
    if design == "balanced":
        return np.full(n, 4, dtype=int)
    histogram = MULTIPREF_ITEM_DEPTH if design == "multipref" else WEBCROWD_ITEM_DEPTH
    depths = np.asarray(sorted(histogram), dtype=int)
    weights = np.asarray([depth * histogram[depth] for depth in depths], dtype=float)
    sampled_depths = np.asarray(rng.choice(depths, size=n, p=weights / weights.sum()), dtype=int)
    return np.asarray(np.maximum(1, sampled_depths - 1), dtype=int)


def _peer_assignments(
    design: DatasetDesign,
    counts: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a rotating peer pool with persistent identities and entry/exit windows."""
    n = len(counts)
    max_count = int(counts.max())
    if design == "balanced":
        balanced_assignments = np.broadcast_to(
            np.arange(max_count, dtype=int), (n, max_count)
        ).copy()
        return balanced_assignments, np.zeros(4, dtype=float)
    pool_size = 64 if design == "multipref" else 28
    starts = np.sort(rng.beta(1.4, 4.0, size=pool_size))
    durations = rng.beta(3.0, 1.6, size=pool_size) * (1.0 - starts)
    ends = np.maximum(starts + durations, starts + 0.15)
    ends = np.minimum(1.0, ends)
    starts[: max(4, max_count)] = 0.0
    ends[: max(4, max_count)] = 1.0
    severity = np.clip(rng.normal(0.0, 0.035, size=pool_size), -0.07, 0.07)
    positions = np.linspace(0.0, 1.0, n)[:, np.newaxis]
    active = (starts[np.newaxis, :] <= positions) & (ends[np.newaxis, :] >= positions)
    scores = rng.random((n, pool_size))
    scores[~active] = np.inf
    assignments = np.argsort(scores, axis=1, kind="stable")[:, :max_count]
    positions_within_row = np.arange(max_count)[np.newaxis, :]
    assignments[positions_within_row >= counts[:, np.newaxis]] = -1
    return np.asarray(assignments, dtype=int), np.asarray(severity, dtype=float)


def _binary_compatible_target(
    target: np.ndarray,
    binary_truth: np.ndarray,
    error_probability: np.ndarray,
    uniforms: np.ndarray,
    categories: int,
) -> np.ndarray:
    """Make a four-level WebCrowd label whose published binary collapse has set error."""
    threshold = categories // 2
    binary_target = np.where(uniforms < error_probability, 1 - binary_truth, binary_truth)
    compatible = target.copy()
    compatible = np.where(binary_target == 0, np.minimum(compatible, threshold - 1), compatible)
    compatible = np.where(binary_target == 1, np.maximum(compatible, threshold), compatible)
    return compatible.astype(int)


def simulate_sequence(spec: TransportSpec) -> SimulatedSequence:
    spec.validate()
    rng = np.random.default_rng(spec.seed)
    probabilities = _label_probabilities(spec.label_distribution)
    categories = len(probabilities)
    change_index = round(spec.n * spec.change_fraction)
    time = np.arange(spec.n)
    probability_matrix = np.broadcast_to(probabilities, (spec.n, categories)).copy()
    if spec.change_shape == "prevalence_only":
        shifted = np.linspace(categories, 1, categories, dtype=float)
        shifted /= shifted.sum()
        probability_matrix[change_index:] = shifted
    uniforms = rng.random(spec.n)
    latent = np.asarray(
        [np.searchsorted(np.cumsum(probability_matrix[index]), uniforms[index]) for index in time],
        dtype=int,
    )
    difficulty_probability = np.full(spec.n, 0.20)
    if spec.change_shape == "difficulty_only":
        difficulty_probability[change_index:] = 0.80
    pre_stratum = (rng.random(spec.n) < difficulty_probability).astype(int)
    baseline = np.where(pre_stratum == 1, 0.25, 0.08)
    target_error = np.clip(baseline + _effect_profile(spec, change_index), 0, 0.95)
    target = _draw_labels(
        latent,
        target_error,
        categories,
        _correlated_uniforms(spec.n, spec.serial_rho, rng),
        rng,
    )

    binary_truth = (latent >= categories // 2).astype(int)
    if spec.dataset_design == "webcrowd25k":
        target = _binary_compatible_target(
            target,
            binary_truth,
            target_error,
            _correlated_uniforms(spec.n, spec.serial_rho, rng),
            categories,
        )

    peer_counts = _size_biased_peer_counts(spec.dataset_design, spec.n, rng)
    assignments, peer_severity = _peer_assignments(spec.dataset_design, peer_counts, rng)
    max_peers = int(peer_counts.max())
    valid_assignments = assignments >= 0
    safe_assignments = np.maximum(assignments, 0)
    peer_error = baseline[:, np.newaxis] + peer_severity[safe_assignments]
    if spec.change_shape == "shared_change":
        peer_error += _effect_profile(spec, change_index)[:, np.newaxis]
    peer_error = np.clip(peer_error, 0, 0.95)
    peer_latent = np.broadcast_to(latent[:, np.newaxis], (spec.n, max_peers))
    peer_errors = rng.random((spec.n, max_peers)) < peer_error
    directions = rng.choice(np.array([-1, 1], dtype=int), size=(spec.n, max_peers))
    directions = np.where(peer_latent == 0, 1, directions)
    directions = np.where(peer_latent == categories - 1, -1, directions)
    peers = np.where(peer_errors, peer_latent + directions, peer_latent).astype(float)
    peers[~valid_assignments] = np.nan
    sorted_assignments = np.sort(assignments, axis=1)
    switches = int(np.any(sorted_assignments[1:] != sorted_assignments[:-1], axis=1).sum())
    all_peer_ids = set(map(int, assignments[valid_assignments]))
    if spec.missing_rate:
        peers[rng.random(peers.shape) < spec.missing_rate] = np.nan
        all_missing = np.isnan(peers).all(axis=1)
        if all_missing.any():
            replacement = _draw_labels(
                latent[all_missing],
                baseline[all_missing],
                categories,
                rng.random(int(all_missing.sum())),
                rng,
            )
            peers[all_missing, 0] = replacement
    peer = np.nanmean(np.abs(peers - target[:, np.newaxis]), axis=1) / (categories - 1)

    target_binary = (target >= categories // 2).astype(int)
    reference_error = np.full(spec.n, 0.05)
    if spec.change_shape == "reference_noise_only":
        reference_error[change_index:] = np.clip(0.05 + spec.delta_error, 0, 0.95)
    reference_binary = np.where(
        rng.random(spec.n) < reference_error, 1 - binary_truth, binary_truth
    )
    reference = (target_binary != reference_binary).astype(float)

    groups = _tie_groups(spec.n, spec.tie_rate, rng)
    tie_rng = (
        np.random.default_rng(spec.tie_resolution_seed)
        if spec.tie_resolution_seed is not None
        else rng
    )
    resolved = _resolve_ties(
        (peer, reference, latent, pre_stratum, groups, peer_counts),
        groups,
        spec.tie_rule,
        tie_rng,
    )
    peer, reference, latent, pre_stratum, groups, peer_counts = resolved
    return SimulatedSequence(
        peer=np.asarray(peer, dtype=float),
        reference=np.asarray(reference, dtype=float),
        change_index=change_index,
        truly_changed=spec.change_shape in {"abrupt", "gradual", "temporary", "two_change"},
        reference_changed=spec.change_shape == "reference_noise_only",
        tie_groups=np.asarray(groups, dtype=int),
        latent=np.asarray(latent, dtype=int),
        pre_annotation_stratum=np.asarray(pre_stratum, dtype=int),
        peer_counts=np.asarray(peer_counts, dtype=int),
        unique_peer_identities=len(all_peer_ids),
        peer_identity_switches=switches,
    )
