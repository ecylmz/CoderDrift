"""Extensible annotation-design generator for calibration and validation."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np

from coderdrift.config import CalibrationScenarioConfig, SimulationDesignConfig


def deterministic_seed(namespace: int, *parts: int | str) -> int:
    """Derive a stable 64-bit seed without sharing streams across namespaces."""
    payload = ":".join(str(value) for value in (namespace, *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True)
class GeneratedSequence:
    """Detector-scale sequence plus its known simulation truth and design diagnostics."""

    values: np.ndarray
    requested_length: int
    observed_length: int
    true_change_locations: tuple[int, ...]
    change_shape: str
    latent_effect_size: float
    observed_metric_change: float
    availability_rate: float
    mean_peer_count: float
    unique_peer_identities: int
    item_difficulty_sd: float
    target_coder_effect: float
    dependence_structure: str
    dependence_rho: float
    assignment_structure: str
    missingness_structure: str
    item_composition: str
    coder_composition: str

    def metadata(self) -> dict[str, object]:
        record = asdict(self)
        record.pop("values")
        return record


def _dependent_uniforms(
    n: int,
    *,
    structure: str,
    rho: float,
    block_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if structure == "independent":
        return rng.random(n)
    if structure == "ar1":
        innovations = rng.normal(size=n)
        process = np.empty(n)
        process[0] = innovations[0]
        scale = np.sqrt(1 - rho**2)
        for index in range(1, n):
            process[index] = rho * process[index - 1] + scale * innovations[index]
    elif structure == "local_block":
        groups = np.arange(n) // block_length
        block_effects = rng.normal(size=int(groups.max()) + 1)
        process = rho * block_effects[groups] + np.sqrt(1 - rho**2) * rng.normal(size=n)
    else:  # pragma: no cover - Pydantic prevents this branch
        raise ValueError(f"unsupported dependence structure: {structure}")
    ranks = np.argsort(np.argsort(process, kind="stable"), kind="stable")
    return np.asarray((ranks + 0.5) / n, dtype=float)


def _draw_categorical(
    truth: np.ndarray,
    error_probability: np.ndarray,
    *,
    categories: int,
    label_type: str,
    uniforms: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    errors = uniforms < error_probability
    if label_type == "ordinal":
        direction = rng.choice(np.asarray([-1, 1], dtype=int), size=len(truth))
        direction = np.where(truth == 0, 1, direction)
        direction = np.where(truth == categories - 1, -1, direction)
        changed = truth + direction
    else:
        offsets = rng.integers(1, categories, size=len(truth))
        changed = (truth + offsets) % categories
    return np.where(errors, changed, truth).astype(int)


def _draw_truth(
    probabilities: np.ndarray,
    late_probabilities: np.ndarray | None,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    split = n // 2
    early = rng.choice(len(probabilities), size=split, p=probabilities)
    late_distribution = late_probabilities if late_probabilities is not None else probabilities
    late = rng.choice(len(probabilities), size=n - split, p=late_distribution)
    return np.asarray(np.concatenate([early, late]), dtype=int)


def _effect_profile(scenario: CalibrationScenarioConfig) -> np.ndarray:
    n = scenario.sequence_length
    effect = np.zeros(n, dtype=float)
    indices = [round(location * n) for location in scenario.change_locations]
    if scenario.change_shape == "abrupt":
        effect[indices[0] :] = scenario.effect_size
    elif scenario.change_shape == "gradual":
        start = indices[0]
        ramp_end = min(n, start + max(2, round(0.35 * n)))
        effect[start:ramp_end] = np.linspace(0, scenario.effect_size, ramp_end - start)
        effect[ramp_end:] = scenario.effect_size
    elif scenario.change_shape == "multiple":
        level = 0.0
        boundaries = [*indices, n]
        start = 0
        for segment, end in enumerate(boundaries):
            effect[start:end] = level
            if segment < len(indices):
                level = scenario.effect_size if segment % 2 == 0 else 0.0
            start = end
    return effect


def _probability_by_position(design: SimulationDesignConfig, n: int) -> np.ndarray:
    missingness = design.missingness
    if missingness.structure == "none":
        return np.zeros(n)
    if missingness.structure == "mcar":
        return np.full(n, missingness.probability)
    split = n // 2
    return np.asarray(
        np.r_[
            np.full(split, missingness.probability),
            np.full(n - split, missingness.late_probability),
        ],
        dtype=float,
    )


def _overlap_by_position(design: SimulationDesignConfig, n: int) -> np.ndarray:
    assignment = design.assignment
    if assignment.structure != "changing_overlap":
        return np.full(n, assignment.overlap_probability)
    split = n // 2
    return np.asarray(
        np.r_[
            np.full(split, assignment.overlap_probability),
            np.full(n - split, assignment.late_overlap_probability),
        ],
        dtype=float,
    )


def _peer_assignments(
    design: SimulationDesignConfig,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    assignment = design.assignment
    peer_counts = np.full(n, assignment.mean_peer_count, dtype=int)
    if assignment.structure == "changing_overlap":
        ratio = assignment.late_overlap_probability / assignment.overlap_probability
        peer_counts[n // 2 :] = max(1, round(assignment.mean_peer_count * ratio))
    maximum = int(peer_counts.max())
    output = np.full((n, maximum), -1, dtype=int)
    if assignment.structure == "fixed_overlap":
        output[:, : assignment.mean_peer_count] = np.arange(assignment.mean_peer_count)
        return output
    for index, count in enumerate(peer_counts):
        if assignment.structure == "changing_overlap" and index >= n // 2:
            lower = assignment.peer_pool_size // 2
            candidates = np.arange(lower, assignment.peer_pool_size)
            if len(candidates) < count:
                candidates = np.arange(assignment.peer_pool_size)
        else:
            candidates = np.arange(assignment.peer_pool_size)
        output[index, :count] = rng.choice(candidates, size=count, replace=False)
    return output


def _single_sequence(
    *,
    design: SimulationDesignConfig,
    scenario: CalibrationScenarioConfig,
    evidence_channel: str,
    label_type: str,
    member: int,
    shared_truth: np.ndarray,
    shared_item_effect: np.ndarray,
    seed: int,
) -> GeneratedSequence:
    rng = np.random.default_rng(seed)
    n = scenario.sequence_length
    probabilities = np.asarray(design.label_probabilities, dtype=float)
    late_probabilities = (
        np.asarray(design.composition.late_label_probabilities, dtype=float)
        if design.composition.late_label_probabilities is not None
        else None
    )
    unique_truth = _draw_truth(probabilities, late_probabilities, n, rng)
    overlap_probability = _overlap_by_position(design, n)
    use_shared = rng.random(n) < overlap_probability
    truth = np.where(use_shared, shared_truth, unique_truth).astype(int)
    unique_item_effect = rng.normal(0, design.heterogeneity.item_difficulty_sd, size=n)
    item_effect = np.where(use_shared, shared_item_effect, unique_item_effect)
    target_coder_effect = float(
        rng.normal(0, design.heterogeneity.target_coder_sd)
    )
    latent_effect = _effect_profile(scenario)
    target_error = np.clip(
        design.baseline_error_probability + item_effect + target_coder_effect + latent_effect,
        0.001,
        0.95,
    )
    dependence = design.dependence
    target = _draw_categorical(
        truth,
        target_error,
        categories=len(probabilities),
        label_type=label_type,
        uniforms=_dependent_uniforms(
            n,
            structure=dependence.structure,
            rho=dependence.rho,
            block_length=dependence.block_length,
            rng=rng,
        ),
        rng=rng,
    )
    missing_probability = _probability_by_position(design, n)
    mean_peer_count = 0.0
    unique_peer_identities = 0
    if evidence_channel == "peer":
        assignments = _peer_assignments(design, n, rng)
        valid_assignment = assignments >= 0
        pool_effects = rng.normal(
            0, design.heterogeneity.peer_coder_sd, size=design.assignment.peer_pool_size
        )
        maximum = assignments.shape[1]
        peers = np.full((n, maximum), np.nan)
        for slot in range(maximum):
            peer_ids = assignments[:, slot]
            valid = peer_ids >= 0
            safe_ids = np.maximum(peer_ids, 0)
            coder_shift = np.zeros(n)
            if design.composition.coder_composition == "changing":
                coder_shift[n // 2 :] = design.composition.late_peer_error_shift
            peer_error = np.clip(
                design.baseline_error_probability
                + item_effect
                + pool_effects[safe_ids]
                + coder_shift,
                0.001,
                0.95,
            )
            peer_labels = _draw_categorical(
                truth,
                peer_error,
                categories=len(probabilities),
                label_type=label_type,
                uniforms=_dependent_uniforms(
                    n,
                    structure=dependence.structure,
                    rho=dependence.rho,
                    block_length=dependence.block_length,
                    rng=rng,
                ),
                rng=rng,
            ).astype(float)
            available = valid & (rng.random(n) >= missing_probability)
            peers[available, slot] = peer_labels[available]
        scale = max(1, len(probabilities) - 1)
        distances = np.abs(peers - target[:, np.newaxis])
        peer_counts = np.sum(np.isfinite(distances), axis=1)
        values = np.full(n, np.nan)
        np.divide(
            np.nansum(distances, axis=1),
            peer_counts * scale,
            out=values,
            where=peer_counts > 0,
        )
        valid_values = np.isfinite(values)
        mean_peer_count = float(np.mean(peer_counts))
        unique_peer_identities = len(set(map(int, assignments[valid_assignment])))
    else:
        assert design.reference is not None
        reference_item_effect = rng.normal(0, design.reference.heterogeneity_sd, size=n)
        reference_error = np.clip(
            design.reference.baseline_error_probability + reference_item_effect, 0.001, 0.95
        )
        reference = _draw_categorical(
            truth,
            reference_error,
            categories=len(probabilities),
            label_type=label_type,
            uniforms=rng.random(n),
            rng=rng,
        )
        scale = max(1, len(probabilities) - 1)
        values = np.abs(target - reference) / scale
        valid_values = rng.random(n) >= missing_probability
    retained = np.asarray(values[valid_values], dtype=float)
    original_locations = [round(location * n) for location in scenario.change_locations]
    mapped_locations = tuple(
        int(np.sum(valid_values[:location])) for location in original_locations
    )
    quarter = max(1, len(retained) // 4)
    observed_change = (
        float(retained[-quarter:].mean() - retained[:quarter].mean()) if len(retained) else 0.0
    )
    return GeneratedSequence(
        values=retained,
        requested_length=n,
        observed_length=len(retained),
        true_change_locations=mapped_locations,
        change_shape=scenario.change_shape,
        latent_effect_size=scenario.effect_size,
        observed_metric_change=observed_change,
        availability_rate=float(np.mean(valid_values)),
        mean_peer_count=mean_peer_count,
        unique_peer_identities=unique_peer_identities,
        item_difficulty_sd=design.heterogeneity.item_difficulty_sd,
        target_coder_effect=target_coder_effect,
        dependence_structure=dependence.structure,
        dependence_rho=dependence.rho,
        assignment_structure=design.assignment.structure,
        missingness_structure=design.missingness.structure,
        item_composition=design.composition.item_composition,
        coder_composition=design.composition.coder_composition,
    )


def simulate_family(
    *,
    design: SimulationDesignConfig,
    scenario: CalibrationScenarioConfig,
    evidence_channel: str,
    label_type: str,
    family_size: int,
    seed: int,
) -> tuple[GeneratedSequence, ...]:
    """Generate a correlated annotation family under one fully declared DGP."""
    rng = np.random.default_rng(seed)
    probabilities = np.asarray(design.label_probabilities, dtype=float)
    late_probabilities = (
        np.asarray(design.composition.late_label_probabilities, dtype=float)
        if design.composition.late_label_probabilities is not None
        else None
    )
    shared_truth = _draw_truth(
        probabilities, late_probabilities, scenario.sequence_length, rng
    )
    shared_item_effect = rng.normal(
        0, design.heterogeneity.item_difficulty_sd, size=scenario.sequence_length
    )
    return tuple(
        _single_sequence(
            design=design,
            scenario=scenario,
            evidence_channel=evidence_channel,
            label_type=label_type,
            member=member,
            shared_truth=shared_truth,
            shared_item_effect=shared_item_effect,
            seed=deterministic_seed(seed, "member", member),
        )
        for member in range(family_size)
    )
