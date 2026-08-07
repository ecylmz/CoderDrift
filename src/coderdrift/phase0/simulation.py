"""Independent ordinal annotation-panel generator for required Phase 0 scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

ScenarioId = Literal["S0", "S1", "S5", "S6", "S14", "S15"]


@dataclass(frozen=True)
class SimulationSpec:
    """Prespecified minimal simulation inputs."""

    scenario: ScenarioId
    n: int
    seed: int
    coders: int = 5
    categories: int = 4
    change_fraction: float = 0.5
    effect: float = 0.20

    def validate(self) -> None:
        if self.n < 40:
            raise ValueError("n must be at least 40")
        if self.coders < 3:
            raise ValueError("at least three coders are required")
        if self.categories < 2:
            raise ValueError("at least two categories are required")
        if not 0.2 <= self.change_fraction <= 0.8:
            raise ValueError("change_fraction must lie between 0.2 and 0.8")
        if not 0.0 <= self.effect <= 0.6:
            raise ValueError("effect must lie between 0 and 0.6")


@dataclass(frozen=True)
class SimulatedPanel:
    """Generated labels and pre-annotation attributes, independent of detection code."""

    labels: np.ndarray
    reference: np.ndarray
    latent_labels: np.ndarray
    difficulty_predefined: np.ndarray
    change_index: int
    changed_coders: tuple[int, ...]
    scenario: ScenarioId
    categories: int

    def to_long_form(self) -> pd.DataFrame:
        """Convert the generated panel to the canonical annotation schema."""
        n, coders = self.labels.shape
        item_ids = np.repeat(np.arange(n), coders)
        coder_ids = np.tile(np.arange(coders), n)
        return pd.DataFrame(
            {
                "item_id": [f"item-{value:04d}" for value in item_ids],
                "coder_id": [f"coder-{value}" for value in coder_ids],
                "label": self.labels.reshape(-1),
                "gold_label": np.repeat(self.reference, coders),
                "sequence": np.repeat(np.arange(1, n + 1), coders),
                "difficulty_predefined": np.repeat(self.difficulty_predefined, coders),
            }
        )


def _draw_ordinal_labels(
    latent: np.ndarray, error_probability: np.ndarray, categories: int, rng: np.random.Generator
) -> np.ndarray:
    errors = rng.random(error_probability.shape) < error_probability
    directions = rng.choice(np.array([-1, 1], dtype=int), size=error_probability.shape)
    latent_matrix = np.broadcast_to(latent[:, np.newaxis], error_probability.shape)
    directions = np.where(latent_matrix == 0, 1, directions)
    directions = np.where(latent_matrix == categories - 1, -1, directions)
    return np.where(errors, latent_matrix + directions, latent_matrix).astype(int)


def simulate_panel(spec: SimulationSpec) -> SimulatedPanel:
    """Generate latent items, coder labels, and a fallible reference before any detection."""
    spec.validate()
    rng = np.random.default_rng(spec.seed)
    change_index = round(spec.n * spec.change_fraction)
    after = np.arange(spec.n) >= change_index

    probabilities = np.full((spec.n, spec.categories), 1.0 / spec.categories)
    if spec.scenario == "S5":
        shifted = np.linspace(spec.categories, 1, spec.categories, dtype=float)
        shifted /= shifted.sum()
        probabilities[after] = shifted
    uniforms = rng.random(spec.n)
    latent = np.array(
        [
            np.searchsorted(np.cumsum(probabilities[index]), uniforms[index])
            for index in range(spec.n)
        ],
        dtype=int,
    )

    high_difficulty_probability = np.full(spec.n, 0.20)
    if spec.scenario == "S6":
        high_difficulty_probability[after] = 0.80
    difficulty = (rng.random(spec.n) < high_difficulty_probability).astype(int)
    baseline_error = np.where(difficulty == 1, 0.25, 0.08)
    error_probability = np.broadcast_to(baseline_error[:, np.newaxis], (spec.n, spec.coders)).copy()

    changed_coders: tuple[int, ...] = ()
    if spec.scenario == "S1":
        changed_coders = (0,)
    elif spec.scenario == "S14":
        changed_coders = tuple(range((spec.coders + 1) // 2))
    if changed_coders:
        for coder in changed_coders:
            error_probability[after, coder] = np.clip(
                error_probability[after, coder] + spec.effect, 0.0, 0.95
            )
    labels = _draw_ordinal_labels(latent, error_probability, spec.categories, rng)

    reference_error = np.full((spec.n, 1), 0.03)
    if spec.scenario == "S15":
        reference_error[after, 0] = min(0.95, 0.03 + max(spec.effect, 0.25))
    reference = _draw_ordinal_labels(latent, reference_error, spec.categories, rng)[:, 0]
    return SimulatedPanel(
        labels=labels,
        reference=reference,
        latent_labels=latent,
        difficulty_predefined=difficulty,
        change_index=change_index,
        changed_coders=changed_coders,
        scenario=spec.scenario,
        categories=spec.categories,
    )
