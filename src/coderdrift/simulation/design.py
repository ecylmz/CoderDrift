"""Deterministic 192-cell cross-channel benchmark design."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TypedDict


@dataclass(frozen=True)
class BenchmarkCell:
    cell_id: str
    channel_role: str
    dataset: str
    channel: str
    dataset_design: str
    label_distribution: str
    n: int
    scenario: str
    change_shape: str
    effect: float
    location: float
    missing_rate: float
    serial_rho: float
    tie_rate: float
    tie_rule: str
    stress_class: str
    primary_supported: bool

    def as_record(self) -> dict[str, object]:
        return asdict(self)


CHANNELS = (
    ("multipref_overall_peer", "multipref", "peer", "multipref", "multipref_overall", 250),
    ("webcrowd_peer_n500", "webcrowd25k", "peer", "webcrowd25k", "webcrowd25k", 500),
    (
        "webcrowd_binary_reference",
        "webcrowd25k",
        "reference",
        "webcrowd25k",
        "webcrowd25k",
        250,
    ),
)


class _Template(TypedDict):
    scenario: str
    change_shape: str
    effect: float
    location: float
    missing_rate: float
    serial_rho: float
    tie_rate: float
    tie_rule: str
    stress_class: str
    primary_supported: bool


def _templates() -> list[_Template]:
    rows: list[_Template] = []

    def add(
        scenario: str,
        shape: str,
        effect: float,
        location: float,
        *,
        missing: float = 0.1,
        serial: float = 0.0,
        tie: float = 0.0,
        tie_rule: str = "none",
        stress: str,
        supported: bool = False,
    ) -> None:
        rows.append(
            {
                "scenario": scenario,
                "change_shape": shape,
                "effect": effect,
                "location": location,
                "missing_rate": missing,
                "serial_rho": serial,
                "tie_rate": tie,
                "tie_rule": tie_rule,
                "stress_class": stress,
                "primary_supported": supported,
            }
        )

    # Eight stable controls span missingness, dependence, and ordering threats.
    for index, (missing, serial, tie, rule) in enumerate(
        [
            (0.0, 0.0, 0.0, "none"),
            (0.1, 0.0, 0.0, "none"),
            (0.3, 0.0, 0.0, "none"),
            (0.1, 0.3, 0.0, "none"),
            (0.1, 0.6, 0.0, "none"),
            (0.1, 0.0, 0.02, "row_id"),
            (0.1, 0.0, 0.02, "random_within_second"),
            (0.3, 0.6, 0.02, "row_id"),
        ]
    ):
        add(
            f"stable_{index:02d}",
            "stable",
            0.0,
            0.5,
            missing=missing,
            serial=serial,
            tie=tie,
            tie_rule=rule,
            stress="stable_control",
            supported=index in {0, 1},
        )
    # Sixteen abrupt cells separate effect, location, and missingness.
    for effect in (0.30, 0.45):
        for location in (0.20, 0.35, 0.50, 0.80):
            for missing in (0.0, 0.3):
                add(
                    f"abrupt_e{effect:.2f}_l{location:.2f}_m{missing:.1f}",
                    "abrupt",
                    effect,
                    location,
                    missing=missing,
                    stress="abrupt_location_missingness",
                    supported=location == 0.50,
                )
    # Twenty-eight identification and shape cells (four variants each).
    for shape in (
        "gradual",
        "temporary",
        "two_change",
        "prevalence_only",
        "difficulty_only",
        "shared_change",
        "reference_noise_only",
    ):
        for variant, (effect, location, missing) in enumerate(
            [(0.30, 0.35, 0.1), (0.30, 0.50, 0.3), (0.45, 0.50, 0.1), (0.45, 0.65, 0.3)]
        ):
            add(
                f"{shape}_{variant:02d}",
                shape,
                effect,
                location,
                missing=missing,
                stress="shape_or_identification",
            )
    # Twelve ordering/dependence cells complete the 64 templates.
    for index, (serial, tie, rule, location) in enumerate(
        [
            (0.3, 0.0, "none", 0.50),
            (0.6, 0.0, "none", 0.50),
            (0.8, 0.0, "none", 0.50),
            (0.3, 0.0, "none", 0.25),
            (0.6, 0.0, "none", 0.75),
            (0.8, 0.0, "none", 0.25),
            (0.0, 0.01, "row_id", 0.50),
            (0.0, 0.05, "row_id", 0.50),
            (0.0, 0.01, "random_within_second", 0.50),
            (0.0, 0.05, "random_within_second", 0.50),
            (0.6, 0.02, "row_id", 0.25),
            (0.6, 0.02, "random_within_second", 0.75),
        ]
    ):
        add(
            f"serial_tie_{index:02d}",
            "abrupt",
            0.30 if index % 2 == 0 else 0.45,
            location,
            serial=serial,
            tie=tie,
            tie_rule=rule,
            stress="serial_or_tie",
        )
    assert len(rows) == 64
    return rows


def benchmark_cells() -> tuple[BenchmarkCell, ...]:
    cells: list[BenchmarkCell] = []
    for role, dataset, channel, design, labels, n in CHANNELS:
        for index, template in enumerate(_templates()):
            cells.append(
                BenchmarkCell(
                    cell_id=f"{role}_{index:02d}",
                    channel_role=role,
                    dataset=dataset,
                    channel=channel,
                    dataset_design=design,
                    label_distribution=labels,
                    n=n,
                    **template,
                )
            )
    assert len(cells) == 192
    return tuple(cells)
