from __future__ import annotations

import numpy as np

from coderdrift.simulation.baselines import (
    fixed_batch_decline,
    global_agreement_only,
    rolling_fixed_threshold,
    ura_style_static_coder_to_team,
)
from coderdrift.simulation.design import benchmark_cells


def test_benchmark_has_exactly_192_unique_cells() -> None:
    cells = benchmark_cells()
    assert len(cells) == 192
    assert len({cell.cell_id for cell in cells}) == 192
    assert {cell.channel_role for cell in cells} == {
        "multipref_overall_peer",
        "webcrowd_peer_n500",
        "webcrowd_binary_reference",
    }
    assert all(
        sum(cell.channel_role == role for cell in cells) == 64
        for role in {cell.channel_role for cell in cells}
    )


def test_benchmark_preserves_negative_and_unsupported_conditions() -> None:
    cells = benchmark_cells()
    shapes = {cell.change_shape for cell in cells}
    assert {
        "stable",
        "abrupt",
        "gradual",
        "temporary",
        "two_change",
        "prevalence_only",
        "difficulty_only",
        "shared_change",
        "reference_noise_only",
    } <= shapes
    assert any(cell.serial_rho == 0.8 for cell in cells)
    assert any(cell.tie_rule == "random_within_second" for cell in cells)
    assert any(cell.missing_rate == 0.3 for cell in cells)
    assert any(not cell.primary_supported for cell in cells)


def test_static_baselines_never_masquerade_as_temporal_alerts() -> None:
    changed = np.concatenate([np.zeros(100), np.ones(100)])
    assert not global_agreement_only(changed)
    assert not ura_style_static_coder_to_team(changed)
    assert fixed_batch_decline(changed)
    assert rolling_fixed_threshold(changed)
