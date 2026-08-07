"""Leave-one-out peer-relative discordance."""

from __future__ import annotations

import numpy as np
import pandas as pd


def peer_discordance(
    frame: pd.DataFrame,
    *,
    label_order: tuple[str | int, ...],
    label_type: str = "ordinal",
) -> pd.DataFrame:
    ranks = {value: index for index, value in enumerate(label_order)}
    undeclared = set(frame["label"]) - set(ranks)
    if undeclared:
        raise ValueError(f"labels absent from declared scale: {sorted(undeclared, key=str)}")
    if label_type not in {"nominal", "ordinal"}:
        raise ValueError("label_type must be nominal or ordinal")
    scale = len(label_order) - 1
    if scale < 1:
        raise ValueError("at least two labels are required")
    records: list[dict[str, object]] = []
    group_keys = ["dimension", "item_id"]
    for (dimension, item_id), group in frame.groupby(group_keys, sort=False):
        if group["coder_id"].nunique() < 2:
            continue
        group_ranks = group["label"].map(ranks).to_numpy(dtype=float)
        coder_ids = group["coder_id"].astype(str).to_numpy()
        sequences = group["sequence"].to_numpy(dtype=int)
        for index, coder_id in enumerate(coder_ids):
            peer_mask = np.arange(len(group)) != index
            distances = (
                group_ranks[peer_mask] != group_ranks[index]
                if label_type == "nominal"
                else np.abs(group_ranks[peer_mask] - group_ranks[index]) / scale
            )
            records.append(
                {
                    "dimension": dimension,
                    "item_id": item_id,
                    "coder_id": coder_id,
                    "sequence": int(sequences[index]),
                    "peer_discordance": float(distances.mean()),
                    "peer_count": int(peer_mask.sum()),
                }
            )
    output = pd.DataFrame.from_records(records)
    if output.empty:
        raise ValueError("peer analysis requires at least one overlapping item")
    return output.sort_values(["dimension", "coder_id", "sequence"]).reset_index(drop=True)
