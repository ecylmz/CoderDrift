#!/usr/bin/env python3
"""Generate deterministic synthetic datasets used by the tutorials and tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples/data"


def nominal_panel() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    coders = ("coder_a", "coder_b", "coder_c")
    for item_index in range(1, 76):
        expected = "accept" if item_index % 3 else "reject"
        for coder_index, coder in enumerate(coders):
            flip = (item_index + coder_index * 7) % 19 == 0
            label = "reject" if expected == "accept" and flip else "accept" if flip else expected
            records.append(
                {
                    "item_id": f"N{item_index:03d}",
                    "coder_id": coder,
                    "label": label,
                    "sequence": item_index,
                    "dimension": "overall",
                    "topic": ("policy", "science", "health")[item_index % 3],
                }
            )
    return pd.DataFrame.from_records(records)


def ordinal_panel() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    coders = ("coder_a", "coder_b", "coder_c", "coder_d")
    rng = np.random.default_rng(20260807)
    for item_index in range(1, 141):
        base = int(rng.choice([0, 1, 2, 3], p=[0.15, 0.30, 0.35, 0.20]))
        for coder in coders:
            offset = int(rng.choice([-1, 0, 1], p=[0.08, 0.84, 0.08]))
            if coder == "coder_d" and item_index > 80 and item_index % 2 == 0:
                offset += 1
            records.append(
                {
                    "item_id": f"O{item_index:03d}",
                    "coder_id": coder,
                    "label": int(np.clip(base + offset, 0, 3)),
                    "sequence": item_index,
                    "dimension": "relevance",
                    "assignment_group": f"batch_{(item_index - 1) // 20 + 1}",
                }
            )
    return pd.DataFrame.from_records(records)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    nominal_panel().to_csv(OUTPUT / "nominal_stable.csv", index=False, lineterminator="\n")
    ordinal_panel().to_csv(OUTPUT / "ordinal_exploratory.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
