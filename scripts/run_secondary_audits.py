#!/usr/bin/env python3
"""Run predeclared MultiPref secondary dimensions without primary profiles."""

from __future__ import annotations

from pathlib import Path

from coderdrift.audit import audit
from coderdrift.config import AuditConfig

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    base = AuditConfig.from_yaml(ROOT / "configs/multipref.yml")
    for dimension in ("helpful", "truthful", "harmless"):
        config = base.model_copy(
            update={
                "dimension": dimension,
                "requested_mode": "exploratory",
                "profile_id": None,
                "family_definition": None,
                "family_size": None,
                "output_dir": ROOT / f"evaluation/multipref/secondary_{dimension}",
                "random_seed": base.random_seed + len(dimension),
            }
        )
        audit(config)


if __name__ == "__main__":
    main()
