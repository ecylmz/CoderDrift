#!/usr/bin/env python3
"""Write the real-outcome pre-analysis lock."""

from __future__ import annotations

import json
from pathlib import Path

from coderdrift.provenance.preanalysis import build_lock

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    output = ROOT / "locks/real_outcome_preanalysis.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(build_lock(ROOT), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
