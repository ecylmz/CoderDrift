"""Generate all pinned Phase 0 suitability-audit artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from coderdrift.phase0.datasets import audit_multipref, audit_webcrowd25k


def main() -> None:
    external = Path("data/external")
    artifacts = Path("artifacts/phase0")
    multipref = audit_multipref(external / "multipref-train.parquet", artifacts)
    webcrowd = audit_webcrowd25k(
        external / "webcrowd25k/webcrowd25k",
        external / "webcrowd25k.zip",
        artifacts,
    )
    print(json.dumps({"multipref": multipref, "webcrowd25k": webcrowd}, indent=2))


if __name__ == "__main__":
    main()
