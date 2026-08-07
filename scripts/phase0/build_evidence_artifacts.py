"""Build deterministic name, venue, source-register, and prior-art artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    config_path = Path("configs/phase0/evidence_sources.json")
    artifact_dir = Path("artifacts/phase0")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    write_json(
        artifact_dir / "name_audit.json",
        {"access_date": config["access_date"], **config["name_audit"]},
    )
    write_json(
        artifact_dir / "softwarex_venue_audit.json",
        {"access_date": config["access_date"], **config["venue_audit"]},
    )
    write_json(
        artifact_dir / "verified_sources.json",
        {"access_date": config["access_date"], "sources": config["sources"]},
    )
    rows: list[dict[str, Any]] = config["prior_art"]
    if not rows:
        raise RuntimeError("Prior-art matrix cannot be empty")
    output = artifact_dir / "prior_art_matrix.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
