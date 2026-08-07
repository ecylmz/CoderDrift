#!/usr/bin/env python3
"""Validate Zenodo metadata and prepare a local, non-publishing deposit bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = (
    "coderdrift-1.0.0-py3-none-any.whl",
    "coderdrift-1.0.0-reproduction.zip",
    "coderdrift-1.0.0.tar.gz",
    "SHA256SUMS",
)
DEPOSIT_VERSION = "1.0.0"
DEPOSIT_LANGUAGE = "eng"
REQUIRED_METADATA = {
    "title",
    "publication_date",
    "upload_type",
    "description",
    "creators",
    "access_right",
    "license",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Zenodo metadata must be a JSON object")
    missing = sorted(REQUIRED_METADATA - set(payload))
    if missing:
        raise ValueError(f"Zenodo metadata is missing required fields: {missing}")
    if payload["upload_type"] != "software":
        raise ValueError("CoderDrift must be deposited with upload_type=software")
    if payload["access_right"] != "open":
        raise ValueError("CoderDrift v1.0 is an open-access software deposit")
    if payload["license"] != "bsd-3-clause":
        raise ValueError("Zenodo metadata must use the registered bsd-3-clause license ID")
    creators = payload["creators"]
    if not isinstance(creators, list) or not creators or "name" not in creators[0]:
        raise ValueError("Zenodo metadata requires at least one named creator")
    return payload


def expected_checksums(path: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name.lstrip("* ")] = digest
    return checksums


def prepare(metadata_path: Path, asset_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    metadata = load_metadata(metadata_path)
    deposit_metadata = {**metadata, "version": DEPOSIT_VERSION, "language": DEPOSIT_LANGUAGE}
    checksum_path = asset_dir / "SHA256SUMS"
    if not checksum_path.is_file():
        raise FileNotFoundError(f"release checksum manifest is absent: {checksum_path}")
    recorded = expected_checksums(checksum_path)
    files: list[dict[str, object]] = []
    for name in DEFAULT_ASSETS:
        path = asset_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"release asset is absent: {path}")
        digest = sha256_file(path)
        if name != "SHA256SUMS" and recorded.get(name) != digest:
            raise ValueError(f"release checksum mismatch: {name}")
        files.append({"name": name, "sha256": digest, "size_bytes": path.stat().st_size})
    output_dir.mkdir(parents=True, exist_ok=True)
    deposit_path = output_dir / "zenodo-deposit-metadata.json"
    manifest_path = output_dir / "zenodo-upload-manifest.json"
    deposit_path.write_text(
        json.dumps({"metadata": deposit_metadata}, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    manifest_path.write_text(
        json.dumps(
            {
                "deposit_state": "prepared_not_published",
                "doi": None,
                "deposit_metadata_sha256": sha256_file(deposit_path),
                "metadata_sha256": sha256_file(metadata_path),
                "files": files,
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return deposit_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / ".zenodo.json")
    parser.add_argument("--asset-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    deposit_path, manifest_path = prepare(args.metadata, args.asset_dir, args.output_dir)
    print(deposit_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
