"""Acquire the two Phase 0 datasets at pinned or checksummed revisions."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

MULTIPREF_REVISION = "12910233a0238a997ebe425656e9dfed7b0ff031"
SOURCES = {
    "multipref-train.parquet": (
        "https://huggingface.co/datasets/allenai/multipref/resolve/"
        f"{MULTIPREF_REVISION}/data/train-00000-of-00001.parquet",
        "14dfd204e4e25e426a49904e738e1edd5269bc5fcd5fc3b2b9344864c3569d87",
    ),
    "multipref-README.md": (
        f"https://huggingface.co/datasets/allenai/multipref/raw/{MULTIPREF_REVISION}/README.md",
        "0b1b1fb91a2039a3a19c82cd257888ce8d3e37129c4c57d2cf911ab230e735c2",
    ),
    "webcrowd25k.zip": (
        "https://ir.ischool.utexas.edu/webcrowd25k/webcrowd25k.zip",
        "b88bddedb77df58de9e02679ed6b61242af00dde7cc71de4a6d501ca12114d9c",
    ),
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "CoderDrift-Phase0/0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            with destination.open("wb") as output:
                shutil.copyfileobj(response, output)
    actual = digest(destination)
    if actual != expected_sha256:
        raise RuntimeError(
            f"Checksum mismatch for {destination}: expected {expected_sha256}, got {actual}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=Path("data/external"))
    args = parser.parse_args()
    for filename, (url, expected) in SOURCES.items():
        fetch(url, args.destination / filename, expected)
    archive = args.destination / "webcrowd25k.zip"
    extract_root = args.destination / "webcrowd25k"
    if not extract_root.exists():
        with zipfile.ZipFile(archive) as bundle:
            members = bundle.infolist()
            if any(
                Path(member.filename).is_absolute() or ".." in Path(member.filename).parts
                for member in members
            ):
                raise RuntimeError("Unsafe path detected in WebCrowd25K archive")
            bundle.extractall(extract_root)


if __name__ == "__main__":
    main()
