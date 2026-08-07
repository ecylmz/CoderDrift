"""Checksummed, non-proprietary acquisition without raw-data redistribution."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from coderdrift.io.common import sha256_file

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


def fetch_file(filename: str, destination_dir: Path) -> Path:
    if filename not in SOURCES:
        raise ValueError(f"unknown pinned source: {filename}")
    url, expected = SOURCES[filename]
    destination = destination_dir / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "CoderDrift/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            with destination.open("wb") as stream:
                shutil.copyfileobj(response, stream)
    actual = sha256_file(destination)
    if actual != expected:
        raise RuntimeError(
            f"checksum mismatch for {filename}: expected {expected}, observed {actual}"
        )
    return destination


def extract_webcrowd(archive: Path, destination_dir: Path) -> Path:
    target = destination_dir / "webcrowd25k"
    if target.exists():
        return target
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if any(
            Path(member.filename).is_absolute() or ".." in Path(member.filename).parts
            for member in members
        ):
            raise RuntimeError("unsafe path in WebCrowd25K archive")
        bundle.extractall(target)
    return target
