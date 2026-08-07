"""Privacy-preserving adapter helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path


def pseudonym(dataset: str, value: object) -> str:
    return hashlib.sha256(f"coderdrift:{dataset}:{value}".encode()).hexdigest()[:20]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
