#!/usr/bin/env python3
"""Build deterministic public release and reproduction archives."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = "1.1.0"
ZIP_TIMESTAMP = (2026, 8, 29, 0, 0, 0)

REPRODUCTION_ROOT_FILES = (
    ".python-version",
    ".zenodo.json",
    "CHANGELOG.md",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "LICENSE",
    "README.md",
    "SECURITY.md",
    "codemeta.json",
    "mkdocs.yml",
    "pyproject.toml",
    "release_notes.md",
    "uv.lock",
)
REPRODUCTION_TREES = (
    "artifacts/phase0",
    "artifacts/phase0b",
    "artifacts/phase0c",
    "configs",
    "docs",
    "evaluation",
    "examples/data",
    "locks",
    "profiles",
    "scripts",
    "src",
    "tests",
)
FORBIDDEN_PARTS = {
    "__pycache__",
    "audit",
    "output",
    "peer_audit",
    "reference_audit",
    "secondary_harmless",
    "secondary_helpful",
    "secondary_truthful",
}
FORBIDDEN_SUFFIXES = {".aux", ".bbl", ".blg", ".log", ".out", ".pyc", ".spl"}
FORBIDDEN_RELATIVE_PATHS = {
    "scripts/build_manuscript_assets.py",
    "scripts/build_paper_figures.py",
}


def is_public_file(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return (
        path.is_file()
        and not FORBIDDEN_PARTS.intersection(relative.parts)
        and relative.as_posix() not in FORBIDDEN_RELATIVE_PATHS
        and path.suffix not in FORBIDDEN_SUFFIXES
    )


def collect_reproduction_files() -> list[Path]:
    paths = [ROOT / name for name in REPRODUCTION_ROOT_FILES]
    for tree in REPRODUCTION_TREES:
        paths.extend(path for path in (ROOT / tree).rglob("*") if is_public_file(path))
    selected = sorted({path for path in paths if is_public_file(path)})
    missing = [name for name in REPRODUCTION_ROOT_FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"required release files are absent: {missing}")
    return selected


def write_zip(destination: Path, files: list[Path], prefix: str) -> None:
    with zipfile.ZipFile(
        destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in files:
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(f"{prefix}/{relative}", ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compresslevel=9)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir()
    subprocess.run(["uv", "build", "--out-dir", str(DIST)], cwd=ROOT, check=True)
    build_ignore = DIST / ".gitignore"
    if build_ignore.is_file():
        build_ignore.unlink()

    write_zip(
        DIST / f"coderdrift-{VERSION}-reproduction.zip",
        collect_reproduction_files(),
        f"coderdrift-{VERSION}-reproduction",
    )
    artifacts = sorted(
        path for path in DIST.iterdir() if path.is_file() and not path.name.startswith(".")
    )
    checksums = "".join(f"{sha256(path)}  {path.name}\n" for path in artifacts)
    checksum_file = DIST / "SHA256SUMS"
    checksum_file.write_text(checksums, encoding="utf-8")
    for path in [*artifacts, checksum_file]:
        print(f"{sha256(path)}  {path.name}")


if __name__ == "__main__":
    main()
