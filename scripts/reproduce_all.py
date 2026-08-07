#!/usr/bin/env python3
"""Verify bundled evidence and rerun all locally available CoderDrift analyses."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from coderdrift.audit import audit
from coderdrift.io.multipref import prepare_multipref
from coderdrift.io.webcrowd25k import prepare_webcrowd25k
from coderdrift.provenance.manifest import sha256_file
from coderdrift.simulation.benchmark import run_benchmark

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def ensure_historical_branch() -> None:
    branch = "phase0b/transport-calibration"
    present = subprocess.run(
        ["git", "rev-parse", "--verify", branch],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if present.returncode == 0:
        return
    remote = f"origin/{branch}"
    remote_present = subprocess.run(
        ["git", "rev-parse", "--verify", remote],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if remote_present.returncode == 0:
        subprocess.run(["git", "branch", branch, remote], cwd=ROOT, check=True)


def verify_hash_manifest(path: Path, key: str) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    hashes = payload[key]
    for relative, expected in hashes.items():
        target = ROOT / relative
        if not target.is_file():
            raise FileNotFoundError(f"manifest input is absent: {relative}")
        actual = sha256_file(target)
        if actual != expected:
            raise RuntimeError(f"hash mismatch for {relative}: {actual} != {expected}")
    return len(hashes)


def verify_artifact_manifest(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("files")
    if not isinstance(records, list) or not records:
        raise RuntimeError(f"artifact manifest has no files: {path.relative_to(ROOT)}")
    release_exclusions = {"tests/phase0c/test_scope_and_execution.py"}
    verified = 0
    for record in records:
        relative = str(record["path"])
        if relative in release_exclusions:
            # This branch-availability test is release-adapted; the machine
            # artifacts and locked code stay hashed.
            continue
        target = ROOT / relative
        if not target.is_file():
            raise FileNotFoundError(f"frozen artifact is absent: {relative}")
        if target.stat().st_size != int(record["bytes"]):
            raise RuntimeError(f"size mismatch for frozen artifact: {relative}")
        actual = sha256_file(target)
        if actual != str(record["sha256"]):
            raise RuntimeError(f"hash mismatch for frozen artifact: {relative}")
        verified += 1
    return verified


def historical_logs_available() -> tuple[bool, int]:
    lock = json.loads(
        (ROOT / "configs/phase0c/locked_confirmation.json").read_text(encoding="utf-8")
    )
    historical = lock["historical_evidence_hashes"]
    missing = [str(relative) for relative in historical if not (ROOT / str(relative)).is_file()]
    non_log = [relative for relative in missing if not relative.endswith(".log")]
    if non_log:
        raise FileNotFoundError(f"required historical evidence is absent: {non_log}")
    return not missing, len(missing)


def verify_bundled_artifacts() -> dict[str, int]:
    ensure_historical_branch()
    run([sys.executable, "scripts/phase0b/validate_phase0b_artifacts.py"])
    frozen_count = verify_artifact_manifest(
        ROOT / "artifacts/phase0b/phase0b_artifact_manifest.json"
    )
    frozen_count += verify_artifact_manifest(
        ROOT / "artifacts/phase0c/phase0c_artifact_manifest.json"
    )
    full_validator, excluded_logs = historical_logs_available()
    if full_validator:
        run([sys.executable, "scripts/phase0c/validate_phase0c_artifacts.py"])
    benchmark_count = verify_hash_manifest(
        ROOT / "evaluation/simulations/manifest.json", "deterministic_hashes"
    )
    real_count = verify_hash_manifest(
        ROOT / "evaluation/real_results_manifest.json", "output_hashes"
    )
    real_manifest = json.loads(
        (ROOT / "evaluation/real_results_manifest.json").read_text(encoding="utf-8")
    )
    lock_hash = sha256_file(ROOT / "locks/real_outcome_preanalysis.json")
    if real_manifest["preanalysis_lock_sha256"] != lock_hash:
        raise RuntimeError("real-result manifest does not match the pre-analysis lock")
    return {
        "benchmark_files": benchmark_count,
        "aggregate_real_result_files": real_count,
        "frozen_artifact_files": frozen_count,
        "historical_logs_excluded": excluded_logs,
    }


def reproduce_examples() -> None:
    run([sys.executable, "scripts/generate_example_data.py"])
    audit(ROOT / "configs/examples/nominal_descriptive.yml")
    audit(ROOT / "configs/examples/ordinal_exploratory.yml")


def real_sources() -> tuple[Path, Path, Path] | None:
    multipref = ROOT / "data/external/multipref-train.parquet"
    archive = ROOT / "data/external/webcrowd25k.zip"
    extracted = ROOT / "data/external/webcrowd25k/webcrowd25k"
    if multipref.is_file() and archive.is_file() and extracted.is_dir():
        return multipref, archive, extracted
    return None


def reproduce_real_data() -> bool:
    sources = real_sources()
    if sources is None:
        return False
    multipref, archive, extracted = sources
    prepare_multipref(multipref, ROOT / "data/derived")
    prepare_webcrowd25k(extracted, archive, ROOT / "data/derived")
    audit(ROOT / "configs/multipref.yml")
    audit(ROOT / "configs/webcrowd25k_peer.yml")
    audit(ROOT / "configs/webcrowd25k_reference.yml")
    run([sys.executable, "scripts/run_secondary_audits.py"])
    run([sys.executable, "scripts/analyze_real_results.py"])
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rerun-benchmark",
        action="store_true",
        help="rerun all 19,200 expanded stress panels before hash verification",
    )
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    if args.rerun_benchmark:
        run_benchmark(ROOT / "configs/benchmark.yml")
    verified = verify_bundled_artifacts()
    reproduce_examples()
    real_rerun = reproduce_real_data()
    if not args.skip_tests:
        run([sys.executable, "-m", "pytest", "-q"])
    print(
        json.dumps(
            {
                "status": "PASS",
                **verified,
                "examples_reproduced": True,
                "real_data_reproduced": real_rerun,
                "real_data_note": (
                    "complete local rerun"
                    if real_rerun
                    else "raw datasets absent; committed aggregate hashes verified"
                ),
                "benchmark_rerun": args.rerun_benchmark,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
