# CoderDrift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21843017.svg)](https://doi.org/10.5281/zenodo.21843017) [![CI](https://github.com/ecylmz/CoderDrift/actions/workflows/ci.yml/badge.svg)](https://github.com/ecylmz/CoderDrift/actions/workflows/ci.yml)

CoderDrift is a Python package for auditing whether annotation disagreement
changes over annotation order. It supports nominal and ordinal multi-rater
data, leave-one-out peer comparisons, and declared external references.

The software keeps three kinds of evidence separate:

- **Descriptive:** agreement, workload, batch, and rolling profiles.
- **Exploratory:** change-point candidates that do not carry a primary claim.
- **Calibrated primary:** profile-compatible candidates that also satisfy
  eligibility, practical-effect, support, and multiplicity requirements.

CoderDrift does not diagnose fatigue, negligence, bias, or individual coder
deterioration. Peer results are relative to the observed peer group, and an
external reference is treated as fallible rather than ground truth.

## Installation

CoderDrift supports Python 3.12 through 3.14 and uses a locked `uv`
environment.

### Stable / reproducible install

```bash
git clone --branch v1.0.1 --depth 1 https://github.com/ecylmz/CoderDrift.git
cd CoderDrift
uv sync --frozen
uv run coderdrift version
```

The version command should report CoderDrift 1.0.1.

### Development checkout

For development against the latest `main` branch:

```bash
git clone https://github.com/ecylmz/CoderDrift.git
```

All runtime dependencies are open source and CPU-only. The package has no
telemetry, hosted service, or proprietary component.

## Quick start

Run the bundled nominal example:

```bash
uv run coderdrift validate configs/examples/nominal_descriptive.yml
uv run coderdrift audit configs/examples/nominal_descriptive.yml
```

Run the ordinal exploratory example:

```bash
uv run coderdrift audit configs/examples/ordinal_exploratory.yml
```

Each audit writes a deterministic bundle to the configured `output_dir`. The
bundle includes `report.html`, `manifest.json`, `eligibility.csv`, temporal
profiles, change candidates, multiplicity records, support regions, warnings,
and SVG figures. Read `eligibility.csv` before interpreting any candidate as
primary evidence.

## Input data

Each row represents one coder-item-dimension decision. Required fields are
`item_id`, `coder_id`, `label`, and the configured ordering field. Within a
dimension, coder-item pairs and per-coder order values must be unique.

```csv
item_id,coder_id,label,sequence,dimension
i001,coder_a,accept,1,overall
i001,coder_b,reject,1,overall
```

Reference-channel audits additionally require one consistent reference value
per item and an explicit declaration of the reference's provenance and
expected fallibility. Full schema and configuration details are in the
[getting-started guide](docs/getting-started.md) and
[methodology guide](docs/methodology.md).

## Built-in calibrated profiles

Version 1.0 contains three deliberately narrow profiles:

| Dataset role | Channel | Minimum sequence | Analysis family |
|---|---|---:|---:|
| MultiPref overall | peer | 250 | 64 |
| WebCrowd25K four-level labels | peer | 500 | 17 |
| WebCrowd25K binary labels | fallible reference | 250 | 28 |

These limits belong only to the named roles. A new dataset is descriptive or
exploratory until it receives its own prospective calibration.

## Included evidence and results

The repository contains:

- synthetic examples;
- a locked 192-cell, 19,200-panel validation benchmark;
- the three immutable built-in profiles;
- aggregate MultiPref and WebCrowd25K result tables;
- deterministic hashes and machine-readable provenance;
- tests and complete reproduction code.

Third-party raw datasets and record-level worker traces are not redistributed.
Their provider terms continue to apply.

## Reproduction

The public checkout is self-verifying even when third-party datasets are not
present:

```bash
uv sync --frozen
uv run python scripts/reproduce_all.py
```

This verifies the committed scientific artifacts and aggregate-result hashes,
regenerates the synthetic examples, and runs the test suite. If the lawful
third-party inputs are present in the documented local paths, the same command
also rebuilds the real-data audits and aggregate analyses. Use
`--rerun-benchmark` only when an explicit recomputation of all 19,200 benchmark
panels is required.

For development checks:

```bash
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run mkdocs build --strict
```

## Documentation

- [Getting started](docs/getting-started.md)
- [Methodology and interpretation](docs/methodology.md)
- [Calibration tutorial](docs/calibration.md)
- [Data acquisition and governance](docs/data-acquisition.md)
- [Python API](docs/api.md)

## Citation and license

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). Version 1.0.1 is
the current release in the [CoderDrift Zenodo archive](https://doi.org/10.5281/zenodo.21843017).
CoderDrift is released under the [BSD 3-Clause License](LICENSE).
