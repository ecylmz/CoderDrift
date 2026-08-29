# Getting started

## Install

CoderDrift uses Python 3.12 or newer within the supported range and a locked
`uv` environment. Install the 1.1.0 release from its immutable tag:

```bash
git clone --branch v1.1.0 --depth 1 https://github.com/ecylmz/CoderDrift.git
cd CoderDrift
uv sync --frozen
uv run coderdrift version
```

The command should report `1.1.0`. Its archive DOI is pending. The preceding
release remains archived as `v1.0.1` at `doi:10.5281/zenodo.21855066`.

## Run the bundled examples

Generate the two deterministic synthetic panels:

```bash
uv run python scripts/generate_example_data.py
```

The nominal example stays descriptive:

```bash
uv run coderdrift validate configs/examples/nominal_descriptive.yml
uv run coderdrift audit configs/examples/nominal_descriptive.yml
```

The ordinal example requests exploratory analysis:

```bash
uv run coderdrift audit configs/examples/ordinal_exploratory.yml
```

The output directory contains CSV tables, a self-contained HTML report, a vector profile figure, warnings, and a hash manifest. Open `report.html` in a browser. Check `eligibility.csv` before reading a candidate as primary evidence.

## Canonical data

Each row is one coder-item-dimension decision. Required columns are `item_id`, `coder_id`, and `label`. The configured order column must also be present. Within a dimension, each coder-item pair and each sequence value must be unique.

```text
item_id,coder_id,label,sequence,dimension
i001,coder_a,accept,1,overall
i001,coder_b,reject,1,overall
```

Reference analysis also requires one consistent reference value per item and a complete declaration of its provenance and expected fallibility.

## Calibrate a genuinely new design

Review and copy the complete design declaration in
`configs/examples/calibration_custom_design.yml`, then run:

```bash
uv run coderdrift calibrate configs/examples/calibration_custom_design.yml
uv run coderdrift lock-profile evaluation/revision/custom_calibration
uv run coderdrift profiles inspect PROFILE_ID
uv run coderdrift audit path/to/audit.yml
```

The example intentionally retains a failed locked family gate and therefore
does not create a profile. See the calibration tutorial before changing the
design: a failed lock must not trigger automatic retuning.
