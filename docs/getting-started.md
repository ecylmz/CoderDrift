# Getting started

## Install

CoderDrift uses Python 3.12 or newer within the supported range and a locked `uv` environment. These commands reproduce the SoftwareX release, CoderDrift 1.0.1.

```bash
git clone --branch v1.0.1 --depth 1 https://github.com/ecylmz/CoderDrift.git
cd CoderDrift
uv sync --frozen
uv run coderdrift version
```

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
