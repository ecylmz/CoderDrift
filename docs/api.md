# Python API

## `coderdrift.audit`

```python
from coderdrift import audit

output = audit("configs/examples/nominal_descriptive.yml")
print(output)
```

Runs the validated end-to-end audit and returns the output directory.

## `AuditConfig`

```python
from coderdrift import AuditConfig

config = AuditConfig.from_yaml("configs/examples/ordinal_exploratory.yml")
```

The frozen Pydantic model rejects unknown fields and invalid channel, reference, ordering, or primary-profile combinations.

## `AnnotationDataset`

```python
from coderdrift import AnnotationDataset

dataset = AnnotationDataset.load(config)
print(dataset.summary)
```

Loads CSV or Parquet, validates the canonical schema, sorts deterministically, and reports overlap and workload information.

## `coderdrift.calibrate`

```python
from coderdrift import CalibrationConfig, calibrate

calibration = CalibrationConfig.from_yaml("path/to/calibration.yml")
run_directory = calibrate(calibration)
```

Runs development-seed calibration. Profile locking is a separate fail-closed operation exposed by the CLI.

`SimulationDesignConfig` declares the null generator's assignment/overlap,
missingness, heterogeneity, dependence, composition, label distribution,
sequence-length domain, and reference fallibility. `CalibrationScenarioConfig`
declares stable, abrupt, gradual, or multiple-change validation scenarios. Every
declared field affects generation; unknown and inconsistent fields are rejected.

```bash
uv run coderdrift calibrate configs/examples/calibration_custom_design.yml
uv run coderdrift lock-profile evaluation/revision/custom_calibration
```

A failed locked gate leaves validation artifacts but creates no primary profile.

## Profiles

`CalibrationProfile` is an immutable record. Its canonical bytes and SHA-256
hash cover the profile content. Inspection also reports the calibrated null
DGP, validity domain, dependence/overlap/heterogeneity assumptions, known
unsupported conditions, and artifact provenance. Use `coderdrift profiles list`
and `coderdrift profiles inspect PROFILE_ID` to inspect bundled profiles.

## Revision validation commands

```bash
uv run coderdrift benchmark-robustness configs/revision/robustness_benchmark.yml
uv run coderdrift validate-semisynthetic configs/revision/semisynthetic_multipref.yml
```

These commands evaluate frozen policies under prespecified stress or injected
ground truth. They never select or retune a profile.
