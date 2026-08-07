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

## Profiles

`CalibrationProfile` is an immutable record. Its canonical bytes and SHA-256 hash cover the profile content. Use `coderdrift profiles list` and `coderdrift profiles inspect PROFILE_ID` to inspect bundled profiles.
