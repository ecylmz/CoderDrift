# Calibration tutorial

Calibration belongs to a declared annotation design. Do not calibrate on the real outcome that the profile will later audit.

## 1. Write a development configuration

Declare the metric, assignment design, primary dimension, minimum sequence length, family size, candidate penalties, practical effect, support threshold, stable baseline, process changes, and two disjoint seed namespaces. Development and locked replications must be large enough for the requested false-alert bounds.

## 2. Select on development seeds

```bash
uv run coderdrift calibrate path/to/calibration.yml
```

The development artifact records every candidate. Selection follows the declared rule. Real annotation outcomes are not an input.

## 3. Lock on untouched seeds

```bash
uv run coderdrift lock-profile runs/calibration-name
```

The lock step checks sequence and family false-alert bounds plus the required recall. A failed gate raises an error. It never searches for a more favorable penalty. A passing profile is written once; changing its content requires a new profile identifier and version.

## 4. Audit compatibility

A production configuration can request primary mode only with the new profile ID. CoderDrift compares the dataset role, channel, label type and order, dimension, assignment design, workload, and family. Incompatibility is recorded in `eligibility.csv` and the result is downgraded.

## Interpretation

Calibration controls behavior for the simulated design and supported effect domain. It does not make the detector universal. Failed stress conditions belong in the validation record and in any paper that relies on the profile.
