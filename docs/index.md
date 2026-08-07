# CoderDrift 1.0

CoderDrift audits whether annotation disagreement changes over annotation order. It supports nominal and ordinal multi-rater data, leave-one-out peer comparisons, and declared external references.

The package has three evidence modes. Descriptive mode reports agreement and temporal profiles. Exploratory mode adds uncalibrated change candidates. Calibrated primary mode is available only when the design matches an immutable profile. A failed match causes a downgrade, not a guessed threshold.

CoderDrift does not diagnose fatigue, negligence, bias, or coder deterioration. Peer results are relative to the observed peer group. External references are treated as fallible.

## Built-in primary roles

| Role | Minimum sequence | Family | Meaning |
|---|---:|---:|---|
| MultiPref overall peer | 250 | 64 | Peer-relative divergence |
| WebCrowd25K ordinal peer | 500 | 17 | Peer-relative divergence |
| WebCrowd25K binary reference | 250 | 28 | Change relative to a fallible reference |

These minima belong to their stated roles. They are not defaults for new datasets.
