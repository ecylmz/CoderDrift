# CoderDrift 1.1.0

CoderDrift 1.1.0 adds a genuinely design-aware prospective calibration
workflow, a prespecified robustness benchmark, and structure-preserving
semi-synthetic validation. Existing v1.0.x built-in profile parameters,
locked evidence, and observational results remain unchanged. The v1.1.0
archive DOI is pending; the preceding v1.0.1 release remains archived at
https://doi.org/10.5281/zenodo.21855066.

The release includes:

- nominal and ordinal long-form validation;
- static agreement, peer-discordance, and fallible-reference metrics;
- descriptive, exploratory, and calibrated primary modes;
- prospective custom-design calibration with immutable, fail-closed profile
  locking and explicit provenance;
- PELT candidates, effect filtering, bootstrap support, and empirical location
  stability regions;
- simulation-conditional analysis-family and paired-dataset union accounting;
- case-mix and temporal falsification diagnostics;
- three narrowly validated built-in profiles;
- the frozen 192-cell, 19,200-panel locked benchmark;
- a 27-scenario frozen-policy robustness benchmark;
- a MultiPref graph-preserving semi-synthetic validation;
- aggregate MultiPref and WebCrowd25K analyses;
- documentation and synthetic examples.

Primary alerts require a compatible calibration profile and evidence channel.
Family bounds are Monte Carlo statements conditional on the profile's declared
simulation generator, not distribution-free guarantees for arbitrary real
datasets. Alerts are not causal diagnoses and should not be used to rank or
remove individual annotators. Third-party raw datasets and record-level audit
bundles are not redistributed.

See `docs/data-acquisition.md` and `scripts/reproduce_all.py` for reproduction.
