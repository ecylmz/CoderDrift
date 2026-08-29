# Changelog

## 1.1.0 - 2026-08-29

- Added a design-aware prospective calibration generator covering stable,
  abrupt, gradual, multiple-change, dependence, missingness/overlap,
  heterogeneity, composition, and fallible-reference assumptions.
- Added immutable design-domain and provenance metadata plus exact
  compatibility checks for user-created profiles.
- Added a fail-closed custom calibration example whose locked failure is
  retained without retuning or profile creation.
- Added a 27-scenario frozen-policy robustness benchmark and a
  structure-preserving MultiPref semi-synthetic validation.
- Clarified throughout that family bounds are simulation-conditional Monte
  Carlo statements, not distribution-free family-wise error guarantees.
- Preserved all v1.0.x built-in profiles and historical scientific artifacts.

## 1.0.1 - 2026-08-09

- Added Python 3.14-compatible dependency selections while retaining the
  established Python 3.12 and 3.13 pins.
- Expanded CI to Python 3.12, 3.13, and 3.14 on Ubuntu and to Python 3.12 and
  3.14 on macOS.
- Clarified stable release installation and development checkout instructions.
- Preserved the scientific implementation, v1.0 built-in profiles, locked
  validation evidence, and reported results unchanged.

## 1.0.0 - 2026-08-07

- Added canonical nominal and ordinal annotation schemas.
- Added static agreement, peer-relative, and fallible-reference metrics.
- Added descriptive, exploratory, and compatible calibrated primary modes.
- Added three immutable built-in profiles and prospective profile calibration.
- Added PELT detection, empirical stability regions, multiplicity summaries,
  case-mix sensitivity, and falsification diagnostics.
- Added a locked 192-cell benchmark and aggregate MultiPref and WebCrowd25K
  demonstrations.
- Added deterministic audit bundles, self-contained HTML, vector figures,
  documentation, examples, and validated Zenodo metadata.
- Kept manuscript materials and manuscript-only producers outside the public
  software release.
