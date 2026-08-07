# Methodology

## What is measured

For peer analysis, CoderDrift computes the mean normalized label distance between one coder and the other coders assigned to the same item. The result is leave-one-out and depends on observed overlap. For reference analysis, it computes normalized distance from the declared external label. The two channels are calibrated separately.

Static context includes percent agreement, Krippendorff's alpha, Gwet's AC1 or AC2, and mean pairwise weighted kappa. These coefficients summarize the complete panel. They do not replace the ordered analysis.

## Candidate detection

The temporal detector is PELT with an L2 cost. A candidate must satisfy the profile's penalty, minimum segment, and practical effect rules. In calibrated primary mode, a segment-wise block bootstrap repeats detection while preserving order within estimated segments. Non-detections count against support. Quantiles among detected bootstrap locations form an empirical stability region. The region is not a confidence interval.

## Multiplicity

Profiles state the eligible analysis family before outcomes are inspected. Locked simulations bound sequence and family false alerts. The paired Web profiles also state a dataset-union bound. Secondary dimensions do not silently join the primary family.

## Sensitivity and falsification

Case-mix standardization uses strata observed on both sides of a candidate. It is secondary and does not remove confounding. Restricted permutation, block permutation, circular shift, pseudo-time, ordered block resampling, and reversal answer different diagnostic questions. In particular, circular shift preserves temporal structure and reversal checks algorithmic symmetry only.

## Validated scope

The three bundled profiles validate a single abrupt midpoint change under their documented assignment designs. Gradual, boundary, off-grid, dependent, multi-change, shared-change, and reference-noise scenarios remain stress conditions. A new study should use descriptive output or run a prospective calibration.
