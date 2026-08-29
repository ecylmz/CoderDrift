# Methodology and inferential scope

## Evidence channels

For peer analysis, CoderDrift computes the mean normalized label distance between one coder and the other coders assigned to the same item. The result is leave-one-out and depends on observed overlap. Reference analysis computes normalized distance from a declared, fallible external label. The channels are calibrated and reported separately.

Static percent agreement, Krippendorff's alpha, Gwet's AC1/AC2, and finite pairwise weighted kappa provide context; they do not replace ordered analysis.

## Detection and support

The temporal detector is PELT with an L2 cost. A candidate must satisfy the profile's penalty, minimum-segment, and observed-metric effect rules. In calibrated primary mode, a segment-wise block bootstrap repeats detection while preserving order within estimated segments. Non-detections count against support. Quantiles among detected bootstrap locations form an empirical stability region, not a confidence interval for a latent causal change.

## Simulation-conditional family calibration

Let `G` denote the complete null data-generating process declared by a locked profile and let `A` denote at least one support-qualified alert in its analysis family. The calibrated Monte Carlo quantity is

```text
P_G(A) = P_G(at least one false alert in the declared analysis family).
```

The reported Clopper--Pearson value is an exact one-sided confidence bound for the Bernoulli event probability estimated from independent simulated family replicates. For Table 4, there are 5,000 such replicates under each declared locked generator. Sequences within a family share items or assignment structure; pooled sequence alert rates are descriptive and receive no binomial bound.

CoderDrift does not provide distribution-free FWER control for arbitrary real annotation datasets. Calibration transports only to datasets compatible with the declared null DGP, family, scale, evidence channel, length domain, dependence, overlap, missingness, heterogeneity, and reference assumptions. Secondary dimensions do not silently join a primary family.

## Validation layers

The evidence has four distinct roles:

1. Locked in-profile simulations evaluate the three built-in abrupt-midpoint profiles under their declared generators.
2. The robustness benchmark applies the unchanged frozen policies to prespecified departures; failures narrow the validity domain and never trigger retuning.
3. Structure-preserving semi-synthetic validation keeps the observed MultiPref assignment graph while injecting known temporal outcomes; it is not external real-world ground truth.
4. MultiPref and WebCrowd25K observational audits illustrate reporting and diagnostic sensitivity without temporal ground truth.

## Sensitivity and limitations

Case-mix standardization is secondary and does not remove confounding. Restricted and block permutation, circular shift, pseudo-time, ordered block resampling, and reversal answer different diagnostic questions. Circular shift preserves temporal structure and reversal checks algorithmic symmetry only.

The built-in profiles remain narrow abrupt-midpoint profiles. New robustness evidence shows material degradation for weak, gradual, late, multiple-change, dependent, changing-overlap, and composition-shift settings. A new study should use descriptive output or complete its own prospective calibration.
