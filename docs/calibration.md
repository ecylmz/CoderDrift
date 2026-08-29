# Prospective calibration for a new design

Calibration is dataset- and design-specific. It estimates detector behavior under a declared simulation generator; it does not create a universal detector or a distribution-free false-alert guarantee. Never calibrate on the temporal outcomes that the resulting profile will audit.

## Declare the design and null generator

Start from
[`configs/examples/calibration_custom_design.yml`](https://github.com/ecylmz/CoderDrift/blob/main/configs/examples/calibration_custom_design.yml).
The configuration declares every feature used by the simulator:

- sequence-length domain, family size, label type, scale, and label probabilities;
- baseline target error and peer or fallible-reference evidence channel;
- fixed, rotating, or changing assignment overlap and peer composition;
- absent, MCAR, or increasing missingness;
- item-difficulty, target-coder, and peer-coder heterogeneity;
- independent, AR(1), or local-block dependence;
- stable or changing item and coder composition;
- stable, abrupt, gradual, and multiple-change scenarios, locations, and effects;
- reference fallibility when a reference channel is used; and
- disjoint development and locked-validation seed namespaces.

The null DGP is the complete stable process formed by these declarations. For an analysis family, the calibrated event is

```text
at least one support-qualified alert in the declared family.
```

Changing any design assumption creates a different calibration problem.

## Development calibration and candidate selection

```bash
uv run coderdrift calibrate configs/examples/calibration_custom_design.yml
```

Development seeds evaluate every prespecified penalty on common scenarios. The selection rule is stored before locked seeds are touched. Real annotation outcomes are not an input. The artifacts include the complete replicate table, scenario summary, candidate table, configuration, selection decision, and SHA-256 manifest.

## Independent locked validation

```bash
uv run coderdrift lock-profile evaluation/revision/custom_calibration
```

Locked validation uses only the separately declared locked namespace. It reports descriptive pooled sequence rates and exact one-sided 95% Clopper--Pearson bounds for independent Monte Carlo family events. Sequences within a simulated family may share items and assignments, so CoderDrift does not attach a binomial confidence bound to their pooled rate.

If a gate fails, locking stops. It does not search another penalty, lower the support requirement, inspect the target dataset, or write a primary profile. A passing profile is write-once and records the null DGP, validated change shapes, location/effect/length domains, dependence, overlap, missingness, heterogeneity, unsupported conditions, and artifact hashes.

## Inspect and use a passing profile

```bash
uv run coderdrift profiles list
uv run coderdrift profiles inspect PROFILE_ID
uv run coderdrift audit path/to/audit.yml
```

A custom primary audit must declare the same simulation design. Compatibility is fail-closed: an absent or different design, channel, scale, dimension, family, or minimum length causes a downgrade to descriptive or exploratory output.

## Committed demonstration outcome

The provided custom design is independent of MultiPref and WebCrowd25K. Its development stage selected penalty `0.20`, but untouched locked validation produced 21 support-qualified family alerts in 200 independent null-family replicates (Monte Carlo rate `0.105`; one-sided 95% Clopper--Pearson upper bound `0.1477`). The minimum support-qualified recall across declared changes was `0.96`. Because the family bound exceeded the prespecified `0.05` gate, no profile was created and no retuning was performed. The failed workflow is retained under `evaluation/revision/custom_calibration/` as a reproducible demonstration of fail-closed behavior, not evidence that every new design can be calibrated successfully.

Unsupported designs remain descriptive or exploratory until a separate prospective workflow passes. Calibration cannot establish that an observed alert represents fatigue, deterioration, negligence, bias, or another cause.
