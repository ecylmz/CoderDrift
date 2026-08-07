# Data acquisition and governance

CoderDrift does not redistribute third-party raw datasets.

## MultiPref

The built-in adapter pins Hugging Face revision `12910233a0238a997ebe425656e9dfed7b0ff031`. Fetch and prepare it with:

```bash
uv run coderdrift datasets multipref fetch
uv run coderdrift datasets multipref prepare
```

The prepared file excludes prompt and response text and pseudonymizes evaluator identifiers. Verify the source hash in `locks/real_outcome_preanalysis.json` before reproducing the published audit.

## WebCrowd25K

Obtain the official research archive under its provider's terms, then run:

```bash
uv run coderdrift datasets webcrowd25k fetch
uv run coderdrift datasets webcrowd25k prepare
```

The adapter excludes behavioral events, pseudonymizes workers, and records excluded rows. The binary-reference mapping follows the published collapse. TREC judgments remain a fallible external reference and are never called ground truth.

## Complete reproduction

With both lawful inputs present under `data/external/`:

```bash
uv sync --frozen
uv run python scripts/reproduce_all.py
```

Without those inputs, the same command verifies the committed benchmark, aggregate real-result hashes, frozen calibration and confirmation evidence, examples, and tests. Add `--rerun-benchmark` to recompute all 19,200 expanded stress panels.
