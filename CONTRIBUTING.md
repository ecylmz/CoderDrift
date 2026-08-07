# Contributing

CoderDrift accepts bug fixes, documentation work, new tests, and proposals for
new dataset adapters or calibration designs. A new built-in primary profile
needs a prospective simulation protocol, disjoint development and locked seed
namespaces, declared family membership, preserved failed stresses, and an
immutable validation record. Do not tune a profile against the target real-data
outcome.

Set up the repository with:

```bash
uv sync --frozen
uv run ruff check .
uv run mypy src
uv run pytest -q
uv run mkdocs build --strict
```

Keep third-party raw data under ignored `data/external/` paths. Tests should use
synthetic fixtures. Pull requests must state which evidence mode and profile
compatibility rules they affect. A change that broadens primary inference also
needs a new scientific lock and a narrowly justified version change.
