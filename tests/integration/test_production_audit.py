from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from coderdrift.audit import audit
from coderdrift.config import AuditConfig

EXPECTED = {
    "manifest.json",
    "validated_config.yml",
    "eligibility.csv",
    "data_summary.json",
    "overall_metrics.csv",
    "batch_metrics.csv",
    "window_metrics.csv",
    "coder_profiles.csv",
    "category_profiles.csv",
    "reference_profiles.csv",
    "change_points.csv",
    "alert_families.csv",
    "dataset_union.csv",
    "stability_regions.csv",
    "case_mix_sensitivity.csv",
    "missingness_overlap.csv",
    "warnings.json",
    "report.html",
    "logs/run.log",
}


def make_panel(path: Path, n: int = 120) -> None:
    rows: list[dict[str, object]] = []
    for sequence in range(1, n + 1):
        label = "yes" if sequence % 3 else "no"
        rows.extend(
            [
                {"item_id": f"i{sequence}", "coder_id": "a", "label": label, "sequence": sequence},
                {"item_id": f"i{sequence}", "coder_id": "b", "label": label, "sequence": sequence},
            ]
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_audit_writes_complete_self_contained_bundle(tmp_path: Path) -> None:
    data = tmp_path / "panel.csv"
    make_panel(data)
    output = tmp_path / "run"
    config = AuditConfig(
        data=data,
        label_type="nominal",
        requested_mode="exploratory",
        evidence_channel="peer",
        output_dir=output,
        support_replicates=10,
    )
    result = audit(config)
    files = {str(path.relative_to(result)) for path in result.rglob("*") if path.is_file()}
    assert EXPECTED <= files
    assert "figures/temporal_profiles.svg" in files
    assert "figures/temporal_profiles.pdf" in files
    html = (result / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html
    assert "confidence interval" in html
    svg = (result / "figures" / "temporal_profiles.svg").read_text(encoding="utf-8")
    assert "Temporal reliability profiles" not in svg
    manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "coderdrift-run-1"
    assert "report.html" in manifest["output_hashes"]


def test_audit_rerun_is_deterministic(tmp_path: Path) -> None:
    data = tmp_path / "panel.csv"
    make_panel(data)
    output = tmp_path / "run"
    config = AuditConfig(
        data=data,
        label_type="nominal",
        requested_mode="exploratory",
        evidence_channel="peer",
        output_dir=output,
        support_replicates=10,
    )
    audit(config)
    first = (output / "manifest.json").read_bytes()
    audit(config)
    second = (output / "manifest.json").read_bytes()
    assert first == second
