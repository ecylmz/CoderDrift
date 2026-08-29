"""CoderDrift command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from coderdrift import __version__
from coderdrift.audit import audit as run_audit
from coderdrift.calibration.development import calibrate as run_calibration
from coderdrift.calibration.locking import lock_profile
from coderdrift.calibration.profile import list_profiles, load_profile
from coderdrift.config import AuditConfig, CalibrationConfig
from coderdrift.io.acquisition import extract_webcrowd, fetch_file
from coderdrift.io.multipref import prepare_multipref
from coderdrift.io.webcrowd25k import prepare_webcrowd25k
from coderdrift.schema import AnnotationDataset
from coderdrift.simulation.benchmark import run_benchmark
from coderdrift.simulation.robustness_benchmark import run_robustness_benchmark
from coderdrift.simulation.semisynthetic import run_semisynthetic_validation

app = typer.Typer(no_args_is_help=True, help="Design-aware temporal reliability auditing.")
profiles_app = typer.Typer(no_args_is_help=True)
datasets_app = typer.Typer(no_args_is_help=True)
multipref_app = typer.Typer(no_args_is_help=True)
webcrowd_app = typer.Typer(no_args_is_help=True)
app.add_typer(profiles_app, name="profiles")
app.add_typer(datasets_app, name="datasets")
datasets_app.add_typer(multipref_app, name="multipref")
datasets_app.add_typer(webcrowd_app, name="webcrowd25k")


@app.command("version")
def version_command() -> None:
    typer.echo(__version__)


@app.command("validate")
def validate_command(config_path: Path) -> None:
    config = AuditConfig.from_yaml(config_path)
    dataset = AnnotationDataset.load(config)
    typer.echo(json.dumps(dataset.summary.__dict__, indent=2, sort_keys=True))


@app.command("describe")
def describe_command(config_path: Path) -> None:
    config = AuditConfig.from_yaml(config_path).model_copy(update={"requested_mode": "descriptive"})
    typer.echo(str(run_audit(config)))


@app.command("audit")
def audit_command(config_path: Path) -> None:
    typer.echo(str(run_audit(config_path)))


@app.command("calibrate")
def calibrate_command(config_path: Path) -> None:
    typer.echo(str(run_calibration(CalibrationConfig.from_yaml(config_path))))


@app.command("lock-profile")
def lock_profile_command(calibration_run: Path) -> None:
    typer.echo(str(lock_profile(calibration_run)))


@app.command("benchmark")
def benchmark_command(config_path: Path) -> None:
    typer.echo(str(run_benchmark(config_path)))


@app.command("benchmark-robustness")
def benchmark_robustness_command(config_path: Path) -> None:
    typer.echo(str(run_robustness_benchmark(config_path)))


@app.command("validate-semisynthetic")
def validate_semisynthetic_command(config_path: Path) -> None:
    typer.echo(str(run_semisynthetic_validation(config_path)))


@app.command("report")
def report_command(run_directory: Path) -> None:
    report = run_directory / "report.html"
    if not report.is_file():
        raise typer.BadParameter("run directory does not contain report.html")
    typer.echo(str(report))


@profiles_app.command("list")
def profiles_list_command() -> None:
    for profile_id in list_profiles():
        typer.echo(profile_id)


@profiles_app.command("inspect")
def profiles_inspect_command(profile_id: str) -> None:
    profile = load_profile(profile_id)
    typer.echo(profile.model_dump_json(indent=2))


@multipref_app.command("fetch")
def multipref_fetch(destination: Path = Path("data/external")) -> None:
    typer.echo(str(fetch_file("multipref-train.parquet", destination)))
    typer.echo(str(fetch_file("multipref-README.md", destination)))


@multipref_app.command("prepare")
def multipref_prepare(
    source: Path = Path("data/external/multipref-train.parquet"),
    output: Path = Path("data/derived"),
) -> None:
    typer.echo(json.dumps(prepare_multipref(source, output), indent=2, sort_keys=True))


@webcrowd_app.command("fetch")
def webcrowd_fetch(destination: Path = Path("data/external")) -> None:
    archive = fetch_file("webcrowd25k.zip", destination)
    typer.echo(str(extract_webcrowd(archive, destination)))


@webcrowd_app.command("prepare")
def webcrowd_prepare(
    archive_dir: Path = Path("data/external/webcrowd25k/webcrowd25k"),
    archive: Path = Path("data/external/webcrowd25k.zip"),
    output: Path = Path("data/derived"),
) -> None:
    typer.echo(
        json.dumps(prepare_webcrowd25k(archive_dir, archive, output), indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    app()
