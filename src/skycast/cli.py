"""Command-line entry point for SkyCast."""

import argparse
import importlib
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

from skycast import __version__
from skycast.config import (
    DEFAULT_CONFIG_DIR,
    load_model_settings,
    load_monitoring_settings,
    load_settings,
)
from skycast.data.contracts import SourceKind
from skycast.data.pipeline import PipelineSummary, run_data_pipeline
from skycast.data.storage import build_store
from skycast.errors import ConfigError, OrchestrationError, ServiceError, SkyCastError
from skycast.ingestion.runner import UpdateSummary, update_source
from skycast.live_status import live_status
from skycast.model.pipeline import TrainingRun, train_from_store
from skycast.monitoring.performance import MonitoringReport, run_monitoring
from skycast.prediction.forecast import Forecast, predict_and_save

logger = logging.getLogger(__name__)

REFRESH_TIMEOUT_SECONDS = 1800.0
DEFAULT_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_APP_PORT = 8501


def _greet(_args: argparse.Namespace) -> int:
    """Print a greeting with the installed version."""
    print(f"Hello from SkyCast v{__version__}!")
    return 0


def _print_summary(summary: PipelineSummary) -> None:
    """Print what a data build produced."""
    print(f"Bronze: {summary.bronze_rows:,} rows")
    print(f"Silver: {summary.silver_rows:,} rows")
    print(f"Gold:   {summary.gold_rows:,} rows")
    print(f"Saved:  {summary.gold_key}")
    print(f"Latest: {summary.latest_date} (features for prediction)")


def _print_update(summary: UpdateSummary) -> None:
    """Print what a source update produced."""
    print(f"Source:    {summary.source}")
    print(f"New hours: {summary.new_hours:,}")
    print(f"Last hour: {summary.last_hour}")
    if summary.gold_rows is not None:
        print(f"Gold:      {summary.gold_rows:,} rows")


def _guarded(action: Callable[[], None], description: str) -> int:
    """Run a command and turn failures into an exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        action()
    except SkyCastError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    except Exception:
        logger.exception("%s failed unexpectedly", description)
        return 1
    return 0


def _build_data(args: argparse.Namespace) -> int:
    """Run the data pipeline and report the outcome."""
    return _guarded(
        lambda: _print_summary(run_data_pipeline(load_settings(args.config_dir))),
        "Data build",
    )


def _update_data(args: argparse.Namespace) -> int:
    """Update one source now and report the outcome."""
    kind = SourceKind(args.source)
    return _guarded(
        lambda: _print_update(update_source(load_settings(args.config_dir), kind)),
        "Data update",
    )


OPTIONAL_EXTRAS: dict[str, tuple[str, str]] = {
    "prefect": ("Prefect", "orchestration"),
    "fastapi": ("FastAPI", "serving"),
    "uvicorn": ("uvicorn", "serving"),
    "streamlit": ("Streamlit", "app"),
}


def _load_optional_module(name: str) -> ModuleType:
    """Import a module that needs an optional extra, only when a command uses it."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as err:
        missing = (err.name or "").split(".")[0]
        if missing in OPTIONAL_EXTRAS:
            label, extra = OPTIONAL_EXTRAS[missing]
            raise ConfigError(f"{label} is not installed. Run: uv sync --extra {extra}") from err
        raise


def _start_schedules(config_dir: Path) -> None:
    """Serve the scheduled updates."""
    flows = _load_optional_module("skycast.ingestion.flows")
    flows.serve_schedules(load_settings(config_dir), config_dir)


def _schedule_data(args: argparse.Namespace) -> int:
    """Start the scheduled data updates."""
    return _guarded(lambda: _start_schedules(args.config_dir), "Data schedule")


def _run_refresh(timeout_seconds: float) -> None:
    """Run every update job now and report each outcome."""
    refresh = _load_optional_module("skycast.ingestion.refresh")
    with live_status(sys.stderr) as show_status:
        results = refresh.refresh_now(timeout_seconds, show_status)
    for result in results:
        print(f"{result.deployment}: {result.state} in {result.seconds:.0f} s")
    failed = [result.deployment for result in results if not result.completed]
    if failed:
        raise OrchestrationError(f"Not completed: {', '.join(failed)}")


def _refresh_data(args: argparse.Namespace) -> int:
    """Ask the running scheduler to update all sources now."""
    return _guarded(lambda: _run_refresh(args.timeout), "Data refresh")


def _print_training(target: str, run: TrainingRun) -> None:
    """Print how the model scored and whether it was registered."""
    result = run.result
    print(f"Target:          {target}")
    print(f"Rows:            {result.train_rows:,} train, {result.test_rows:,} test")
    print(f"Model MAE:       {result.model_mae:.2f} °C")
    print(f"Persistence MAE: {result.persistence_mae:.2f} °C")
    verdict = "beats" if result.beats_persistence else "does NOT beat"
    print(f"Result:          the model {verdict} persistence")
    print(f"Registered:      {run.version or 'no (it must beat persistence)'}")


def _train_model(args: argparse.Namespace) -> int:
    """Train the model and report its score."""

    def run() -> None:
        model_settings = load_model_settings(args.config_dir)
        run_result = train_from_store(load_settings(args.config_dir), model_settings)
        _print_training(model_settings.target, run_result)

    return _guarded(run, "Model training")


def _print_forecast(forecast: Forecast, key: str) -> None:
    """Print a forecast and where it was saved."""
    print(f"Target:   {forecast.target} for {forecast.target_date}")
    print(f"Forecast: {forecast.value:.1f} °C")
    print(f"Inputs:   features of {forecast.feature_date}, model {forecast.model_version}")
    print(f"Saved:    {key}")


def _predict(args: argparse.Namespace) -> int:
    """Predict with the latest model now and store the forecast."""

    def run() -> None:
        forecast, key = predict_and_save(load_settings(args.config_dir), datetime.now(UTC))
        _print_forecast(forecast, key)

    return _guarded(run, "Prediction")


def _print_report(report: MonitoringReport) -> None:
    """Print how recent forecasts scored."""
    window = f"{report.window_start} to {report.window_end}" if report.forecasts else "none"
    mae = f"{report.mae:.2f} °C" if report.mae is not None else "n/a"
    print(f"Target:    {report.target}")
    print(f"Forecasts: {report.forecasts} with observations ({window})")
    print(f"MAE:       {mae} (limit {report.max_mae:.2f} °C)")
    if not report.enough_data:
        print("Status:    not enough forecasts yet")
    else:
        print(f"Status:    {'ALERT, retraining is needed' if report.alert else 'ok'}")


def _monitor(args: argparse.Namespace) -> int:
    """Check recent forecasts against observed weather."""

    def run() -> None:
        folder = args.config_dir
        report = run_monitoring(
            load_settings(folder), load_model_settings(folder), load_monitoring_settings(folder)
        )
        _print_report(report)

    return _guarded(run, "Monitoring")


def _run_api(config_dir: Path, host: str, port: int) -> None:
    """Start the forecast API until stopped."""
    app_module = _load_optional_module("skycast.api.app")
    uvicorn = _load_optional_module("uvicorn")
    settings = load_settings(config_dir)
    app = app_module.create_app(settings, build_store(settings.storage))
    uvicorn.run(app, host=host, port=port)


def _serve(args: argparse.Namespace) -> int:
    """Serve real-time forecasts over HTTP."""
    return _guarded(lambda: _run_api(args.config_dir, args.host, args.port), "API")


def _streamlit_command(host: str, port: int) -> list[str]:
    """Build the command that runs the web page with Streamlit."""
    page = _load_optional_module("skycast.webapp").__file__
    page_path = Path(page or "").with_name("page.py")
    return [
        sys.executable, "-m", "streamlit", "run", str(page_path),
        "--server.address", host, "--server.port", str(port),
        "--server.headless", "true", "--browser.gatherUsageStats", "false",
    ]  # fmt: skip


def _run_app(config_dir: Path, host: str, port: int) -> None:
    """Start the web app until stopped."""
    _load_optional_module("streamlit")
    environment = os.environ | {"SKYCAST_CONFIG_DIR": str(config_dir.resolve())}
    completed = subprocess.run(_streamlit_command(host, port), env=environment, check=False)
    if completed.returncode != 0:
        raise ServiceError(f"The web app stopped with exit code {completed.returncode}")


def _app(args: argparse.Namespace) -> int:
    """Serve the web app."""
    return _guarded(lambda: _run_app(args.config_dir, args.host, args.port), "Web app")


def _run_migration(config_dir: Path) -> None:
    """Copy local data to object storage and report it."""
    from skycast.data.migration import run_migration

    summary = run_migration(load_settings(config_dir))
    print(f"Files verified: {summary.files:,}")
    print(f"Copied:         {summary.copied:,}")
    print(f"Already there:  {summary.already_present:,}")
    print(f"Bytes verified: {summary.bytes_verified:,}")


def _migrate_data(args: argparse.Namespace) -> int:
    """Copy local datasets into object storage."""
    return _guarded(lambda: _run_migration(args.config_dir), "Data migration")


def _add_command(
    actions: argparse._SubParsersAction,
    name: str,
    help_text: str,
    handler: Callable[[argparse.Namespace], int],
) -> argparse.ArgumentParser:
    """Add a command with the shared config option."""
    command = actions.add_parser(name, help=help_text)
    command.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    command.set_defaults(handler=handler)
    return command


def _build_parser() -> argparse.ArgumentParser:
    """Define the available commands."""
    parser = argparse.ArgumentParser(prog="skycast")
    parser.set_defaults(handler=_greet)
    groups = parser.add_subparsers(dest="group")
    data = groups.add_parser("data", help="work with datasets")
    actions = data.add_subparsers(dest="action", required=True)
    _add_command(actions, "build", "build silver and gold from bronze", _build_data)
    update = _add_command(actions, "update", "fetch one source and rebuild", _update_data)
    update.add_argument("--source", required=True, choices=[kind.value for kind in SourceKind])
    _add_command(actions, "schedule", "run scheduled updates until stopped", _schedule_data)
    refresh = _add_command(actions, "refresh", "run all update jobs now", _refresh_data)
    refresh.add_argument("--timeout", type=float, default=REFRESH_TIMEOUT_SECONDS)
    _add_command(actions, "migrate", "copy local data to object storage", _migrate_data)
    model = groups.add_parser("model", help="train models and make forecasts")
    model_actions = model.add_subparsers(dest="action", required=True)
    _add_command(model_actions, "train", "train, score, and register the model", _train_model)
    _add_command(model_actions, "predict", "forecast with the latest model now", _predict)
    _add_command(model_actions, "monitor", "check recent forecasts against the weather", _monitor)
    serve = _add_command(groups, "serve", "serve real-time forecasts over HTTP", _serve)
    serve.add_argument("--host", default=DEFAULT_HOST)
    serve.add_argument("--port", type=int, default=DEFAULT_API_PORT)
    app = _add_command(groups, "app", "serve the web app", _app)
    app.add_argument("--host", default=DEFAULT_HOST)
    app.add_argument("--port", type=int, default=DEFAULT_APP_PORT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command and return its exit code."""
    args = _build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
