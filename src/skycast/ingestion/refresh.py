"""Run the scheduled update jobs on demand and follow their progress."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic, sleep
from uuid import UUID

import httpx
from prefect.client.orchestration import SyncPrefectClient, get_client
from prefect.client.schemas.filters import LogFilter, LogFilterFlowRunId
from prefect.client.schemas.objects import FlowRun, Log
from prefect.client.schemas.sorting import LogSort
from prefect.deployments import run_deployment
from prefect.exceptions import ObjectNotFound
from prefect.settings import get_current_settings

from skycast.errors import ConfigError, OrchestrationError
from skycast.ingestion.flows import (
    ARCHIVE_DEPLOYMENT,
    RECENT_DEPLOYMENT,
    update_archive,
    update_recent,
)

logger = logging.getLogger(__name__)

POLL_SECONDS = 1.0

type StatusCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class RefreshResult:
    """The final state of one update started on demand."""

    deployment: str
    state: str
    completed: bool
    seconds: float


@dataclass(slots=True)
class _Progress:
    """What has already been reported for one run."""

    started: float = field(default_factory=monotonic)
    logs_seen: int = 0
    state: str | None = None
    task_names: dict[UUID, str] = field(default_factory=dict)

    def elapsed(self) -> float:
        """Seconds since the run was started."""
        return monotonic() - self.started


def refresh_deployment_names() -> tuple[str, ...]:
    """Name the deployments to run on demand, archive first."""
    return (
        f"{update_archive.name}/{ARCHIVE_DEPLOYMENT}",
        f"{update_recent.name}/{RECENT_DEPLOYMENT}",
    )


def _require_api_url() -> None:
    """Make sure commands talk to the running Prefect server."""
    if get_current_settings().api.url is None:
        raise ConfigError("PREFECT_API_URL is not set. Add it to .env (see .env.example)")


def _start(name: str) -> FlowRun:
    """Ask the scheduler to run a deployment now, without waiting."""
    try:
        return run_deployment(name=name, timeout=0, as_subflow=False)
    except ObjectNotFound as err:
        message = f"Deployment {name!r} not found. Is the scheduler running?"
        raise OrchestrationError(message) from err
    except httpx.HTTPError as err:
        raise OrchestrationError(f"Cannot reach the Prefect server: {err}") from err


def _run_url(run_id: UUID) -> str:
    """Link to a flow run in the Prefect UI."""
    return f"{get_current_settings().ui_url}/runs/flow-run/{run_id}"


def _state_name(run: FlowRun) -> str:
    """Name a run's current state."""
    return run.state.name if run.state else "Unknown"


def _task_label(client: SyncPrefectClient, log: Log, progress: _Progress) -> str:
    """Name the task that wrote a log line, or the flow itself."""
    if log.task_run_id is None:
        return "flow"
    if log.task_run_id not in progress.task_names:
        progress.task_names[log.task_run_id] = client.read_task_run(log.task_run_id).name
    return progress.task_names[log.task_run_id]


def _report_logs(client: SyncPrefectClient, run_id: UUID, progress: _Progress) -> None:
    """Show log lines the run wrote since the last check."""
    log_filter = LogFilter(flow_run_id=LogFilterFlowRunId(any_=[run_id]))
    logs = client.read_logs(
        log_filter=log_filter, offset=progress.logs_seen, sort=LogSort.TIMESTAMP_ASC
    )
    for log in logs:
        logger.info("  | %s: %s", _task_label(client, log, progress), log.message)
    progress.logs_seen += len(logs)


def _report_state(run: FlowRun, progress: _Progress) -> None:
    """Log a run's state when it changes."""
    state = _state_name(run)
    if state != progress.state:
        logger.info("%s is %s (%.0f s)", run.name, state, progress.elapsed())
        progress.state = state


def _hint(state: str) -> str:
    """Explain a wait that is not obvious from the state name."""
    return ", waiting for the scheduler to pick it up" if state == "Scheduled" else ""


def _status_text(run: FlowRun, progress: _Progress) -> str:
    """Describe what a run is doing right now, with the time so far."""
    state = _state_name(run)
    return f"{run.name}: {state.lower()}{_hint(state)} ... {progress.elapsed():.0f} s"


def _no_status(_text: str) -> None:
    """Ignore status updates."""


def _is_done(run: FlowRun, progress: _Progress, timeout_seconds: float) -> bool:
    """Tell whether to stop waiting for a run."""
    finished = run.state is not None and run.state.is_final()
    return finished or progress.elapsed() >= timeout_seconds


def _follow(
    client: SyncPrefectClient, run_id: UUID, timeout_seconds: float, show_status: StatusCallback
) -> FlowRun:
    """Poll a run until it finishes or the wait runs out, reporting progress."""
    progress = _Progress()
    while True:
        run = client.read_flow_run(run_id)
        _report_logs(client, run_id, progress)
        _report_state(run, progress)
        if _is_done(run, progress, timeout_seconds):
            return run
        show_status(_status_text(run, progress))
        sleep(POLL_SECONDS)


def _run_now(
    client: SyncPrefectClient, name: str, timeout_seconds: float, show_status: StatusCallback
) -> RefreshResult:
    """Start one deployment now and follow it to the end."""
    started = monotonic()
    run = _start(name)
    logger.info("Started %s as %s: %s", name, run.name, _run_url(run.id))
    try:
        run = _follow(client, run.id, timeout_seconds, show_status)
    except httpx.HTTPError as err:
        raise OrchestrationError(f"Lost contact with the Prefect server: {err}") from err
    completed = run.state is not None and run.state.is_completed()
    return RefreshResult(name, _state_name(run), completed, monotonic() - started)


def refresh_now(
    timeout_seconds: float, show_status: StatusCallback = _no_status
) -> list[RefreshResult]:
    """Ask the scheduler to run every update job now, reporting progress while it waits."""
    _require_api_url()
    with get_client(sync_client=True) as client:
        return [
            _run_now(client, name, timeout_seconds, show_status)
            for name in refresh_deployment_names()
        ]
