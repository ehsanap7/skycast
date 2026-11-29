"""Tests for running the update jobs on demand."""

import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Self
from uuid import UUID, uuid4

import httpx
import pytest
from prefect.exceptions import ObjectNotFound
from prefect.states import Completed, Failed, Pending, Running, Scheduled, State

from skycast.cli import main
from skycast.ingestion import refresh

ARCHIVE = "update-archive-weather/archive"
RECENT = "update-recent-weather/recent"


class FakeClient:
    """Plays back run states and log lines for each started run."""

    def __init__(
        self, states: dict[str, list[State]], logs: list[tuple[UUID | None, str]] | None = None
    ) -> None:
        """Keep the states each deployment goes through."""
        self.states = states
        self.logs = logs or []
        self.task_lookups = 0
        self.names: dict[UUID, str] = {}
        self.started: list[dict[str, Any]] = []

    def __enter__(self) -> Self:
        """Open the fake connection."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the fake connection."""

    def start(self, **kwargs: Any) -> SimpleNamespace:
        """Stand in for run_deployment."""
        self.started.append(kwargs)
        run_id = uuid4()
        self.names[run_id] = kwargs["name"]
        return SimpleNamespace(id=run_id, name=f"run-{len(self.started)}", state=Scheduled())

    def read_flow_run(self, run_id: UUID) -> SimpleNamespace:
        """Return the next state for a run, then stay on the last one."""
        states = self.states[self.names[run_id]]
        state = states.pop(0) if len(states) > 1 else states[0]
        return SimpleNamespace(id=run_id, name="run", state=state)

    def read_logs(self, offset: int, **_kwargs: Any) -> list[SimpleNamespace]:
        """Return log lines after an offset."""
        return [
            SimpleNamespace(task_run_id=task_id, message=message)
            for task_id, message in self.logs[offset:]
        ]

    def read_task_run(self, task_run_id: UUID) -> SimpleNamespace:
        """Name a task run."""
        self.task_lookups += 1
        return SimpleNamespace(id=task_run_id, name="fetch-weather-1")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip real sleeps and point at a fake server."""
    monkeypatch.setattr(refresh, "sleep", lambda _seconds: None)
    monkeypatch.setattr(refresh, "_require_api_url", lambda: None)
    monkeypatch.setattr(refresh, "_run_url", lambda run_id: f"ui/{run_id}")


def _use(monkeypatch: pytest.MonkeyPatch, client: FakeClient) -> FakeClient:
    """Install a fake client and run starter."""
    monkeypatch.setattr(refresh, "get_client", lambda **_kwargs: client)
    monkeypatch.setattr(refresh, "run_deployment", client.start)
    return client


def _raise(error: Exception) -> Callable[..., Any]:
    """Build a stand-in that always raises an error."""

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise error

    return fail


def test_refresh_runs_archive_then_recent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both jobs start now, archive first, without blocking on the start call."""
    client = _use(monkeypatch, FakeClient({ARCHIVE: [Completed()], RECENT: [Completed()]}))

    exit_code = main(["data", "refresh"])

    assert exit_code == 0
    assert [call["name"] for call in client.started] == [ARCHIVE, RECENT]
    assert all(call["timeout"] == 0 and call["as_subflow"] is False for call in client.started)
    assert all("parameters" not in call for call in client.started)
    assert f"{RECENT}: Completed in" in capsys.readouterr().out


def test_progress_shows_states_and_run_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each state change and each run log line is reported once, labelled by task."""
    states = [Scheduled(), Pending(), Running(), Running(), Completed()]
    task = uuid4()
    logs = [(None, "Beginning flow run"), (task, "Recorded 4 hours"), (task, "Finished")]
    client = _use(monkeypatch, FakeClient({ARCHIVE: states, RECENT: [Completed()]}, logs))

    with caplog.at_level(logging.INFO, logger=refresh.__name__):
        main(["data", "refresh"])

    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith("Started " + ARCHIVE) for message in messages)
    assert [m for m in messages if " is " in m][:4] == [
        "run is Scheduled (0 s)",
        "run is Pending (0 s)",
        "run is Running (0 s)",
        "run is Completed (0 s)",
    ]
    assert messages.count("  | flow: Beginning flow run") == 2
    assert messages.count("  | fetch-weather-1: Recorded 4 hours") == 2
    assert client.task_lookups == 2


def test_heartbeat_while_state_does_not_change(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A long wait in one state still prints a sign of life."""
    monkeypatch.setattr(refresh, "HEARTBEAT_SECONDS", 0.0)
    states = [Running(), Running(), Completed()]
    _use(monkeypatch, FakeClient({ARCHIVE: states, RECENT: [Completed()]}))

    with caplog.at_level(logging.INFO, logger=refresh.__name__):
        main(["data", "refresh"])

    assert any(record.getMessage().startswith("Still running") for record in caplog.records)


def test_failed_run_gives_error_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job that fails is reported and the command exits with 1."""
    _use(monkeypatch, FakeClient({ARCHIVE: [Failed()], RECENT: [Completed()]}))

    exit_code = main(["data", "refresh"])

    assert exit_code == 1
    assert f"Not completed: {ARCHIVE}" in capsys.readouterr().err


def test_wait_stops_at_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job still running when the wait ends counts as not completed."""
    _use(monkeypatch, FakeClient({ARCHIVE: [Completed()], RECENT: [Running()]}))

    assert main(["data", "refresh", "--timeout", "0"]) == 1


def test_missing_deployment_hints_at_scheduler(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown deployment points to the scheduler."""
    _use(monkeypatch, FakeClient({}))
    monkeypatch.setattr(refresh, "run_deployment", _raise(ObjectNotFound(http_exc=Exception())))

    assert main(["data", "refresh"]) == 1
    assert "Is the scheduler running?" in capsys.readouterr().err


def test_unreachable_server_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that cannot be reached gives a clear error."""
    _use(monkeypatch, FakeClient({}))
    monkeypatch.setattr(refresh, "run_deployment", _raise(httpx.ConnectError("refused")))

    assert main(["data", "refresh"]) == 1
    assert "Cannot reach the Prefect server" in capsys.readouterr().err


def test_lost_server_while_waiting_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that goes away during the wait gives a clear error."""
    client = _use(monkeypatch, FakeClient({ARCHIVE: [Running()]}))
    monkeypatch.setattr(client, "read_flow_run", _raise(httpx.ConnectError("gone")))

    assert main(["data", "refresh"]) == 1
    assert "Lost contact with the Prefect server" in capsys.readouterr().err


def test_missing_api_url_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without a server address nothing runs."""
    monkeypatch.undo()
    no_url = SimpleNamespace(api=SimpleNamespace(url=None))
    monkeypatch.setattr(refresh, "get_current_settings", lambda: no_url)
    monkeypatch.setattr(refresh, "run_deployment", _raise(AssertionError("must not start")))

    assert main(["data", "refresh"]) == 1
    assert "PREFECT_API_URL is not set" in capsys.readouterr().err
