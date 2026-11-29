"""Tests for running the update jobs on demand."""

from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from prefect.exceptions import ObjectNotFound
from prefect.states import Completed, Failed, Running, State
from prefect.testing.utilities import prefect_test_harness

from skycast.cli import main
from skycast.ingestion import flows

ARCHIVE = "update-archive-weather/archive"
RECENT = "update-recent-weather/recent"


@pytest.fixture(scope="module", autouse=True)
def prefect_server() -> Iterator[None]:
    """Run against a temporary Prefect server."""
    with prefect_test_harness():
        yield


def _fake_runs(monkeypatch: pytest.MonkeyPatch, states: dict[str, State]) -> list[dict[str, Any]]:
    """Replace deployment runs with fixed final states."""
    calls: list[dict[str, Any]] = []

    def run(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(state=states[kwargs["name"]])

    monkeypatch.setattr(flows, "run_deployment", run)
    return calls


def _raise(error: Exception) -> Callable[..., Any]:
    """Build a stand-in that always raises an error."""

    def fail(**_kwargs: Any) -> Any:
        raise error

    return fail


def test_refresh_runs_archive_then_recent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both jobs run now, archive first, and their states are printed."""
    calls = _fake_runs(monkeypatch, {ARCHIVE: Completed(), RECENT: Completed()})

    exit_code = main(["data", "refresh", "--timeout", "60"])

    assert exit_code == 0
    assert [call["name"] for call in calls] == [ARCHIVE, RECENT]
    assert all(call["timeout"] == 60 and call["as_subflow"] is False for call in calls)
    assert f"{RECENT}: Completed" in capsys.readouterr().out


def test_refresh_does_not_pass_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs use the scheduler's own deployment parameters."""
    calls = _fake_runs(monkeypatch, {ARCHIVE: Completed(), RECENT: Completed()})

    main(["data", "refresh"])

    assert all("parameters" not in call for call in calls)


def test_failed_run_gives_error_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job that fails is reported and the command exits with 1."""
    _fake_runs(monkeypatch, {ARCHIVE: Failed(), RECENT: Completed()})

    exit_code = main(["data", "refresh"])

    assert exit_code == 1
    assert f"Not completed: {ARCHIVE}" in capsys.readouterr().err


def test_run_still_going_after_timeout_is_not_completed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job still running when the wait ends counts as not completed."""
    _fake_runs(monkeypatch, {ARCHIVE: Completed(), RECENT: Running()})

    assert main(["data", "refresh"]) == 1


def test_missing_deployment_hints_at_scheduler(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown deployment points to the scheduler."""
    monkeypatch.setattr(flows, "run_deployment", _raise(ObjectNotFound(http_exc=Exception())))

    assert main(["data", "refresh"]) == 1
    assert "Is the scheduler running?" in capsys.readouterr().err


def test_unreachable_server_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A server that cannot be reached gives a clear error."""
    monkeypatch.setattr(flows, "run_deployment", _raise(httpx.ConnectError("refused")))

    assert main(["data", "refresh"]) == 1
    assert "Cannot reach the Prefect server" in capsys.readouterr().err


def test_missing_api_url_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without a server address nothing runs."""
    calls = _fake_runs(monkeypatch, {})
    no_url = SimpleNamespace(api=SimpleNamespace(url=None))
    monkeypatch.setattr(flows, "get_current_settings", lambda: no_url)

    assert main(["data", "refresh"]) == 1
    assert "PREFECT_API_URL is not set" in capsys.readouterr().err
    assert calls == []
