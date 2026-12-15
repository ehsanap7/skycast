"""Tests for the Streamlit page, run without a browser."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from skycast import cli
from skycast.config import load_settings
from skycast.errors import ServiceError
from skycast.webapp import client

PAGE = Path(client.__file__).with_name("page.py")


def _view(target_date: date) -> client.ForecastView:
    """Build a forecast view for a target day."""
    return client.ForecastView(
        city="sample",
        target="temp_max_d1",
        target_date=target_date,
        value=5.25,
        feature_date=date(2026, 11, 28),
        model_version="v1",
        predicted_at=datetime(2026, 11, 29, 8, 30, tzinfo=UTC),
    )


def test_page_shows_the_forecast(monkeypatch: pytest.MonkeyPatch) -> None:
    """The chosen city's forecast appears as a metric with its lineage."""
    asked: list[str] = []

    def fake_fetch(_base_url: str, city: str) -> client.ForecastView:
        asked.append(city)
        return _view(date(2999, 1, 1))

    monkeypatch.setattr(client, "fetch_forecast", fake_fetch)

    page = AppTest.from_file(str(PAGE)).run()

    assert not page.exception
    assert asked == [load_settings().cities[0].slug]
    assert page.metric[0].value == "5.2 °C"
    assert "model v1" in page.caption[0].value
    assert not page.info


def test_page_flags_a_stale_forecast(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forecast for a past day says the data is behind."""
    monkeypatch.setattr(client, "fetch_forecast", lambda _url, _city: _view(date(2000, 1, 1)))

    page = AppTest.from_file(str(PAGE)).run()

    assert "not up to date" in page.info[0].value


def test_page_explains_api_problems(monkeypatch: pytest.MonkeyPatch) -> None:
    """API failures show a message instead of crashing."""

    def fail(_url: str, _city: str) -> client.ForecastView:
        raise ServiceError("Forecast is not available yet")

    monkeypatch.setattr(client, "fetch_forecast", fail)

    page = AppTest.from_file(str(PAGE)).run()

    assert not page.exception
    assert page.warning[0].value == "Forecast is not available yet"


def test_app_command_runs_streamlit_on_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """The app command starts Streamlit with the page, address, and config folder."""
    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command: list[str], env: dict[str, str], check: bool) -> object:
        calls.append((command, env))
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(cli.subprocess, "run", fake_run)

    exit_code = cli.main(["app", "--port", "9100"])

    command, env = calls[0]
    assert exit_code == 0
    assert command[command.index("run") + 1] == str(PAGE)
    assert command[command.index("--server.port") + 1] == "9100"
    assert Path(env["SKYCAST_CONFIG_DIR"]).is_dir()
