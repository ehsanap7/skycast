"""Tests for the monitoring flow and its retraining loop."""

from collections.abc import Iterator
from typing import Any

import pytest
from prefect.testing.utilities import prefect_test_harness

from skycast.monitoring import flows
from skycast.monitoring.performance import MonitoringReport


@pytest.fixture(scope="module", autouse=True)
def prefect_server() -> Iterator[None]:
    """Run flows against a temporary Prefect server."""
    with prefect_test_harness():
        yield


def _report(alert: bool) -> MonitoringReport:
    """Build a report with or without an alert."""
    return MonitoringReport(
        city="sample",
        target="temp_max_d1",
        forecasts=7,
        window_start=None,
        window_end=None,
        mae=5.0 if alert else 1.0,
        max_mae=4.0,
        enough_data=True,
        alert=alert,
    )


def _watch_training(monkeypatch: pytest.MonkeyPatch, alert: bool) -> list[Any]:
    """Fake monitoring and record retraining calls."""
    trained: list[Any] = []
    monkeypatch.setattr(flows, "run_monitoring", lambda *_args: _report(alert))

    def fake_train(*args: Any) -> Any:
        trained.append(args)
        return type("Run", (), {"version": "v2"})()

    monkeypatch.setattr(flows, "train_from_store", fake_train)
    return trained


def test_alert_triggers_retraining(monkeypatch: pytest.MonkeyPatch) -> None:
    """An alert closes the loop by training again."""
    trained = _watch_training(monkeypatch, alert=True)

    report = flows.monitor_weather()

    assert report.alert
    assert len(trained) == 1


def test_no_alert_means_no_retraining(monkeypatch: pytest.MonkeyPatch) -> None:
    """Good accuracy leaves the model as it is."""
    trained = _watch_training(monkeypatch, alert=False)

    flows.monitor_weather()

    assert trained == []
