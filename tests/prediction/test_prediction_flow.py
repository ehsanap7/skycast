"""Tests for the batch prediction flow."""

from collections.abc import Iterator
from datetime import UTC, date, datetime

import pytest
from prefect.testing.utilities import prefect_test_harness

from skycast.config import Settings
from skycast.prediction import flows
from skycast.prediction.forecast import Forecast


@pytest.fixture(scope="module", autouse=True)
def prefect_server() -> Iterator[None]:
    """Run flows against a temporary Prefect server."""
    with prefect_test_harness():
        yield


def test_flow_predicts_and_saves(monkeypatch: pytest.MonkeyPatch) -> None:
    """The flow runs the prediction job for the configured city."""
    forecast = Forecast(
        city="sample",
        target="temp_max_d1",
        feature_date=date(2026, 11, 28),
        target_date=date(2026, 11, 29),
        value=5.0,
        model_version="v1",
        predicted_at=datetime(2026, 11, 29, tzinfo=UTC),
        features={},
    )
    calls: list[Settings] = []

    def fake_predict(settings: Settings, _at: datetime) -> tuple[Forecast, str]:
        calls.append(settings)
        return forecast, "key"

    monkeypatch.setattr(flows, "predict_and_save", fake_predict)

    assert flows.predict_weather() == forecast
    assert len(calls) == 1
