"""Tests for comparing forecasts with observed weather."""

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skycast.cli import main
from skycast.config import GoldSettings, MonitoringSettings, load_model_settings, load_settings
from skycast.data.storage import LocalStore
from skycast.errors import StorageError
from skycast.monitoring import performance
from skycast.monitoring.performance import compare, evaluate, load_forecasts, observed_values
from skycast.prediction.forecast import Forecast, save_forecast

SETTINGS = MonitoringSettings(window_days=3, max_mae=1.0, min_forecasts=2)
GOLD = GoldSettings(max_fill_hours=3, lag_days=(1,), rolling_days=(2,))
TARGET = "temp_max_d1"


def _silver(days: int) -> pd.DataFrame:
    """Build hourly UTC weather where day n has a high of 10n + 0.23."""
    times = pd.date_range("2026-11-01", periods=24 * days, freq="h", tz="UTC")
    day = np.arange(len(times)) // 24
    return pd.DataFrame(
        {
            "time": times,
            "temperature_2m": day * 10 + times.hour / 100,
            "relative_humidity_2m": 50.0,
            "dew_point_2m": 1.0,
            "precipitation": 0.0,
            "pressure_msl": 1010.0,
            "cloud_cover": 20.0,
            "wind_speed_10m": 3.0,
            "wind_direction_10m": 90.0,
        }
    )


def _pairs(errors: list[float]) -> pd.DataFrame:
    """Build forecast and observation pairs for consecutive days with given errors."""
    days = [date(2026, 11, 1) + timedelta(days=offset) for offset in range(len(errors))]
    return pd.DataFrame(
        {"target_date": days, "forecast": [10 + e for e in errors], "observed": 10.0}
    )


def _forecast(city: str, target_date: date, value: float) -> Forecast:
    """Build a stored-style forecast."""
    return Forecast(
        city=city,
        target=TARGET,
        feature_date=target_date - timedelta(days=1),
        target_date=target_date,
        value=value,
        model_version="v1",
        predicted_at=datetime(2026, 11, 1, tzinfo=UTC),
        features={},
    )


def test_observed_values_are_daily_highs() -> None:
    """Observed highs follow the same daily rules as the features."""
    utc_city = replace(load_settings().active_city, timezone="UTC")

    observed = observed_values(_silver(3), utc_city, GOLD, "temp_max")

    assert observed.to_dict() == {
        date(2026, 11, 1): pytest.approx(0.23),
        date(2026, 11, 2): pytest.approx(10.23),
        date(2026, 11, 3): pytest.approx(20.23),
    }


def test_only_forecasts_with_observations_are_compared() -> None:
    """A forecast for a day not yet observed is left out."""
    forecasts = pd.DataFrame(
        {"target_date": [date(2026, 11, 2), date(2026, 11, 9)], "forecast": [11.0, 5.0]}
    )
    observed = pd.Series({date(2026, 11, 2): 10.0}, name="observed")

    paired = compare(forecasts, observed)

    assert paired.to_dict("records") == [
        {"target_date": date(2026, 11, 2), "forecast": 11.0, "observed": 10.0}
    ]


def test_high_error_raises_an_alert() -> None:
    """MAE above the limit with enough forecasts is an alert."""
    report = evaluate(_pairs([2.0, -2.0]), "sample", TARGET, SETTINGS)

    assert report.mae == pytest.approx(2.0)
    assert report.enough_data
    assert report.alert


def test_low_error_is_ok() -> None:
    """MAE within the limit is not an alert."""
    report = evaluate(_pairs([0.5, -0.5]), "sample", TARGET, SETTINGS)

    assert not report.alert


def test_too_few_forecasts_never_alert() -> None:
    """One bad day is not enough evidence."""
    report = evaluate(_pairs([5.0]), "sample", TARGET, SETTINGS)

    assert not report.enough_data
    assert not report.alert


def test_only_the_latest_window_counts() -> None:
    """Old errors outside the window do not trigger an alert."""
    report = evaluate(_pairs([9.0, 9.0, 0.0, 0.0, 0.0]), "sample", TARGET, SETTINGS)

    assert report.forecasts == 3
    assert report.window_start == date(2026, 11, 3)
    assert report.window_end == date(2026, 11, 5)
    assert report.mae == 0.0
    assert not report.alert


def test_no_forecasts_gives_an_empty_report() -> None:
    """Before any forecast exists, the report is empty and calm."""
    report = evaluate(_pairs([]), "sample", TARGET, SETTINGS)

    assert report.mae is None
    assert report.window_start is None
    assert not report.alert


def test_stored_forecasts_are_loaded(tmp_path: Path) -> None:
    """Forecasts saved by the prediction job are read back."""
    store = LocalStore(tmp_path)
    save_forecast(store, _forecast("sample", date(2026, 11, 2), 11.0))
    save_forecast(store, _forecast("sample", date(2026, 11, 3), 12.0))

    forecasts = load_forecasts(store, "sample", TARGET)

    assert forecasts["forecast"].tolist() == [11.0, 12.0]


def test_broken_forecast_file_is_reported(tmp_path: Path) -> None:
    """A forecast file that is not valid JSON is a storage error."""
    store = LocalStore(tmp_path)
    store.write_bytes(f"predictions/city=sample/{TARGET}/2026-11-02.json", b"not json")

    with pytest.raises(StorageError, match="cannot be read"):
        load_forecasts(store, "sample", TARGET)


def test_monitor_command_saves_and_prints_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command scores stored forecasts, saves the report, and prints it."""
    settings = load_settings()
    city = settings.active_city
    store = LocalStore(tmp_path)
    for offset in range(7):
        target_day = date(2026, 11, 2) + timedelta(days=offset)
        save_forecast(store, _forecast(city.slug, target_day, 0.0))
    observed = pd.Series({date(2026, 11, 2) + timedelta(days=d): 10.0 for d in range(7)})
    monkeypatch.setattr(performance, "build_store", lambda _storage: store)
    monkeypatch.setattr(performance, "read_silver", lambda _store, _city: None)
    monkeypatch.setattr(performance, "observed_values", lambda *_args: observed.rename("observed"))

    exit_code = main(["model", "monitor"])

    output = capsys.readouterr().out
    report = json.loads(store.read_bytes(f"monitoring/city={city.slug}/{TARGET}/report.json"))
    assert exit_code == 0
    assert load_model_settings().target == TARGET
    assert report["mae"] == 10.0
    assert report["alert"] is True
    assert "ALERT" in output
