"""Tests for predicting from the latest model and features."""

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from skycast.cli import main
from skycast.config import load_settings
from skycast.data.storage import LocalStore
from skycast.errors import ContractError, StorageError
from skycast.prediction import forecast as forecast_module
from skycast.prediction.forecast import predict_and_save, predict_latest

CITY = "sample"
RegisterModel = Callable[..., None]
WriteLatest = Callable[..., None]
PREDICTED_AT = datetime(2026, 11, 29, 8, 30, tzinfo=UTC)


@pytest.fixture
def store(
    tmp_path: Path, register_sample_model: RegisterModel, write_sample_latest: WriteLatest
) -> LocalStore:
    """Provide a store with a registered model and latest features."""
    local = LocalStore(tmp_path)
    register_sample_model(local, CITY)
    write_sample_latest(local, CITY, b=2.0, a=1.0)
    return local


def test_forecast_uses_the_model_features(store: LocalStore) -> None:
    """The model gets its own columns in its own order, and nothing else."""
    forecast = predict_latest(store, CITY, PREDICTED_AT)

    assert forecast.value == pytest.approx(5.0)
    assert forecast.features == {"a": 1.0, "b": 2.0}


def test_forecast_records_its_lineage(store: LocalStore) -> None:
    """A forecast names its model, input day, and target day."""
    forecast = predict_latest(store, CITY, PREDICTED_AT)

    assert forecast.model_version == "v1"
    assert forecast.feature_date == date(2026, 11, 28)
    assert forecast.target_date == date(2026, 11, 29)


def test_forecast_is_saved_per_target_day(store: LocalStore) -> None:
    """The stored record is readable JSON under the target day."""
    forecast = predict_latest(store, CITY, PREDICTED_AT)

    key = forecast_module.save_forecast(store, forecast)

    assert key == "predictions/city=sample/temp_max_d1/2026-11-29.json"
    record = json.loads(store.read_bytes(key))
    assert record["predicted_at"] == "2026-11-29T08:30:00+00:00"
    assert record["value"] == pytest.approx(5.0)


def test_missing_model_feature_is_rejected(
    tmp_path: Path, register_sample_model: RegisterModel, write_sample_latest: WriteLatest
) -> None:
    """Latest features must hold every column the model needs."""
    local = LocalStore(tmp_path)
    register_sample_model(local, CITY)
    write_sample_latest(local, CITY, a=1.0)

    with pytest.raises(ContractError, match="missing features"):
        predict_latest(local, CITY, PREDICTED_AT)


def test_no_registered_model_is_a_storage_error(tmp_path: Path) -> None:
    """Prediction needs a registered model."""
    with pytest.raises(StorageError):
        predict_latest(LocalStore(tmp_path), CITY, PREDICTED_AT)


def test_predict_and_save_uses_the_active_city(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    register_sample_model: RegisterModel,
    write_sample_latest: WriteLatest,
) -> None:
    """The job predicts for the configured city and stores the result."""
    settings = load_settings()
    local = LocalStore(tmp_path)
    register_sample_model(local, settings.active_city.slug)
    write_sample_latest(local, settings.active_city.slug, a=1.0, b=2.0)
    monkeypatch.setattr(forecast_module, "build_store", lambda _storage: local)

    forecast, key = predict_and_save(settings, PREDICTED_AT)

    assert forecast.city == settings.active_city.slug
    assert local.exists(key)


def test_predict_command_prints_the_forecast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    register_sample_model: RegisterModel,
    write_sample_latest: WriteLatest,
) -> None:
    """The command shows the forecast, its inputs, and where it went."""
    city = load_settings().active_city.slug
    local = LocalStore(tmp_path)
    register_sample_model(local, city)
    write_sample_latest(local, city, a=1.0, b=2.0)
    monkeypatch.setattr(forecast_module, "build_store", lambda _storage: local)

    exit_code = main(["model", "predict"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Forecast: 5.0 °C" in output
    assert "model v1" in output
