"""Prefect flow for the daily batch prediction."""

from datetime import UTC, datetime
from pathlib import Path

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from skycast.config import DEFAULT_CONFIG_DIR, Settings, load_settings
from skycast.prediction.forecast import Forecast, predict_and_save
from skycast.prefect_logging import level_extra_loggers


@task(name="predict-and-save", cache_policy=NO_CACHE)
def predict_task(settings: Settings) -> Forecast:
    """Predict from the latest model and features, and store the forecast."""
    forecast, _key = predict_and_save(settings, datetime.now(UTC))
    return forecast


@flow(name="predict-weather")
def predict_weather(config_dir: str = str(DEFAULT_CONFIG_DIR)) -> Forecast:
    """Make and store today's forecast."""
    level_extra_loggers()
    return predict_task(load_settings(Path(config_dir)))
