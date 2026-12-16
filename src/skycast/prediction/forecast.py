"""Predict from the latest model and features, and store the forecast."""

import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from skycast.config import Settings
from skycast.data.contracts import DATE_COLUMN
from skycast.data.latest import read_latest
from skycast.data.storage import DatasetStore, build_store
from skycast.model.registry import RegisteredModel, load_latest
from skycast.model.training import parse_target

logger = logging.getLogger(__name__)

PREDICTIONS_FOLDER = "predictions"


@dataclass(frozen=True, slots=True)
class Forecast:
    """One prediction and everything needed to trace it."""

    city: str
    target: str
    feature_date: date
    target_date: date
    value: float
    model_version: str
    predicted_at: datetime
    features: dict[str, float]

    def to_record(self) -> dict[str, Any]:
        """Turn the forecast into JSON-ready values."""
        record = asdict(self)
        for name in ("feature_date", "target_date", "predicted_at"):
            record[name] = record[name].isoformat()
        return record


def make_forecast(
    registered: RegisteredModel, latest: pd.DataFrame, city_slug: str, predicted_at: datetime
) -> Forecast:
    """Predict the model's target from one row of latest features."""
    card = registered.card
    features = latest[list(card["feature_columns"])]
    _, days_ahead = parse_target(card["target"])
    feature_date = latest[DATE_COLUMN].iloc[0].date()
    return Forecast(
        city=city_slug,
        target=card["target"],
        feature_date=feature_date,
        target_date=feature_date + timedelta(days=days_ahead),
        value=float(registered.model.predict(features)[0]),
        model_version=card["version"],
        predicted_at=predicted_at,
        features={name: float(value) for name, value in features.iloc[0].items()},
    )


def predict_latest(store: DatasetStore, city_slug: str, predicted_at: datetime) -> Forecast:
    """Load the latest model and features, then predict."""
    registered = load_latest(store, city_slug)
    latest = read_latest(store, city_slug, registered.card["feature_columns"])
    return make_forecast(registered, latest, city_slug, predicted_at)


def forecasts_prefix(city_slug: str, target: str) -> str:
    """Return the folder that holds a city's forecasts for one target."""
    return f"{PREDICTIONS_FOLDER}/city={city_slug}/{target}"


def forecast_key(forecast: Forecast) -> str:
    """Return where a forecast is stored: one file per city, target, and target day."""
    folder = forecasts_prefix(forecast.city, forecast.target)
    return f"{folder}/{forecast.target_date.isoformat()}.json"


def save_forecast(store: DatasetStore, forecast: Forecast) -> str:
    """Store a forecast, replacing an earlier one for the same day."""
    key = forecast_key(forecast)
    store.write_bytes(key, (json.dumps(forecast.to_record(), indent=2) + "\n").encode())
    logger.info("Saved forecast %s: %.1f", key, forecast.value)
    return key


def predict_and_save(settings: Settings, predicted_at: datetime) -> tuple[Forecast, str]:
    """Predict for the active city and store the forecast."""
    store = build_store(settings.storage)
    forecast = predict_latest(store, settings.active_city.slug, predicted_at)
    return forecast, save_forecast(store, forecast)
