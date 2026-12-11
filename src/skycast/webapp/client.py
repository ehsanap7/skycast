"""Read forecasts from the SkyCast API for the web app."""

import os
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import httpx

from skycast.errors import ConfigError, ServiceError
from skycast.model.training import parse_target

API_URL_ENV = "SKYCAST_API_URL"
DEFAULT_API_URL = "http://127.0.0.1:8000"
TIMEOUT_SECONDS = 10.0
VARIABLE_LABELS: dict[str, str] = {"temp_max": "High", "temp_min": "Low"}


@dataclass(frozen=True, slots=True)
class ForecastView:
    """A forecast as the web app shows it."""

    city: str
    target: str
    target_date: date
    value: float
    feature_date: date
    model_version: str
    predicted_at: datetime


def api_url() -> str:
    """Return the API address from the environment, without a trailing slash."""
    return os.environ.get(API_URL_ENV, DEFAULT_API_URL).rstrip("/")


def describe_target(target: str) -> str:
    """Turn a target like temp_max_d1 into words such as 'High, 1 day ahead'."""
    try:
        variable, days = parse_target(target)
    except ConfigError:
        return target
    label = VARIABLE_LABELS.get(variable, variable)
    return f"{label}, {days} day{'s' if days > 1 else ''} ahead"


def _error_text(response: httpx.Response) -> str:
    """Pick the API's own message for a failed request."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return str(detail or f"The API answered {response.status_code}")


def _parse(body: dict[str, Any]) -> ForecastView:
    """Build a view from the API's JSON body."""
    try:
        return ForecastView(
            city=body["city"],
            target=body["target"],
            target_date=date.fromisoformat(body["target_date"]),
            value=float(body["value"]),
            feature_date=date.fromisoformat(body["feature_date"]),
            model_version=body["model_version"],
            predicted_at=datetime.fromisoformat(body["predicted_at"]),
        )
    except (KeyError, TypeError, ValueError) as err:
        raise ServiceError(f"The API sent an unexpected forecast: {err}") from err


def fetch_forecast(base_url: str, city: str) -> ForecastView:
    """Ask the API for a city's forecast."""
    try:
        response = httpx.get(f"{base_url}/forecast/{city}", timeout=TIMEOUT_SECONDS)
    except httpx.HTTPError as err:
        raise ServiceError(f"Cannot reach the forecast API at {base_url}") from err
    if response.status_code != httpx.codes.OK:
        raise ServiceError(_error_text(response))
    return _parse(response.json())
