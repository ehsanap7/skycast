"""Real-time forecasts over HTTP."""

import logging
from datetime import UTC, date, datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from skycast.config import City, Settings
from skycast.data.storage import DatasetStore
from skycast.errors import ContractError, StorageError
from skycast.prediction.forecast import Forecast, predict_latest

logger = logging.getLogger(__name__)


class ForecastResponse(BaseModel):
    """A forecast and what produced it."""

    city: str
    target: str
    target_date: date
    value: float
    feature_date: date
    model_version: str
    predicted_at: datetime


def _to_response(forecast: Forecast) -> ForecastResponse:
    """Drop the input values and keep what a client needs."""
    return ForecastResponse(
        city=forecast.city,
        target=forecast.target,
        target_date=forecast.target_date,
        value=forecast.value,
        feature_date=forecast.feature_date,
        model_version=forecast.model_version,
        predicted_at=forecast.predicted_at,
    )


def _find_city(settings: Settings, slug: str) -> City:
    """Return a configured city or answer 404."""
    for city in settings.cities:
        if city.slug == slug:
            return city
    raise HTTPException(status_code=404, detail=f"Unknown city: {slug}")


def _predict(store: DatasetStore, city: City) -> Forecast:
    """Predict now, answering 503 when the model or features are not available."""
    try:
        return predict_latest(store, city.slug, datetime.now(UTC))
    except (StorageError, ContractError) as err:
        logger.warning("Forecast for %s is not available: %s", city.slug, err)
        raise HTTPException(status_code=503, detail="Forecast is not available yet") from err


def create_app(settings: Settings, store: DatasetStore) -> FastAPI:
    """Build the API around the given settings and dataset store."""
    app = FastAPI(title="SkyCast", summary="Weather forecasts from the latest registered model")

    @app.get("/health")
    def health() -> dict[str, str]:
        """Tell that the API is running."""
        return {"status": "ok"}

    @app.get("/forecast/{city}")
    def forecast(city: str) -> ForecastResponse:
        """Forecast the model's target for a configured city."""
        return _to_response(_predict(store, _find_city(settings, city)))

    return app
