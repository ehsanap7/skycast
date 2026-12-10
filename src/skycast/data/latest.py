"""Features for the newest complete day, used for live prediction."""

import logging
from collections.abc import Sequence

import pandas as pd

from skycast.config import City, GoldSettings
from skycast.data.contracts import CITY_COLUMN, DATE_COLUMN, GOLD_LATEST_FILE
from skycast.data.daily import build_daily
from skycast.data.features import build_features
from skycast.data.parquet import read_parquet_bytes, to_parquet_bytes
from skycast.data.storage import DatasetStore, Layer, dataset_key
from skycast.errors import ContractError, DataSourceError

logger = logging.getLogger(__name__)


def build_latest(silver: pd.DataFrame, city: City, settings: GoldSettings) -> pd.DataFrame:
    """Return one row with the features of the newest day that has all of them."""
    daily = build_daily(silver, city.timezone, settings.max_fill_hours)
    features = build_features(daily, settings.lag_days, settings.rolling_days).dropna()
    if features.empty:
        raise DataSourceError(f"No complete feature day for city: {city.slug}")
    latest = features.tail(1).reset_index()
    latest.insert(0, CITY_COLUMN, city.slug)
    return latest


def latest_key(city_slug: str) -> str:
    """Return the storage key of a city's latest features."""
    return dataset_key(Layer.GOLD, city_slug, GOLD_LATEST_FILE)


def write_latest(store: DatasetStore, city: City, latest: pd.DataFrame) -> None:
    """Store the latest features, replacing the previous day."""
    store.write_bytes(latest_key(city.slug), to_parquet_bytes(latest))
    logger.info("Wrote latest features for %s", latest[DATE_COLUMN].iloc[0].date())


def read_latest(
    store: DatasetStore, city_slug: str, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Load the latest features and make sure the model's columns are there."""
    key = latest_key(city_slug)
    frame = read_parquet_bytes(store.read_bytes(key), key)
    missing = sorted(set(feature_columns) - set(frame.columns))
    if missing:
        raise ContractError(f"{key} is missing features: {missing}")
    if len(frame) != 1:
        raise ContractError(f"{key} must hold one row, found {len(frame)}")
    return frame
