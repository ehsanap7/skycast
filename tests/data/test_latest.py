"""Tests for the latest-day features used by prediction."""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from skycast.config import City, GoldSettings
from skycast.data.gold import build_gold
from skycast.data.latest import build_latest, latest_key, read_latest, write_latest
from skycast.data.parquet import to_parquet_bytes
from skycast.data.storage import LocalStore
from skycast.errors import ContractError, DataSourceError

CITY = City(
    slug="sample",
    name="Sample",
    latitude=1.0,
    longitude=2.0,
    timezone="UTC",
    source_file="sample.csv",
    archive_source="archive-source",
    recent_source="recent-source",
    archive_cutoff=datetime(2024, 1, 10, 23, tzinfo=UTC),
)
SETTINGS = GoldSettings(max_fill_hours=3, lag_days=(1, 2), rolling_days=(2, 3))
SilverFactory = Callable[..., pd.DataFrame]


@pytest.fixture
def silver(make_silver: SilverFactory) -> pd.DataFrame:
    """Build ten full days and a partial eleventh day."""
    return make_silver("2024-01-01 00:00", 250)


def test_latest_is_the_newest_complete_day(silver: pd.DataFrame) -> None:
    """A partly fetched current day is skipped."""
    latest = build_latest(silver, CITY, SETTINGS)

    assert len(latest) == 1
    assert latest["date"].iloc[0] == pd.Timestamp("2024-01-10")
    assert latest["city"].iloc[0] == "sample"


def test_latest_uses_recent_rows(silver: pd.DataFrame) -> None:
    """Forecast-source hours count for prediction, unlike training gold."""
    recent = silver["time"].ge(pd.Timestamp("2024-01-08 00:00", tz="UTC"))
    silver.loc[recent, "source"] = "recent-source"

    assert build_latest(silver, CITY, SETTINGS)["date"].iloc[0] == pd.Timestamp("2024-01-10")


def test_latest_has_the_training_feature_columns(silver: pd.DataFrame) -> None:
    """Prediction gets the same features the model was trained on."""
    gold = build_gold(silver, CITY, SETTINGS, horizon_days=2)
    latest = build_latest(silver, CITY, SETTINGS)

    assert list(latest.columns) == ["city", "date", *gold.feature_columns]
    assert not latest.isna().any().any()


def test_too_little_history_raises(make_silver: SilverFactory) -> None:
    """Features need enough past days."""
    with pytest.raises(DataSourceError, match="No complete feature day"):
        build_latest(make_silver("2024-01-01 00:00", 48), CITY, SETTINGS)


def test_write_and_read_round_trip(tmp_path: Path, silver: pd.DataFrame) -> None:
    """Stored latest features read back unchanged."""
    store = LocalStore(tmp_path)
    latest = build_latest(silver, CITY, SETTINGS)
    write_latest(store, CITY, latest)

    loaded = read_latest(store, CITY.slug, ["temp_max"])

    pd.testing.assert_frame_equal(loaded, latest)


def test_missing_feature_is_rejected(tmp_path: Path, silver: pd.DataFrame) -> None:
    """The model's features must all be present."""
    store = LocalStore(tmp_path)
    write_latest(store, CITY, build_latest(silver, CITY, SETTINGS))

    with pytest.raises(ContractError, match="missing features"):
        read_latest(store, CITY.slug, ["temp_max", "not_a_feature"])


def test_more_than_one_row_is_rejected(tmp_path: Path, silver: pd.DataFrame) -> None:
    """The latest file holds exactly one day."""
    store = LocalStore(tmp_path)
    two_rows = pd.concat([build_latest(silver, CITY, SETTINGS)] * 2)
    store.write_bytes(latest_key(CITY.slug), to_parquet_bytes(two_rows))

    with pytest.raises(ContractError, match="one row"):
        read_latest(store, CITY.slug, ["temp_max"])
