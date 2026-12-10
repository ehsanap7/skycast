"""Fixtures shared by the prediction and API tests."""

from collections.abc import Callable

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from skycast.data.latest import latest_key
from skycast.data.parquet import to_parquet_bytes
from skycast.data.storage import DatasetStore
from skycast.model.registry import register_model
from skycast.model.training import TrainingResult

RegisterModel = Callable[[DatasetStore, str], None]
WriteLatest = Callable[..., None]


def _register(store: DatasetStore, city: str) -> None:
    """Register a model named v1 that predicts a + 2b."""
    train = pd.DataFrame({"a": [0.0, 1.0, 0.0, 2.0], "b": [0.0, 0.0, 1.0, 1.0]})
    model = LinearRegression().fit(train, train["a"] + 2 * train["b"])
    result = TrainingResult(model, model_mae=1.0, persistence_mae=2.0, train_rows=4, test_rows=1)
    card = {"version": "v1", "city": city, "target": "temp_max_d1", "feature_columns": ["a", "b"]}
    register_model(store, result, card)


def _write_latest(store: DatasetStore, city: str, **features: float) -> None:
    """Store latest features for 2026-11-28, with an extra column first."""
    row = {"city": city, "date": pd.Timestamp("2026-11-28"), "extra": 9.0, **features}
    store.write_bytes(latest_key(city), to_parquet_bytes(pd.DataFrame([row])))


@pytest.fixture
def register_sample_model() -> RegisterModel:
    """Provide a helper that registers a small known model."""
    return _register


@pytest.fixture
def write_sample_latest() -> WriteLatest:
    """Provide a helper that stores one row of latest features."""
    return _write_latest
