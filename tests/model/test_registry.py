"""Tests for saving and loading registered models."""

import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skycast.config import ModelSettings, load_settings
from skycast.data.gold import GoldDataset
from skycast.data.gold_reader import StoredGold
from skycast.data.storage import LocalStore
from skycast.errors import StorageError
from skycast.model import pipeline, registry
from skycast.model.registry import build_card, load_latest, register_model
from skycast.model.training import train_and_evaluate

SETTINGS = ModelSettings(target="temp_max_d1", test_start=date(2020, 1, 1))
TRAINED_AT = datetime(2026, 12, 6, 12, 30, tzinfo=UTC)
CITY = "sample"


def _gold(target_is_today: bool = False) -> StoredGold:
    """Build stored gold, optionally where tomorrow's high always equals today's."""
    dates = pd.date_range("2018-01-01", "2020-06-30", freq="D")
    rng = np.random.default_rng(0)
    temp_max = 10 + 8 * np.sin(np.arange(len(dates)) / 20) + rng.normal(0, 0.1, len(dates))
    frame = pd.DataFrame({"city": CITY, "date": dates, "temp_max": temp_max})
    frame["trend"] = frame["temp_max"] - frame["temp_max"].shift(1)
    frame["temp_max_d1"] = frame["temp_max"] if target_is_today else frame["temp_max"].shift(-1)
    frame = frame.dropna().reset_index(drop=True)
    dataset = GoldDataset(frame, ("temp_max", "trend"), ("temp_max_d1",))
    metadata = {"contract_version": "1.0.0", "end_date": "2020-06-29", "silver_sha256": "s"}
    return StoredGold(dataset=dataset, metadata=metadata, data_sha256="gold-hash")


def _register(store: LocalStore, trained_at: datetime = TRAINED_AT) -> str:
    """Train on sample gold and register the result."""
    gold = _gold()
    result = train_and_evaluate(gold.dataset, SETTINGS)
    card = build_card(result, SETTINGS, gold, CITY, trained_at)
    return register_model(store, result, card)


def test_card_records_scores_and_lineage() -> None:
    """The card says what was trained, how it scored, and on which data."""
    gold = _gold()
    result = train_and_evaluate(gold.dataset, SETTINGS)

    card = build_card(result, SETTINGS, gold, CITY, TRAINED_AT)

    assert card["version"] == "20261206T123000Z"
    assert card["target"] == "temp_max_d1"
    assert card["feature_columns"] == ["temp_max", "trend"]
    assert card["scores"]["model_mae"] == result.model_mae
    assert card["gold"] == {
        "data_sha256": "gold-hash",
        "contract_version": "1.0.0",
        "end_date": "2020-06-29",
        "silver_sha256": "s",
    }
    assert card["git_commit"]


def test_latest_model_loads_back_with_same_predictions(tmp_path: Path) -> None:
    """A registered model predicts exactly like the one that was trained."""
    store = LocalStore(tmp_path)
    gold = _gold()
    trained = train_and_evaluate(gold.dataset, SETTINGS).model

    version = _register(store)
    loaded = load_latest(store, CITY)

    rows = gold.dataset.frame[list(gold.dataset.feature_columns)]
    assert loaded.card["version"] == version
    np.testing.assert_array_equal(loaded.model.predict(rows), trained.predict(rows))


def test_latest_points_at_the_newest_version(tmp_path: Path) -> None:
    """Registering again moves latest to the new version."""
    store = LocalStore(tmp_path)
    _register(store)
    newer = _register(store, datetime(2026, 12, 7, tzinfo=UTC))

    assert registry.latest_version(store, CITY) == newer


def test_versions_are_never_overwritten(tmp_path: Path) -> None:
    """A saved version stays as it was."""
    store = LocalStore(tmp_path)
    _register(store)

    with pytest.raises(StorageError, match="already exists"):
        _register(store)


def test_broken_latest_pointer_is_reported(tmp_path: Path) -> None:
    """A latest file without a version is a storage error."""
    store = LocalStore(tmp_path)
    store.write_bytes(f"models/city={CITY}/latest.json", b"[]")

    with pytest.raises(StorageError, match="JSON object"):
        load_latest(store, CITY)


def test_git_commit_is_unknown_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training outside a git checkout still works."""

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(registry.subprocess, "run", _fail)

    assert registry.git_commit() == "unknown"


def test_model_that_does_not_beat_persistence_is_not_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If persistence is already perfect, nothing goes into the registry."""
    store = LocalStore(tmp_path)
    monkeypatch.setattr(pipeline, "read_gold", lambda _store, _city: _gold(target_is_today=True))
    monkeypatch.setattr(pipeline, "build_store", lambda _storage: store)

    run = pipeline.train_from_store(load_settings(), SETTINGS)

    assert run.version is None
    assert store.list_keys("models") == []
