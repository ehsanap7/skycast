"""Tests for training the first model."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skycast.cli import main
from skycast.config import ModelSettings
from skycast.data.gold import GoldDataset
from skycast.data.gold_reader import StoredGold
from skycast.data.storage import LocalStore
from skycast.errors import ConfigError
from skycast.model import pipeline
from skycast.model.training import parse_target, time_split, train_and_evaluate

SETTINGS = ModelSettings(target="temp_max_d1", test_start=date(2020, 1, 1))


def _gold() -> GoldDataset:
    """Build daily gold where tomorrow's high follows a simple linear rule."""
    dates = pd.date_range("2018-01-01", "2020-06-30", freq="D")
    rng = np.random.default_rng(0)
    temp_max = 10 + 8 * np.sin(np.arange(len(dates)) / 20) + rng.normal(0, 0.1, len(dates))
    frame = pd.DataFrame({"city": "sample", "date": dates, "temp_max": temp_max})
    frame["trend"] = frame["temp_max"] - frame["temp_max"].shift(1)
    frame["temp_max_d1"] = frame["temp_max"].shift(-1)
    frame = frame.dropna().reset_index(drop=True)
    return GoldDataset(frame, ("temp_max", "trend"), ("temp_max_d1",))


def test_parse_target_splits_variable_and_days() -> None:
    """Target names carry the variable and how many days ahead."""
    assert parse_target("temp_min_d7") == ("temp_min", 7)


def test_parse_target_rejects_other_columns() -> None:
    """A feature name is not a target."""
    with pytest.raises(ConfigError, match="Not a forecast target"):
        parse_target("temp_max")


def test_time_split_keeps_training_targets_before_test() -> None:
    """The last training row's target day falls before the test period."""
    train, test = time_split(_gold().frame, date(2020, 1, 1), purge_days=3)

    assert train["date"].max() + timedelta(days=3) < pd.Timestamp("2020-01-01")
    assert test["date"].min() == pd.Timestamp("2020-01-01")


def test_time_split_needs_rows_on_both_sides() -> None:
    """A test start outside the data is reported."""
    with pytest.raises(ConfigError, match="no training or no test rows"):
        time_split(_gold().frame, date(2030, 1, 1), purge_days=1)


def test_model_beats_persistence_when_there_is_a_pattern() -> None:
    """A learnable trend lets the linear model beat 'tomorrow = today'."""
    result = train_and_evaluate(_gold(), SETTINGS)

    assert result.beats_persistence
    assert result.model_mae < result.persistence_mae
    assert result.test_rows == 181


def test_unknown_target_is_rejected() -> None:
    """The configured target must be a gold target column."""
    settings = ModelSettings(target="temp_min_d1", test_start=date(2020, 1, 1))

    with pytest.raises(ConfigError, match="not a gold target"):
        train_and_evaluate(_gold(), settings)


def test_train_command_prints_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command shows both scores, the verdict, and the registered version."""
    stored = StoredGold(dataset=_gold(), metadata={}, data_sha256="abc")
    monkeypatch.setattr(pipeline, "read_gold", lambda _store, _city: stored)
    monkeypatch.setattr(pipeline, "build_store", lambda _storage: LocalStore(tmp_path))
    monkeypatch.setattr("skycast.cli.load_model_settings", lambda _dir: SETTINGS)

    exit_code = main(["model", "train"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Persistence MAE" in output
    assert "the model beats persistence" in output
    assert "Registered:      2" in output
